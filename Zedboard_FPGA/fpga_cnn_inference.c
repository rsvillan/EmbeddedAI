#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <time.h>
#include <math.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <arpa/inet.h>

// ==============================================================================
// Hardware Addresses (Matches Vivado design_3 & system-user.dtsi reserved-memory)
// ==============================================================================
#define DMA0_BASE_ADDR  0x40400000      // Conv1 AXI DMA
#define DMA1_BASE_ADDR  0x40410000      // Conv2 AXI DMA
#define TX_BUFFER_BASE  0x1F000000
#define RX_BUFFER_BASE  0x1F800000
#define MAP_SIZE        (1024 * 1024)

// AXI DMA Direct Register Offsets
#define MM2S_DMACR      0x00
#define MM2S_DMASR      0x04
#define MM2S_SA         0x18
#define MM2S_LENGTH     0x28

#define S2MM_DMACR      0x30
#define S2MM_DMASR      0x34
#define S2MM_DA         0x48
#define S2MM_LENGTH     0x58

#define PORT            8080
#define IMG_SIZE        784             // 28x28 grayscale
#define HEADER_WORDS    10              // 9 weights + 1 bias
#define TX_WORDS        (HEADER_WORDS + IMG_SIZE)

// Conv2 Streaming Protocol Constants
#define CONV2_IN_CH     32
#define CONV2_PIX       196             // 14x14
#define CONV2_CH_STRIDE (9 + CONV2_PIX) // 205 words per input channel
#define CONV2_TX_WORDS  (1 + CONV2_IN_CH * CONV2_CH_STRIDE) // 6561 words
#define CONV2_RX_WORDS  (CONV2_PIX * 2)                     // 392 x 32-bit words (196 x int64)

// ==============================================================================
// Global CNN Weights (421,642 bytes from weights.bin)
// ==============================================================================
int8_t conv1_w[32][1][3][3];
int8_t conv1_b[32];
int8_t conv2_w[64][32][3][3];
int8_t conv2_b[64];
int8_t fc1_w[128][3136];
int8_t fc1_b[128];
int8_t fc2_w[10][128];
int8_t fc2_b[10];

// Layer activations (global to avoid stack overflow on ARM)
int32_t conv1_out[32][28][28];
int32_t pool1_out[32][14][14];
int64_t conv2_out[64][14][14];
int64_t pool2_out[64][7][7];
int64_t fc1_out[128];
int64_t fc2_out[10];

static int load_weights(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;

    if (fread(conv1_w, 1, 288, f) != 288 ||
        fread(conv1_b, 1, 32, f) != 32 ||
        fread(conv2_w, 1, 18432, f) != 18432 ||
        fread(conv2_b, 1, 64, f) != 64 ||
        fread(fc1_w, 1, 401408, f) != 401408 ||
        fread(fc1_b, 1, 128, f) != 128 ||
        fread(fc2_w, 1, 1280, f) != 1280 ||
        fread(fc2_b, 1, 10, f) != 10) {
        fclose(f);
        return -1;
    }
    fclose(f);
    return 0;
}

static void dma_reset(volatile uint32_t *dma) {
    dma[MM2S_DMACR >> 2] = 0x04;
    dma[S2MM_DMACR >> 2] = 0x04;
    int t = 100000;
    while (((dma[MM2S_DMACR >> 2] & 0x04) || (dma[S2MM_DMACR >> 2] & 0x04)) && --t);
}

static inline int dma_wait_idle(volatile uint32_t *dma, uint32_t sr_offset) {
    int timeout = 2000000;
    while (!(dma[sr_offset >> 2] & 0x02) && --timeout);
    return (timeout <= 0) ? -1 : 0;
}

static double elapsed_ms(struct timespec t0, struct timespec t1) {
    return (t1.tv_sec - t0.tv_sec) * 1000.0 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
}

int main(void) {
    if (load_weights("weights.bin") < 0) {
        printf("ERROR: weights.bin not found or incomplete in current directory.\n");
        return -1;
    }
    printf("Loaded 421KB INT8 CNN weights.\n");

    int mem_fd = open("/dev/mem", O_RDWR | O_SYNC);
    if (mem_fd < 0) {
        perror("Failed to open /dev/mem (run with sudo)");
        return -1;
    }

    volatile uint32_t *dma0   = (uint32_t *)mmap(NULL, 65536, PROT_READ | PROT_WRITE, MAP_SHARED, mem_fd, DMA0_BASE_ADDR);
    volatile uint32_t *dma1   = (uint32_t *)mmap(NULL, 65536, PROT_READ | PROT_WRITE, MAP_SHARED, mem_fd, DMA1_BASE_ADDR);
    volatile int32_t  *tx_buf = (int32_t  *)mmap(NULL, MAP_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, mem_fd, TX_BUFFER_BASE);
    volatile int32_t  *rx_buf = (int32_t  *)mmap(NULL, MAP_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, mem_fd, RX_BUFFER_BASE);

    if (dma0 == MAP_FAILED || dma1 == MAP_FAILED || tx_buf == MAP_FAILED || rx_buf == MAP_FAILED) {
        perror("mmap failed");
        close(mem_fd);
        return -1;
    }

    dma_reset(dma0);
    dma_reset(dma1);

    int sockfd = socket(AF_INET, SOCK_DGRAM, 0);
    if (sockfd < 0) {
        perror("Socket creation failed");
        return -1;
    }

    struct sockaddr_in server_addr, client_addr;
    memset(&server_addr, 0, sizeof(server_addr));
    server_addr.sin_family      = AF_INET;
    server_addr.sin_addr.s_addr = INADDR_ANY;
    server_addr.sin_port        = htons(PORT);

    if (bind(sockfd, (const struct sockaddr *)&server_addr, sizeof(server_addr)) < 0) {
        perror("Socket bind failed");
        close(sockfd);
        return -1;
    }

    printf("ZedBoard FPGA+CPU Hybrid CNN active. Listening for 28x28 UDP frames on port %d...\n", PORT);

    struct timespec last_print = {0, 0};
    int has_printed = 0;
    double avg_logits[10] = {0};
    int frame_acc_count = 0;
    uint8_t pixel_buffer[IMG_SIZE];
    while (1) {
        socklen_t client_len = sizeof(client_addr);
        int bytes = recvfrom(sockfd, pixel_buffer, sizeof(pixel_buffer), 0,
                             (struct sockaddr *)&client_addr, &client_len);

        if (bytes != IMG_SIZE) continue;

        struct timespec t_start, t_conv1, t_conv2_start, t_conv2_end, t_end;
        clock_gettime(CLOCK_MONOTONIC, &t_start);

        // Copy 784 pixels once after the 10-word header slot
        for (int i = 0; i < IMG_SIZE; i++) {
            tx_buf[HEADER_WORDS + i] = (int32_t)pixel_buffer[i];
        }

        // --- STEP 1 (FPGA dma0): Offload all 32 Conv1 3x3 Filters + ReLU ---
        int dma_err = 0;
        for (int k = 0; k < 32; k++) {
            int h = 0;
            for (int dy = 0; dy < 3; dy++) {
                for (int dx = 0; dx < 3; dx++) {
                    tx_buf[h++] = (int32_t)conv1_w[k][0][dy][dx];
                }
            }
            tx_buf[9] = (int32_t)conv1_b[k];

            // Arm S2MM (receive 784 int32 ReLU outputs)
            dma0[S2MM_DMACR >> 2]  = 0x01;
            dma0[S2MM_DA >> 2]     = RX_BUFFER_BASE;
            dma0[S2MM_LENGTH >> 2] = IMG_SIZE * sizeof(int32_t);

            // Arm MM2S (send 10 header words + 784 pixels)
            dma0[MM2S_DMACR >> 2]  = 0x01;
            dma0[MM2S_SA >> 2]     = TX_BUFFER_BASE;
            dma0[MM2S_LENGTH >> 2] = TX_WORDS * sizeof(int32_t);

            if (dma_wait_idle(dma0, MM2S_DMASR) < 0 || dma_wait_idle(dma0, S2MM_DMASR) < 0) {
                printf("ERROR: AXI DMA0 timeout on Conv1 filter %d! MM2S_SR=0x%08X S2MM_SR=0x%08X\n",
                       k, dma0[MM2S_DMASR >> 2], dma0[S2MM_DMASR >> 2]);
                dma_reset(dma0);
                dma_err = 1;
                break;
            }

            memcpy(&conv1_out[k][0][0], (const void *)rx_buf, IMG_SIZE * sizeof(int32_t));
        }
        if (dma_err) continue;

        clock_gettime(CLOCK_MONOTONIC, &t_conv1);

        // --- STEP 2 (ARM CPU): MaxPool1 (32x28x28 -> 32x14x14) ---
        for (int k = 0; k < 32; k++) {
            for (int y = 0; y < 14; y++) {
                for (int x = 0; x < 14; x++) {
                    int32_t m = conv1_out[k][y * 2][x * 2];
                    if (conv1_out[k][y * 2][x * 2 + 1] > m)     m = conv1_out[k][y * 2][x * 2 + 1];
                    if (conv1_out[k][y * 2 + 1][x * 2] > m)     m = conv1_out[k][y * 2 + 1][x * 2];
                    if (conv1_out[k][y * 2 + 1][x * 2 + 1] > m) m = conv1_out[k][y * 2 + 1][x * 2 + 1];
                    pool1_out[k][y][x] = m;
                }
            }
        }

        // --- STEP 3 (FPGA dma1): Offload all 64 Conv2 Output Channels (32x14x14 -> 64x14x14) + ReLU ---
        clock_gettime(CLOCK_MONOTONIC, &t_conv2_start);

        // Copy all 32 input feature maps (196 words each) into TX buffer slots ONCE per frame
        for (int k_in = 0; k_in < CONV2_IN_CH; k_in++) {
            volatile int32_t *pix_dst = &tx_buf[1 + k_in * CONV2_CH_STRIDE + 9];
            for (int i = 0; i < CONV2_PIX; i++) {
                pix_dst[i] = (&pool1_out[k_in][0][0])[i];
            }
        }

        for (int k_out = 0; k_out < 64; k_out++) {
            tx_buf[0] = (int32_t)conv2_b[k_out];
            for (int k_in = 0; k_in < CONV2_IN_CH; k_in++) {
                volatile int32_t *w_dst = &tx_buf[1 + k_in * CONV2_CH_STRIDE];
                int w_idx = 0;
                for (int dy = 0; dy < 3; dy++) {
                    for (int dx = 0; dx < 3; dx++) {
                        w_dst[w_idx++] = (int32_t)conv2_w[k_out][k_in][dy][dx];
                    }
                }
            }

            // Arm S2MM (receive 196 int64 ReLU outputs = 392 x 32-bit words)
            dma1[S2MM_DMACR >> 2]  = 0x01;
            dma1[S2MM_DA >> 2]     = RX_BUFFER_BASE;
            dma1[S2MM_LENGTH >> 2] = CONV2_RX_WORDS * sizeof(int32_t);

            // Arm MM2S (send 6561 words: bias + 32 x (9 weights + 196 pixels))
            dma1[MM2S_DMACR >> 2]  = 0x01;
            dma1[MM2S_SA >> 2]     = TX_BUFFER_BASE;
            dma1[MM2S_LENGTH >> 2] = CONV2_TX_WORDS * sizeof(int32_t);

            if (dma_wait_idle(dma1, MM2S_DMASR) < 0 || dma_wait_idle(dma1, S2MM_DMASR) < 0) {
                printf("ERROR: AXI DMA1 timeout on Conv2 channel %d! MM2S_SR=0x%08X S2MM_SR=0x%08X\n",
                       k_out, dma1[MM2S_DMASR >> 2], dma1[S2MM_DMASR >> 2]);
                dma_reset(dma1);
                dma_err = 1;
                break;
            }

            memcpy(&conv2_out[k_out][0][0], (const void *)rx_buf, CONV2_PIX * sizeof(int64_t));
        }
        if (dma_err) continue;

        clock_gettime(CLOCK_MONOTONIC, &t_conv2_end);

        // --- STEP 4 (ARM CPU): MaxPool2 (64x14x14 -> 64x7x7) ---
        for (int k = 0; k < 64; k++) {
            for (int y = 0; y < 7; y++) {
                for (int x = 0; x < 7; x++) {
                    int64_t m = conv2_out[k][y * 2][x * 2];
                    if (conv2_out[k][y * 2][x * 2 + 1] > m)     m = conv2_out[k][y * 2][x * 2 + 1];
                    if (conv2_out[k][y * 2 + 1][x * 2] > m)     m = conv2_out[k][y * 2 + 1][x * 2];
                    if (conv2_out[k][y * 2 + 1][x * 2 + 1] > m) m = conv2_out[k][y * 2 + 1][x * 2 + 1];
                    pool2_out[k][y][x] = m;
                }
            }
        }

        // --- STEP 5 (ARM CPU): FC1 (3136 -> 128) + ReLU ---
        for (int out = 0; out < 128; out++) {
            int64_t sum = fc1_b[out];
            int idx = 0;
            for (int k = 0; k < 64; k++) {
                for (int y = 0; y < 7; y++) {
                    for (int x = 0; x < 7; x++) {
                        sum += pool2_out[k][y][x] * fc1_w[out][idx++];
                    }
                }
            }
            fc1_out[out] = (sum > 0) ? sum : 0;
        }

        // --- STEP 6 (ARM CPU): FC2 (128 -> 10) ---
        int64_t max_score = INT64_MIN;
        int predicted = -1;
        for (int out = 0; out < 10; out++) {
            int64_t sum = fc2_b[out];
            for (int in = 0; in < 128; in++) {
                sum += fc1_out[in] * fc2_w[out][in];
            }
            fc2_out[out] = sum;
            if (sum > max_score) {
                max_score = sum;
                predicted = out;
            }
        }

        // Accumulate logits across frames for temporal smoothing
        for (int i = 0; i < 10; i++) {
            avg_logits[i] += (double)fc2_out[i];
        }
        frame_acc_count++;

        clock_gettime(CLOCK_MONOTONIC, &t_end);

        if (!has_printed || elapsed_ms(last_print, t_end) >= 1000.0) {
            // Find winning class on temporally averaged logits
            double best_val = avg_logits[0] / frame_acc_count;
            int best_digit = 0;
            for (int i = 1; i < 10; i++) {
                double v = avg_logits[i] / frame_acc_count;
                if (v > best_val) {
                    best_val = v;
                    best_digit = i;
                }
            }

            // Unbiased Softmax: map winning score to ~6.0 logit units (prevents span inflation)
            double confidence = 0.0;
            if (best_val > 0.0) {
                double temp = best_val / 6.0;
                double sum_exp = 0.0;
                double probs[10];
                for (int i = 0; i < 10; i++) {
                    double v = avg_logits[i] / frame_acc_count;
                    probs[i] = exp((v - best_val) / temp);
                    sum_exp += probs[i];
                }
                confidence = (probs[best_digit] / sum_exp) * 100.0;
            }

            if (confidence >= 75.0) {
                printf("Predicted Digit: %d | Confidence: %.1f%% (%d frames) | FPGA Conv1: %.2f ms | FPGA Conv2: %.2f ms | Total: %.2f ms\n",
                       best_digit, confidence, frame_acc_count,
                       elapsed_ms(t_start, t_conv1), elapsed_ms(t_conv2_start, t_conv2_end), elapsed_ms(t_start, t_end));
            }

            for (int i = 0; i < 10; i++) avg_logits[i] = 0.0;
            frame_acc_count = 0;
            last_print = t_end;
            has_printed = 1;
        }
    }

    close(sockfd);
    close(mem_fd);
    return 0;
}
