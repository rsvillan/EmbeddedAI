#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>
#include <time.h>
#include <math.h>
#include <sys/socket.h>
#include <arpa/inet.h>

#define PORT     8080
#define IMG_SIZE 784 // 28x28 grayscale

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

// Layer activations (global to match fpga_cnn_inference.c and avoid stack overflow)
uint8_t input_img[28][28];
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

static double elapsed_ms(struct timespec t0, struct timespec t1) {
    return (t1.tv_sec - t0.tv_sec) * 1000.0 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
}

int main(void) {
    if (load_weights("weights.bin") < 0) {
        printf("ERROR: weights.bin not found or incomplete in current directory.\n");
        return -1;
    }
    printf("Loaded 421KB INT8 CNN weights.\n");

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

    printf("ZedBoard CPU-Only CNN active. Listening for 28x28 UDP frames on port %d...\n", PORT);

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

        for (int y = 0; y < 28; y++) {
            for (int x = 0; x < 28; x++) {
                input_img[y][x] = pixel_buffer[y * 28 + x];
            }
        }

        // --- STEP 1 (ARM CPU): Conv1 (1x28x28 -> 32x28x28) + ReLU ---
        for (int k = 0; k < 32; k++) {
            for (int y = 0; y < 28; y++) {
                for (int x = 0; x < 28; x++) {
                    int32_t sum = conv1_b[k];
                    for (int dy = -1; dy <= 1; dy++) {
                        int ny = y + dy;
                        if (ny < 0 || ny >= 28) continue;
                        for (int dx = -1; dx <= 1; dx++) {
                            int nx = x + dx;
                            if (nx >= 0 && nx < 28) {
                                sum += (int32_t)input_img[ny][nx] * conv1_w[k][0][dy + 1][dx + 1];
                            }
                        }
                    }
                    conv1_out[k][y][x] = (sum > 0) ? sum : 0;
                }
            }
        }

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

        // --- STEP 3 (ARM CPU): Conv2 (32x14x14 -> 64x14x14) + ReLU ---
        clock_gettime(CLOCK_MONOTONIC, &t_conv2_start);

        for (int k_out = 0; k_out < 64; k_out++) {
            for (int y = 0; y < 14; y++) {
                for (int x = 0; x < 14; x++) {
                    int64_t sum = conv2_b[k_out];
                    for (int k_in = 0; k_in < 32; k_in++) {
                        for (int dy = -1; dy <= 1; dy++) {
                            int ny = y + dy;
                            if (ny < 0 || ny >= 14) continue;
                            for (int dx = -1; dx <= 1; dx++) {
                                int nx = x + dx;
                                if (nx >= 0 && nx < 14) {
                                    sum += (int64_t)pool1_out[k_in][ny][nx] * conv2_w[k_out][k_in][dy + 1][dx + 1];
                                }
                            }
                        }
                    }
                    conv2_out[k_out][y][x] = (sum > 0) ? sum : 0;
                }
            }
        }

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
        for (int out = 0; out < 10; out++) {
            int64_t sum = fc2_b[out];
            for (int in = 0; in < 128; in++) {
                sum += fc1_out[in] * fc2_w[out][in];
            }
            fc2_out[out] = sum;
        }

        // Accumulate logits across frames for temporal smoothing
        for (int i = 0; i < 10; i++) {
            avg_logits[i] += (double)fc2_out[i];
        }
        frame_acc_count++;

        clock_gettime(CLOCK_MONOTONIC, &t_end);

        if (!has_printed || elapsed_ms(last_print, t_end) >= 1000.0) {
            double best_val = avg_logits[0] / frame_acc_count;
            int best_digit = 0;
            for (int i = 1; i < 10; i++) {
                double v = avg_logits[i] / frame_acc_count;
                if (v > best_val) {
                    best_val = v;
                    best_digit = i;
                }
            }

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
                printf("Predicted Digit: %d | Confidence: %.1f%% (%d frames) | CPU Conv1: %.2f ms | CPU Conv2: %.2f ms | Total: %.2f ms\n",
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
    return 0;
}
