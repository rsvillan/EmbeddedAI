# Hardware-Accelerated Edge AI: Real-Time CNN Video Inference on a Zynq-7000 FPGA with PetaLinux

**Course:** Oakland University — CSI-4130/5130: Artificial Intelligence  
**Author:** Roger Villanueva  
**Date:** November 27, 2026  

---

## Abstract

Deploying Convolutional Neural Networks (CNNs) for real-time video inference on embedded edge devices is often bottlenecked by the sequential compute limits of general-purpose CPUs. This project presents an end-to-end **Hardware/Software Co-Design** that accelerates a 6-layer INT8 CNN on an **Avnet ZedBoard (Xilinx Zynq-7000 `XC7Z020`)** running **PetaLinux 2026.1**, ingesting live video frames over Gigabit Ethernet from a **Raspberry Pi 4B** MIPI camera. By offloading the compute-intensive 2D convolution layers (`Conv1` and `Conv2`, representing over 90% of total multiply-accumulate operations) into custom pipelined Verilog AXI4-Stream accelerators (`conv2d_ip` and `conv2_ip`) while executing pooling and fully connected layers on the dual-core ARM Cortex-A9, total end-to-end frame latency drops from **518 ms** (CPU-only baseline, ~1.9 FPS) to **18 ms** (FPGA+CPU hybrid, ~55 FPS)—achieving a **28.8$\times$ speedup** while using only **20.06% of LUTs** and **12.27% of DSP slices** on the FPGA.

---

## 1. Introduction

Real-time computer vision at the edge requires low latency, deterministic throughput, and minimal power consumption. While cloud-based inference introduces network round-trip latency and privacy concerns, running deep neural networks purely on embedded CPUs (such as the ZedBoard's 667 MHz ARM Cortex-A9) struggles to sustain interactive video frame rates due to nested convolution loops and cache misses.

Field-Programmable Gate Arrays (FPGAs) offer massive fine-grained spatial parallelism and streaming dataflow architectures. However, mid-sized SoCs like the Zynq-7000 `XC7Z020` have tight on-chip Block RAM (4.9 Mb) and flip-flop (106,400) budgets that make naïvely storing all neural network weights in on-chip registers impossible.

This project solves both constraints through a **hybrid FPGA+CPU streaming architecture**:
1. A **Raspberry Pi 4B** captures live MIPI camera frames, preprocesses regions of interest to `28x28` grayscale, and streams 784-byte frames over Ethernet (UDP port `8080`).
2. **PetaLinux** on the ZedBoard Processing System (PS) receives UDP frames into a reserved contiguous DDR3 memory region and orchestrates high-speed AXI Direct Memory Access (DMA) transfers.
3. Custom **Verilog IP cores** in the Programmable Logic (PL) execute parallel $3\times3$ sliding-window convolutions, bias addition, and ReLU activation at 100 MHz before returning feature maps to the ARM CPU for final classification.

---

## 2. Related Work

Traditional embedded CNN deployments fall into two categories:
* **Pure-Software Edge Inference** (e.g., standard C/C++ or TFLite on ARM Cortex-A): Easy to deploy, but incurs high per-frame latency (>500 ms for unoptimized multi-channel convolutions) because each $3\times3$ spatial window is evaluated sequentially.
* **Monolithic Neural Processing Units (NPUs / Xilinx Vitis AI DPU)**: General-purpose FPGA overlays such as Xilinx's DPUCZDX8G deliver strong throughput, but are primarily targeted at larger Zynq UltraScale+ MPSoC devices and consume substantial BRAM and DSP resources.

In contrast, our approach uses **targeted layer-level offloading**: we keep the memory-heavy fully connected layer (`FC1`, which holds ~95% of all model weights but has a 1:1 compute-to-weight ratio) on the ARM CPU with DDR cache, while streaming the compute-bound 2D convolutions (`Conv1` and `Conv2`) through lightweight, header-configured FPGA line-buffer accelerators.

---

## 3. Data & Preprocessing

* **Training Dataset**: The **MNIST** handwritten digit dataset (60,000 training images, 10,000 test images, `28x28` grayscale).
  * To bridge the domain gap between clean MNIST digits and real-world camera captures, training in [`ModelTraining/ZedboardModel.ipynb`](ModelTraining/ZedboardModel.ipynb) applies **affine data augmentation** (`RandomAffine` with $\pm 12^\circ$ rotation, $\pm 10\%$ translation, and $0.85\text{–}1.15\times$ scaling).
* **Synthetic Validation Stream**: A test utility ([`RaspberryPi/perfect_streamer_data.ipynb`](RaspberryPi/perfect_streamer_data.ipynb)) generates centered, Gaussian-blurred `28x28` `uint8` digits (`0–9`) to verify bit-exact inference over UDP without camera noise.
* **Live Video Ingestion**: [`RaspberryPi/raspPi_Cam.py`](RaspberryPi/raspPi_Cam.py) captures `800x480` YUV420 video at 30 FPS using `rpicam-vid`, extracts the luminance channel, crops/resizes to `28x28` `uint8`, and transmits flat 784-byte UDP packets to `192.168.10.2:8080`.

---

## 4. Methods

### 4.1 Model Architecture & INT8 Quantization

The network (`ZedBoardCNN`) is a 6-layer CNN trained in PyTorch:

| Layer | Configuration | Output Shape | Parameters | Compute (MACs) | Execution Target |
|---|---|---|---|---|---|
| **Conv1 + ReLU** | `1 -> 32`, $3\times3$, `pad=1` | `32 x 28 x 28` | 288 W + 32 B | 225,792 | **FPGA (`conv2d_ip`)** |
| **MaxPool1** | $2\times2$, `stride=2` | `32 x 14 x 14` | — | — | ARM Cortex-A9 |
| **Conv2 + ReLU** | `32 -> 64`, $3\times3$, `pad=1` | `64 x 14 x 14` | 18,432 W + 64 B | 3,612,672 | **FPGA (`conv2_ip`)** |
| **MaxPool2** | $2\times2$, `stride=2` | `64 x 7 x 7` | — | — | ARM Cortex-A9 |
| **FC1 + ReLU** | `3,136 -> 128` | `128` | 401,408 W + 128 B | 401,408 | ARM Cortex-A9 |
| **FC2** | `128 -> 10` | `10` | 1,280 W + 10 B | 1,280 | ARM Cortex-A9 |

All weights and biases are quantized to symmetric signed **INT8** (`[-128, 127]`) and exported sequentially into a single **421,642-byte** binary file (`weights.bin`).

### 4.2 Overcoming FPGA Resource Bottlenecks

An initial hardware attempt (`nnlayer.v` / `fc1_weights_rom.v`) stored weight matrices in large Verilog arrays with combinational reads (`assign w = memory[addr]`). Because Xilinx 7-series Block RAMs (`RAMB36E1`) require synchronous clocked reads, Vivado could not infer BRAM and attempted to synthesize **331,285 flip-flops**—exceeding the XC7Z020's 106,400-FF limit by over $3\times$ (`DRC UTLZ-1`).

To eliminate on-chip weight storage bottlenecks entirely, we designed **header-in-stream** AXI4-Stream accelerators:

1. **`conv2d_ip.v` (Conv1 Accelerator @ `axi_dma_0` `0x40400000`, `S_AXI_HP0`)**:
   * Accepts a 10-word header (9 signed $3\times3$ weights + 1 bias) followed by 784 pixels (`794` 32-bit words total).
   * Uses two 28-deep line buffers (`line_buf_1`, `line_buf_2`) to form a $3\times3$ sliding window every clock cycle, with coordinate-based zero-masking for `padding=1` and a 29-cycle end-of-frame flush.
   * Executes 9 parallel DSP48E1 multiplications, a pipelined adder tree, and ReLU activation (`> 0 ? sum : 0`).
2. **`conv2_ip.v` (Conv2 Accelerator @ `axi_dma_1` `0x40410000`, `S_AXI_HP1`)**:
   * Streams an entire 32-channel input volume in a **single DMA pass** per output channel (`1` bias word + `32 x (9 weights + 196 pixels)` = `6,561` words).
   * Uses a `196 x 48-bit` distributed RAM accumulator on-chip to sum all 32 input channels before applying ReLU on channel 31, streaming back `196` 64-bit results (`392` 32-bit words) for exact bit-level parity with C `int64_t` arithmetic.

### 4.3 PetaLinux Integration & Confidence Filtering

* **Reserved DMA Memory (`system-user.dtsi`)**: A 16 MB `shared-dma-pool` (`no-map`) at `0x1F000000`–`0x1FFFFFFF` prevents the Linux kernel from allocating over the DMA TX (`0x1F000000`) and RX (`0x1F800000`) physical buffers.
* **Userspace Inference Daemon (`fpga_cnn_inference.c`)**: Maps `axi_dma_0`, `axi_dma_1`, and TX/RX buffers via `/dev/mem` (`O_SYNC`), receives UDP packets on `enx000a35001e53:8080`, and applies **1-second temporal logit averaging** with an **unbiased Softmax confidence filter** ($\ge 75\%$ threshold) to suppress single-frame camera jitter.

---

## 5. Experiments & Results

### 5.1 End-to-End Inference Latency (CPU vs. FPGA)

Both [`cpu_inference.c`](Zedboard_FPGA/cpu_inference.c) and [`fpga_cnn_inference.c`](Zedboard_FPGA/fpga_cnn_inference.c) were compiled with `gcc -O3` on PetaLinux and benchmarked with live `28x28` UDP streams:

| Configuration | Conv1 Target | Conv2 Target | Avg. Frame Latency | Throughput | Speedup vs. CPU |
|---|---|---|---|---|---|
| **CPU-Only Baseline** | ARM Cortex-A9 | ARM Cortex-A9 | **~518.0 ms** | ~1.93 FPS | 1.0$\times$ |
| **Hybrid (Conv1 Only)** | FPGA (`conv2d_ip`) | ARM Cortex-A9 | **~35.0 ms** | ~28.6 FPS | 14.8$\times$ |
| **Hybrid (Conv1 + Conv2)** | FPGA (`conv2d_ip`) | FPGA (`conv2_ip`) | **~18.0 ms** | **~55.5 FPS** | **28.8$\times$** |

In the final dual-accelerator configuration, **FPGA Conv1** executes all 32 filters in **~1.81 ms** and **FPGA Conv2** executes all 64 output channels (3.61M MACs) in **~7.95 ms**, leaving ~8.2 ms for MaxPooling, FC1/FC2, and buffer copies.

### 5.2 FPGA Resource Utilization & Timing Closure

From Vivado post-implementation reports ([`conv2_utilization.rpt`](Zedboard_FPGA/EmbeddedAI/conv2_utilization.rpt), [`conv2_timing.rpt`](Zedboard_FPGA/EmbeddedAI/conv2_timing.rpt)) at **100 MHz (`clk_fpga_0`)**:

| Resource | Used | Available (XC7Z020) | Utilization |
|---|---|---|---|
| **Slice LUTs** | 10,674 | 53,200 | **20.06%** |
| **Slice Registers (FFs)** | 21,271 | 106,400 | **19.99%** |
| **Block RAM Tiles** | 4 | 140 | **2.86%** |
| **DSP48E1 Slices** | 27 | 220 | **12.27%** |
| **Worst Negative Slack (WNS)** | **+0.757 ns** | — | **All 56,528 endpoints MET** |

### 5.3 Qualitative Analysis & Failure Modes

* **Synthetic Digit Verification**: Using `perfect_streamer`, all digits (`0–9`) are classified cleanly in real time at ~18 ms/frame.
* **Camera Jitter & Lighting Sensitivity**: On live Raspberry Pi camera video, single-frame motion blur, off-center framing, or uneven lighting initially caused transient misclassifications (e.g., holding a `2` occasionally spiked to `5`, `6`, or `1`). Furthermore, normalizing Softmax by `(max - min) / 10` inflated confidence on ambiguous frames. Anchoring the Softmax temperature to `best_val / 6.0` and averaging logits across all frames in each 1-second window eliminated single-frame spikes and stabilized live predictions.

---

## 6. Conclusion & Future Work

We successfully designed, synthesized, and deployed a real-time **FPGA-accelerated CNN video inference pipeline** bridging a Raspberry Pi 4B and a ZedBoard running PetaLinux. Offloading `Conv1` and `Conv2` via dual AXI DMA channels reduced inference latency from **518 ms** to **18 ms** (**28.8$\times$ speedup**), achieving **~55 FPS** while consuming under 21% of the FPGA's logic resources.

**Limitations & Future Work**:
* **Polled DMA Transfers**: Switching from `/dev/mem` polling to interrupt-driven `UIO` or kernel DMA drivers (`udmabuf`) would free ARM CPU cycles during FPGA execution.
* **Input Resolution & Color**: Expanding the line buffers to support `32x32` RGB inputs (e.g., SVHN) and offloading `MaxPool` directly between `Conv1` and `Conv2` in PL would further reduce DDR memory traffic.
