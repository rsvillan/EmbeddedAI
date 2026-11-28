# EmbeddedAI - Edge AI Video Inference Accelerator
Using an FPGA and Raspberry pi to build a custom AI image recognizer in hardware.  

**Course:** Oakland University - CSI-4130/5130: Artificial Intelligence  
**Author:** Roger Villanueva

## Problem Statement

Deploying robust artificial intelligence models, such as Convolutional Neural Networks (CNNs) for real-time video processing, is computationally expensive and often bottlenecked by standard CPU architectures on edge devices. This project tackles the challenge of edge AI acceleration by offloading neural network inference to custom hardware, specifically utilizing a Field Programmable Gate Array (FPGA) to achieve lower latency and higher throughput than purely software-based solutions.

## Proposed Method

This project develops an end-to-end hardware-accelerated inference pipeline bridging a standard edge device and an FPGA:

1. **Data Capture & Streaming:** A Raspberry Pi 4B captures live video frames via a connected MIPI camera and transmits the data over an Ethernet connection using standard TCP/UDP sockets.
2. **Linux-Based Orchestration:** A ZedBoard FPGA development board running a custom PetaLinux image receives the network stream. A user-space application writes the incoming frames into contiguous memory.
3. **Hardware Acceleration (Custom IP):** The PetaLinux environment triggers an AXI Direct Memory Access (DMA) transfer, pushing the video data through a custom PL (Programmable Logic) IP block. Initially utilizing a simple AXI-Stream adder for pipeline validation, this custom IP is being expanded into a dedicated AI inference accelerator (e.g., matrix multiplication units for CNN layers) designed using Verilog and AMD Vivado.
4. **Model Prototyping:** The underlying AI model weights and architecture will be developed and trained using PyTorch within a Windows 11 environment (using Python 3.14 managed via UV) before synthesizing the inference logic for the FPGA.

## Data Sources

* **Live Inference Data:** Real-time video stream captured directly from the Raspberry Pi 4B MIPI camera module.
* **Training Data:** MNIST Standard Dataset

## Setup and Execution Instructions

### Prerequisites

* **Hardware:** Avnet ZedBoard (Zynq-7000 `XC7Z020`), Raspberry Pi 4B, MIPI Camera, Ethernet cable, microSD card (FAT32 + ext4 partitions).
* **Software:** AMD Vivado 2025.2, PetaLinux 2026.1 (Ubuntu 22.04 / WSL2), Python 3.14 (`uv`), PyTorch, OpenCV, `rpicam-vid`.

### 1. Train & Export INT8 Weights (Host PC)

1. Open `ModelTraining/ZedboardModel.ipynb` and run all cells to train `ZedBoardCNN` (`Conv1 1->32`, `Conv2 32->64`, `FC1 3136->128`, `FC2 128->10`) on MNIST with affine augmentation.
2. Verify the hardware-emulated INT8 test accuracy and confirm `weights.bin` (**421,642 bytes**) is exported.

### 2. Build FPGA Bitstream & PetaLinux Image (Optional — Prebuilt Artifacts Included)

1. **Vivado (`Zedboard_FPGA/EmbeddedAI`)**: Open `EmbeddedAI.xpr` in Vivado 2025.2. Block design `design_3.bd` connects:
   * `conv2d_ip_0` (Conv1 + ReLU) ↔ `axi_dma_0` (`0x40400000`, `S_AXI_HP0`)
   * `conv2_ip_0` (Conv2 + ReLU) ↔ `axi_dma_1` (`0x40410000`, `S_AXI_HP1`)
   Run Synthesis, Implementation, `write_bitstream`, and export `design_3_wrapper.xsa`.
2. **PetaLinux (WSL2 Ubuntu 22.04)**:
   * Ensure `project-spec/meta-user/recipes-bsp/device-tree/files/system-user.dtsi` reserves the 16 MB `no-map` DMA pool (`0x1F000000`–`0x1FFFFFFF`).
   * Import XSA, build, and package `BOOT.BIN`:
     ```bash
     source /home/rsvillan/petalinux/petalinux_install/settings.sh
     petalinux-config --get-hw-description=/mnt/c/Vivado/EmbeddedAI/design_3_wrapper.xsa --silentconfig
     petalinux-build
     cp /mnt/c/Vivado/EmbeddedAI/EmbeddedAI.runs/impl_1/design_3_wrapper.bit images/linux/system.bit
     petalinux-package --boot --fsbl images/linux/zynq_fsbl.elf --fpga images/linux/system.bit --u-boot images/linux/u-boot.elf --output images/linux/BOOT.BIN --force
     ```

### 3. Prepare the ZedBoard SD Card & Boot PetaLinux

1. Copy `BOOT.BIN`, `image.ub`, `boot.scr`, `weights.bin`, `fpga_cnn_inference.c`, and (optionally) `cpu_inference.c` onto the SD card's FAT32 boot partition.
2. Insert the SD card into the ZedBoard, set boot jumpers to **SD Boot** (`MIO[6:2] = 00110`), connect Ethernet between the Raspberry Pi and ZedBoard, and power on.
3. On the ZedBoard console, configure the Ethernet interface (`enx000a35001e53`) to `192.168.10.2/24`:
   ```bash
   sudo ip addr flush dev enx000a35001e53
   sudo ip addr add 192.168.10.2/24 dev enx000a35001e53
   sudo ip link set dev enx000a35001e53 up
   ```

### 4. Compile & Run Inference on the ZedBoard

1. Copy the source and weights from the SD card to your working directory:
   ```bash
   cp /run/media/ZEDBOARD-mmcblk0p1/weights.bin .
   cp /run/media/ZEDBOARD-mmcblk0p1/fpga_cnn_inference.c .
   ```
2. Compile with `-O3` and link `-lm`, then run as `sudo` (required for `/dev/mem` mmap access to `0x40400000`, `0x40410000`, and `0x1F000000`):
   ```bash
   sudo gcc -O3 fpga_cnn_inference.c -o fpga_cnn_inference -lm
   sudo ./fpga_cnn_inference
   ```
   *(For a CPU-only timing comparison, compile and run `cpu_inference.c` the same way: `sudo gcc -O3 cpu_inference.c -o cpu_inference -lm && sudo ./cpu_inference`.)*

### 5. Start the Video Stream on the Raspberry Pi

1. Ensure the Raspberry Pi's Ethernet port is on the `192.168.10.x/24` subnet (e.g., `192.168.10.1/24`).
2. Run the camera streamer (`RaspberryPi/raspPi_Cam.py`), which captures 800x480 YUV420 video via `rpicam-vid`, preprocesses frames to 28x28 grayscale, and streams 784-byte UDP packets to `192.168.10.2:8080`:
   ```bash
   python3 RaspberryPi/raspPi_Cam.py
   ```
   The ZedBoard console will output digit predictions ($\ge 75\%$ confidence, 1-second temporal averaging) along with `FPGA Conv1`, `FPGA Conv2`, and `Total` per-frame latency (~18 ms / ~55 FPS).

## Video Presentation

[Placeholder: Link to the final recorded demo and presentation]

## Citations & Acknowledgements

* Oakland University CSI-4130/5130 Course Materials.
* [Placeholder: Any open-source Verilog modules, PyTorch repositories, or research papers referenced for the CNN architecture.]
* [Placeholder: Any external libraries used, e.g., Scikit-learn, SciPy, NumPy.]
