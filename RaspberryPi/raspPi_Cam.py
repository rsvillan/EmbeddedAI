import cv2
import socket
import numpy as np
import subprocess
import os

# Create a copy of the current environment variables to allow DSI output over SSH
env = os.environ.copy()
env["DISPLAY"] = ":0"
env["XDG_RUNTIME_DIR"] = "/run/user/1000"

# --- Network Configuration ---
ZEDBOARD_IP = "192.168.10.2"
PORT = 8080

# UDP socket for low-overhead transmission
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

# --- Camera Configuration ---
width, height = 800, 480
bytes_per_frame = int(width * height * 1.5) # Total YUV420 frame size
luma_size = width * height                  # Size of just the grayscale data

# Hardware-render the feed directly to the DSI display
cmd = [
    "rpicam-vid",
    "--width", str(width),
    "--height", str(height),
    "--framerate", "30",
    "--codec", "yuv420",
    "--timeout", "0",
    "--fullscreen",
    "--output", "-"
]

process = subprocess.Popen(
    cmd,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    env=env
)

if process.poll() is not None:
    stdout, stderr = process.communicate()
    print(f"rpicam-vid failed with error:\n{stderr.decode('utf-8')}")
    exit(1)

print("Hardware preview rendering to DSI display...")
print(f"Streaming 28x28 uint8 (784-byte) payload over Ethernet to {ZEDBOARD_IP}:{PORT}...")

def preprocess_to_mnist(gray_crop):
    # Blur slightly to suppress sensor noise before thresholding
    blurred = cv2.GaussianBlur(gray_crop, (5, 5), 0)

    # Auto-detect polarity from border pixels (if bright paper, invert so digit is white on black)
    border = np.concatenate([blurred[0, :], blurred[-1, :], blurred[:, 0], blurred[:, -1]])
    thresh_type = cv2.THRESH_BINARY_INV if np.mean(border) > 127 else cv2.THRESH_BINARY
    _, binary = cv2.threshold(blurred, 0, 255, thresh_type + cv2.THRESH_OTSU)

    # Find bounding box of foreground digit
    coords = cv2.findNonZero(binary)
    if coords is None or len(coords) < 25:
        return np.zeros((28, 28), dtype=np.uint8)

    x, y, w, h = cv2.boundingRect(coords)
    # Ignore full-frame noise or tiny specks
    if w > int(gray_crop.shape[1] * 0.92) and h > int(gray_crop.shape[0] * 0.92):
        return np.zeros((28, 28), dtype=np.uint8)

    digit_roi = binary[y:y+h, x:x+w]

    # Pad to square and resize to 20x20 inside a 28x28 black canvas (MNIST standard)
    side = max(w, h)
    square = np.zeros((side, side), dtype=np.uint8)
    y_off = (side - h) // 2
    x_off = (side - w) // 2
    square[y_off:y_off+h, x_off:x_off+w] = digit_roi

    resized_20 = cv2.resize(square, (20, 20), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((28, 28), dtype=np.uint8)
    canvas[4:24, 4:24] = resized_20

    # Slight blur to match MNIST stroke edges
    return cv2.GaussianBlur(canvas, (3, 3), 0)

try:
    crop_size = 320
    cy, cx = height // 2, width // 2
    y0, y1 = cy - crop_size // 2, cy + crop_size // 2
    x0, x1 = cx - crop_size // 2, cx + crop_size // 2

    while True:
        # 1. Grab the raw YUV frame
        raw_data = process.stdout.read(bytes_per_frame)
        if len(raw_data) != bytes_per_frame:
            continue

        # 2. Extract ONLY the Grayscale (Y) channel
        luma_data = raw_data[:luma_size]
        gray = np.frombuffer(luma_data, dtype=np.uint8).reshape((height, width))

        # 3. Tight center crop (320x320) -> MNIST-normalized 28x28 uint8
        cropped = gray[y0:y1, x0:x1]
        mnist_frame = preprocess_to_mnist(cropped)

        # 4. Send exactly 784 bytes (28x28 uint8) to the ZedBoard via UDP
        sock.sendto(mnist_frame.tobytes(), (ZEDBOARD_IP, PORT))

except KeyboardInterrupt:
    print("\nShutting down pipeline.")

finally:
    process.terminate()
    sock.close()