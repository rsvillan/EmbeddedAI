import socket
import cv2
import numpy as np

# --- Network Configuration ---
ZEDBOARD_IP = "192.168.10.2"
PORT = 8080

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

def send_synthetic_digit(digit):
    # 1. Create a completely blank 28x28 black canvas (0s)
    img = np.zeros((28, 28), dtype=np.uint8)

    # 2. Setup the font and text parameters
    text = str(digit)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.8
    thickness = 2

    # 3. Calculate math to perfectly center the digit in the 28x28 box
    text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
    text_x = (28 - text_size[0]) // 2
    text_y = (28 + text_size[1]) // 2

    # 4. Draw the white digit (255) onto the black canvas
    cv2.putText(img, text, (text_x, text_y), font, font_scale, 255, thickness, cv2.LINE_AA)

    # 5. Add a slight Gaussian blur. CNNs trained on MNIST expect thick,
    # slightly fuzzy handwritten edges, not razor-sharp computer pixels.
    img = cv2.GaussianBlur(img, (3, 3), 0)

    # 6. Flatten the 2D array into exactly 784 bytes and send it via UDP
    pixel_buffer = img.flatten()
    sock.sendto(pixel_buffer.tobytes(), (ZEDBOARD_IP, PORT))

    print(f"--> Sent perfect synthetic '{digit}' (784 bytes) to {ZEDBOARD_IP}:{PORT}")

if __name__ == "__main__":
    print(f"Targeting ZedBoard at {ZEDBOARD_IP}:{PORT}")

    while True:
        try:
            user_input = input("\nEnter a digit (0-9) to send to the ZedBoard, or 'q' to quit: ")

            if user_input.lower() == 'q':
                print("Exiting test tool.")
                break

            digit = int(user_input)
            if 0 <= digit <= 9:
                send_synthetic_digit(digit)
            else:
                print("⚠️ Please enter a single digit between 0 and 9.")

        except ValueError:
            print("⚠️ Invalid input. Please enter a number.")
