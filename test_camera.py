import cv2
import requests
import numpy as np

url = "http://10.69.161.98/capture"   # your ESP32 IP

while True:
    try:
        response = requests.get(url, timeout=5)

        if response.status_code != 200:
            print("Failed to get image ❌")
            continue

        img_array = np.frombuffer(response.content, np.uint8)
        frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

        if frame is None:
            print("Frame decode failed ❌")
            continue

        cv2.imshow("ESP32 Camera", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    except Exception as e:
        print("Error:", e)

cv2.destroyAllWindows()