from ultralytics import YOLO
import cv2
import requests
import numpy as np

# Load model (not used for now, just kept)
model = YOLO("yolov8n.pt")

# ESP32 URL
url = "http://10.69.161.98/capture"

while True:
    print("Fetching image...")

    try:
        response = requests.get(url, timeout=3)
        print("Status:", response.status_code)
    except Exception as e:
        print("Error:", e)
        continue

    if response.status_code == 200:
        img_array = np.asarray(bytearray(response.content), dtype=np.uint8)
        frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

        if frame is None:
            print("Frame decode failed ❌")
            continue

        print("Frame received ✅")

        # Convert to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Fire color ranges
        lower1 = np.array([0, 150, 200])
        upper1 = np.array([10, 255, 255])

        lower2 = np.array([15, 150, 200])
        upper2 = np.array([35, 255, 255])

        mask1 = cv2.inRange(hsv, lower1, upper1)
        mask2 = cv2.inRange(hsv, lower2, upper2)

        mask = mask1 + mask2

        # Noise reduction
        mask = cv2.GaussianBlur(mask, (5, 5), 0)

        # Morphological cleaning
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            area = cv2.contourArea(cnt)

            if area > 1500:
                x, y, w, h = cv2.boundingRect(cnt)

                if w > 30 and h > 30:
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 3)
                    cv2.putText(frame, "FIRE !", (x, y-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # Show output
        cv2.imshow("Fire Detection", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

cv2.destroyAllWindows()