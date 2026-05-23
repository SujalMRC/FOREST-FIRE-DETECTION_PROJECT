import cv2
import requests
import numpy as np
import time
from ultralytics import YOLO

# Load trained YOLO model
model = YOLO("best.pt")

# ESP32 capture URL (update if IP changes)
url = "http://10.89.73.98/capture"

print("Starting Fire Detection... Press ESC to exit")

while True:
    try:
        # Get image from ESP32
        response = requests.get(url, timeout=10)

        # Convert response to image
        img_array = np.frombuffer(response.content, np.uint8)
        frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

        if frame is None:
            print("No frame received")
            continue

        # YOLO tracking for stable boxes
        results = model.track(frame, conf=0.3, persist=True)

        # Draw bounding boxes
        if results[0].boxes is not None:
            for box in results[0].boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                cv2.putText(
                    frame,
                    f"FIRE {conf:.2f}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2
                )

        # Show output
        cv2.imshow("Fire Detection", frame)

        # Small delay to reduce ESP load
        time.sleep(0.2)

        # Exit on ESC
        if cv2.waitKey(1) & 0xFF == 27:
            break

    except Exception as e:
        print("Retrying...", e)
        time.sleep(1)

cv2.destroyAllWindows()