from ultralytics import YOLO
import cv2
import requests
import numpy as np

# Load pretrained YOLO model
model = YOLO("yolov8n.pt")

# ESP32 Camera URL
url = "http://10.69.161.98/capture"

while True:
    try:
        response = requests.get(url, timeout=3)
    except:
        continue

    if response.status_code == 200:
        img_array = np.asarray(bytearray(response.content), dtype=np.uint8)
        frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

        if frame is None:
            continue

        # 🔥 Run YOLO detection
        results = model(frame)

        for r in results:
            boxes = r.boxes

            for box in boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])

                # ⚠️ YOLO default model DOES NOT know "fire"
                # So we will treat "person/car/etc" as ignore
                # Only show high confidence objects for now

                if conf > 0.5:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                    label = f"{model.names[cls]} {conf:.2f}"

                    cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
                    cv2.putText(frame, label, (x1, y1-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

        cv2.imshow("YOLO Detection", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

cv2.destroyAllWindows()