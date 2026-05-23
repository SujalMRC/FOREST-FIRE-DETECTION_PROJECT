import tensorflow as tf
import numpy as np
import requests
import cv2

# Load model
model = tf.keras.models.load_model("forest_fire_cnn.h5")

# ESP32 URL
url = "http://10.69.161.98/capture"

print("Fetching image...")

while True:
    response = requests.get(url)

    if response.status_code == 200:
        img_array = np.asarray(bytearray(response.content), dtype=np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

        display_img = img.copy()

        img_resized = cv2.resize(img, (150,150))
        img_resized = img_resized / 255.0
        img_resized = np.expand_dims(img_resized, axis=0)

        prediction = model.predict(img_resized)[0][0]

        if prediction > 0.5:
            label = "NO FIRE"
            color = (255, 0, 0)
        else:
            label = "FIRE"
            color = (0, 0, 255)

        cv2.putText(display_img, label, (20,50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)

        cv2.imshow("Fire Detection", display_img)

        # Press ESC to stop
        if cv2.waitKey(1) & 0xFF == 27:
            break

cv2.destroyAllWindows()