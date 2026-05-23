import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt
import os

# =========================
# LOAD TRAINED MODEL
# =========================
model = tf.keras.models.load_model("forest_fire_cnn.h5")

# =========================
# PREDICTION FUNCTION
# =========================
def predictImage(img_path):
    if not os.path.exists(img_path):
        print("Image path not found!")
        return

    img = image.load_img(img_path, target_size=(150,150))
    plt.imshow(img)
    plt.axis('off')

    img_array = image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)[0][0]

    if prediction > 0.5:
        plt.title("NO FIRE 🔵", fontsize=20)
    else:
        plt.title("FIRE 🔥", fontsize=20)

    print("Prediction value:", prediction)
    plt.show()

# =========================
# TEST WITH SAMPLE IMAGE
# =========================
# =========================
# AUTO PICK ANY TEST IMAGE
# =========================
import random

base_test_dir = "dataset/forest_fire/Testing"

# randomly choose class folder
class_name = random.choice(os.listdir(base_test_dir))
class_dir = os.path.join(base_test_dir, class_name)

# randomly choose image from that class
img_name = random.choice(os.listdir(class_dir))
img_path = os.path.join(class_dir, img_name)

print("Testing image:", img_path)
print("Actual label:", class_name.upper())

predictImage(img_path)
