import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import os
import json

# =========================
# SETTINGS
# =========================
MODEL_PATH = "sign_language_model.keras"
TEST_FOLDER = "test_images"
IMG_SIZE = (224, 224)

# =========================
# LOAD MODEL
# =========================
model = tf.keras.models.load_model(MODEL_PATH)
print("Model Loaded Successfully ✅")

# =========================
# CLASS NAMES
# =========================
# Load from json if exists, otherwise fallback to sorted dataset folders
if os.path.exists("class_names.json"):
    with open("class_names.json", "r") as f:
        class_names = json.load(f)
else:
    class_names = sorted(os.listdir("dataset"))

print("Classes loaded:", class_names)

# =========================
# LOOP THROUGH ALL IMAGES
# =========================
for img_name in os.listdir(TEST_FOLDER):

    img_path = os.path.join(TEST_FOLDER, img_name)

    # Skip non-image files
    if not img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
        continue

    img = image.load_img(img_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    # ✅ NO manual normalization — model handles it via Rescaling layer

    predictions = model.predict(img_array, verbose=0)
    predicted_class = np.argmax(predictions, axis=1)[0]
    confidence = np.max(predictions)

    print(f"{img_name} → {class_names[predicted_class]} ({confidence*100:.2f}%)")