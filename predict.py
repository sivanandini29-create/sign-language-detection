import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import cv2

print("Loading trained model...")

# Load saved model
model = load_model("sign_language_model.keras")

print("Model loaded successfully!")

# Load test image (change filename if needed)
img = cv2.imread("test_image.png")

# Resize to 224x224 to match training
img = cv2.resize(img, (224, 224))

# Normalize to [0, 1]
img = img / 255.0

# Reshape to match model input (batch_size, height, width, channels)
img = img.reshape(1, 224, 224, 3)

# Predict
prediction = model.predict(img)

# Get class index
predicted_class = np.argmax(prediction)

print("Predicted Class Index:", predicted_class)

labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

print("Predicted Letter:", labels[predicted_class])
