import cv2
import numpy as np
import pickle
import os

MODEL_PATH = "hand_features_model.pkl"
ENCODER_PATH = "label_encoder.pkl"
TEST_FOLDER = r"C:\ML_Projects\signlanguageproject\test_images"

# Load model and encoder
with open(MODEL_PATH, 'rb') as f:
    model = pickle.load(f)
with open(ENCODER_PATH, 'rb') as f:
    label_encoder = pickle.load(f)

print("✅ Model loaded successfully\n")
print(f"{'Image':<45} {'Prediction':<12} {'Confidence'}")
print("-" * 70)

def extract_hand_features(image):
    """Same feature extraction as train_landmarks.py"""
    try:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blurred, 100, 255, cv2.THRESH_BINARY)

        contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) == 0:
            return None

        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        perimeter = cv2.arcLength(largest_contour, True)

        if perimeter == 0 or area < 100:
            return None

        circularity = 4 * np.pi * area / (perimeter ** 2)
        hull = cv2.convexHull(largest_contour)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 0

        x, y, w, h = cv2.boundingRect(largest_contour)
        rect_area = w * h
        extent = area / rect_area if rect_area > 0 else 0
        aspect_ratio = float(w) / h if h > 0 else 0

        features = [area, perimeter, circularity, solidity, extent,
                    aspect_ratio, hull_area, w, h, w * h]
        return np.array(features, dtype=np.float32).reshape(1, -1)
    except:
        return None

correct = 0
total = 0

for img_name in sorted(os.listdir(TEST_FOLDER)):
    if not img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
        continue

    img_path = os.path.join(TEST_FOLDER, img_name)
    img = cv2.imread(img_path)
    if img is None:
        print(f"{img_name:<45} ❌ Could not read image")
        continue

    features = extract_hand_features(img)
    if features is None:
        print(f"{img_name:<45} ❌ No hand detected")
        continue

    probabilities = model.predict_proba(features)[0]
    confidence = np.max(probabilities)
    predicted_label = label_encoder.classes_[np.argmax(probabilities)]

    print(f"{img_name:<45} {predicted_label:<12} {confidence*100:.1f}%")
    total += 1

print("-" * 70)
print(f"\nProcessed {total} images.")