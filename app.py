"""
app.py — Flask Sign Language Detection (PyTorch + MediaPipe)
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
import mediapipe as mp
from torchvision import transforms, models
from flask import Flask, render_template, Response
from collections import Counter

app = Flask(__name__)

# ============================================================
# SETTINGS
# ============================================================
MODEL_PATH           = "sign_language_model.pth"
CONFIDENCE_THRESHOLD = 0.50
BUFFER_SIZE          = 7
PADDING              = 30

# ============================================================
# LOAD MODEL
# ============================================================
device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
checkpoint  = torch.load(MODEL_PATH, map_location=device)
class_names = checkpoint["class_names"]
img_size    = checkpoint["img_size"]
num_classes = len(class_names)

model = models.mobilenet_v2(weights=None)
in_features = model.classifier[1].in_features
model.classifier = nn.Sequential(
    nn.Dropout(0.4),
    nn.Linear(in_features, 256),
    nn.ReLU(),
    nn.BatchNorm1d(256),
    nn.Dropout(0.2),
    nn.Linear(256, 128),
    nn.ReLU(),
    nn.Linear(128, num_classes)
)
model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(device)
model.eval()
print(f"✅ Model loaded on {device}")

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((img_size, img_size)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles  = mp.solutions.drawing_styles

hands_detector = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

prediction_buffer = []

def generate_frames():
    global prediction_buffer
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame     = cv2.flip(frame, 1)
        h, w, _   = frame.shape
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results   = hands_detector.process(frame_rgb)

        confidence    = 0.0
        display_label = "No Hand Detected"
        color         = (0, 100, 255)
        hand_box      = None

        if results.multi_hand_landmarks:
            landmarks = results.multi_hand_landmarks[0]
            mp_drawing.draw_landmarks(frame, landmarks, mp_hands.HAND_CONNECTIONS,
                mp_styles.get_default_hand_landmarks_style(),
                mp_styles.get_default_hand_connections_style())

            xs = [lm.x * w for lm in landmarks.landmark]
            ys = [lm.y * h for lm in landmarks.landmark]
            x1 = max(0, int(min(xs)) - PADDING)
            y1 = max(0, int(min(ys)) - PADDING)
            x2 = min(w, int(max(xs)) + PADDING)
            y2 = min(h, int(max(ys)) + PADDING)
            hand_box = (x1, y1, x2, y2)

            hand_crop = frame_rgb[y1:y2, x1:x2]
            if hand_crop.size > 0:
                img_tensor = transform(hand_crop).unsqueeze(0).to(device)
                with torch.no_grad():
                    output     = model(img_tensor)
                    probs      = torch.softmax(output, dim=1)[0]
                    confidence = float(probs.max())
                    pred_label = class_names[int(probs.argmax())]

                if confidence >= CONFIDENCE_THRESHOLD:
                    prediction_buffer.append(pred_label)
                else:
                    prediction_buffer.append("?")
                if len(prediction_buffer) > BUFFER_SIZE:
                    prediction_buffer.pop(0)

                display_label = "Detecting..."
                color         = (0, 200, 255)
                if len(prediction_buffer) == BUFFER_SIZE:
                    non_null = [p for p in prediction_buffer if p != "?"]
                    if len(non_null) >= int(BUFFER_SIZE * 0.6):
                        top_label, top_count = Counter(non_null).most_common(1)[0]
                        if top_count >= int(BUFFER_SIZE * 0.6):
                            display_label = f"{top_label}  ({confidence*100:.1f}%)"
                            color         = (0, 255, 0)
        else:
            prediction_buffer.clear()

        if hand_box:
            x1, y1, x2, y2 = hand_box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.rectangle(frame, (x1, max(y1-40,0)), (x2, y1), color, -1)
            cv2.putText(frame, display_label, (x1+5, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0,0,0), 2)
            bar_w = int((x2-x1) * confidence)
            cv2.rectangle(frame, (x1, y2+5), (x1+bar_w, y2+18), (0,255,100), -1)
            cv2.rectangle(frame, (x1, y2+5), (x2, y2+18), (150,150,150), 1)
        else:
            cv2.putText(frame, "Show your hand to the camera",
                        (w//2-180, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0,100,255), 2)

        ret2, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
    cap.release()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(debug=False, host='127.0.0.1', port=5000)