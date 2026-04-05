import gradio as gr
import cv2
import numpy as np
import torch
import torch.nn as nn
import mediapipe as mp
from torchvision import transforms, models
from collections import Counter
from PIL import Image

# Load model
MODEL_PATH = "sign_language_model.pth"
device = torch.device("cpu")  # Hugging Face uses CPU

checkpoint = torch.load(MODEL_PATH, map_location=device)
class_names = checkpoint["class_names"]
img_size = checkpoint["img_size"]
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
model.eval()

transform = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.5
)

def predict(image):
    image_rgb = np.array(image)
    results = hands.process(image_rgb)
    
    if not results.multi_hand_landmarks:
        return "No hand detected ✋", {name: 0.0 for name in class_names}
    
    h, w = image_rgb.shape[:2]
    landmarks = results.multi_hand_landmarks[0]
    xs = [lm.x * w for lm in landmarks.landmark]
    ys = [lm.y * h for lm in landmarks.landmark]
    x1 = max(0, int(min(xs)) - 30)
    y1 = max(0, int(min(ys)) - 30)
    x2 = min(w, int(max(xs)) + 30)
    y2 = min(h, int(max(ys)) + 30)
    
    hand_crop = image_rgb[y1:y2, x1:x2]
    if hand_crop.size == 0:
        return "Could not crop hand", {name: 0.0 for name in class_names}
    
    pil_crop = Image.fromarray(hand_crop)
    tensor = transform(pil_crop).unsqueeze(0)
    
    with torch.no_grad():
        output = model(tensor)
        probs = torch.softmax(output, dim=1)[0]
        confidence = float(probs.max())
        pred_label = class_names[int(probs.argmax())]
    
    confidences = {class_names[i]: float(probs[i]) for i in range(num_classes)}
    
    if confidence >= 0.5:
        result = f"Detected: {pred_label} ({confidence*100:.1f}%)"
    else:
        result = f"Low confidence: {pred_label} ({confidence*100:.1f}%)"
    
    return result, confidences

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Upload hand sign image"),
    outputs=[
        gr.Text(label="Prediction"),
        gr.Label(num_top_classes=5, label="Top 5 Predictions")
    ],
    title="Sign Language Detection 🤟",
    description="Upload an image of a hand sign to detect ASL alphabet",
    examples=[]
)

demo.launch()