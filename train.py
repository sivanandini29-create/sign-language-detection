"""
train.py — Sign Language CNN (PyTorch + CUDA)
=============================================
Switched from TensorFlow to PyTorch because:
- TF 2.10 DirectML plugin has broken OpKernel registrations
- PyTorch works natively with CUDA 13.x on RTX 3050
- Same MobileNetV2 architecture, same MediaPipe crop pipeline
"""

import os
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from collections import defaultdict

# ============================================================
# SETTINGS
# ============================================================
CACHE_DIR    = "mediapipe_crops"
CLASSES_JSON = "class_names.json"
IMG_SIZE     = 96
BATCH_SIZE   = 64         # GPU can handle this
EPOCHS_BASE  = 15
EPOCHS_FINE  = 10
LR_BASE      = 1e-3
LR_FINE      = 1e-5
DROPOUT      = 0.4
SEED         = 42
VAL_SPLIT    = 0.2
MODEL_SAVE   = "sign_language_model.pth"

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ============================================================
# DEVICE — Auto-selects GPU if available
# ============================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ Device: {device}")
if device.type == "cuda":
    print(f"   GPU: {torch.cuda.get_device_name(0)}")
    print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# ============================================================
# LOAD CLASS NAMES
# ============================================================
if os.path.exists(CLASSES_JSON):
    with open(CLASSES_JSON) as f:
        class_names = json.load(f)
else:
    class_names = sorted([
        d for d in os.listdir(CACHE_DIR)
        if os.path.isdir(os.path.join(CACHE_DIR, d))
    ])
    with open(CLASSES_JSON, "w") as f:
        json.dump(class_names, f)

num_classes  = len(class_names)
class_to_idx = {c: i for i, c in enumerate(class_names)}
print(f"✅ Classes ({num_classes}): {class_names}")

# ============================================================
# BUILD FILE PATH LISTS
# ============================================================
all_paths, all_labels = [], []

for class_name in class_names:
    class_dir = os.path.join(CACHE_DIR, class_name)
    if not os.path.isdir(class_dir):
        continue
    for fname in os.listdir(class_dir):
        if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
            all_paths.append(os.path.join(class_dir, fname))
            all_labels.append(class_to_idx[class_name])

print(f"✅ Total images: {len(all_paths)}")

# Shuffle + split
combined = list(zip(all_paths, all_labels))
random.shuffle(combined)
all_paths, all_labels = zip(*combined)

split = int(len(all_paths) * (1 - VAL_SPLIT))
train_paths,  val_paths  = list(all_paths[:split]),  list(all_paths[split:])
train_labels, val_labels = list(all_labels[:split]), list(all_labels[split:])
print(f"Train: {len(train_paths)} | Val: {len(val_paths)}")

# ============================================================
# DATASET CLASS
# ============================================================
class SignDataset(Dataset):
    def __init__(self, paths, labels, transform=None):
        self.paths     = paths
        self.labels    = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]

# ============================================================
# TRANSFORMS
# MobileNetV2 expects ImageNet normalization
# NOTE: No horizontal flip — B/D and P/Q are mirror pairs
# ============================================================
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomRotation(15),
    transforms.RandomAffine(0, translate=(0.1, 0.1), scale=(0.85, 1.15)),
    transforms.ColorJitter(brightness=0.3, contrast=0.3),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

train_dataset = SignDataset(train_paths, train_labels, train_transform)
val_dataset   = SignDataset(val_paths,   val_labels,   val_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                          shuffle=True, num_workers=0, pin_memory=False)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE,
                          shuffle=False, num_workers=0, pin_memory=False)

# ============================================================
# MODEL — MobileNetV2 with custom head
# ============================================================
model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)

# Freeze all base layers for Phase 1
for param in model.parameters():
    param.requires_grad = False

# Replace classifier head
in_features = model.classifier[1].in_features
model.classifier = nn.Sequential(
    nn.Dropout(DROPOUT),
    nn.Linear(in_features, 256),
    nn.ReLU(),
    nn.BatchNorm1d(256),
    nn.Dropout(DROPOUT / 2),
    nn.Linear(256, 128),
    nn.ReLU(),
    nn.Linear(128, num_classes)
)

model = model.to(device)
print(f"\nModel ready. Trainable params: "
      f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

# ============================================================
# TRAINING HELPERS
# ============================================================
criterion = nn.CrossEntropyLoss()

def run_epoch(loader, model, optimizer=None, train=True):
    model.train() if train else model.eval()
    total_loss, correct, total = 0.0, 0, 0

    with torch.set_grad_enabled(train):
        for imgs, labels in loader:
            imgs   = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            outputs = model(imgs)
            loss    = criterion(outputs, labels)

            if train and optimizer:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * imgs.size(0)
            correct    += (outputs.argmax(1) == labels).sum().item()
            total      += imgs.size(0)

    return total_loss / total, correct / total

def train_phase(phase_name, epochs, optimizer, scheduler=None):
    history = defaultdict(list)
    best_val_acc = 0.0
    patience_count = 0
    PATIENCE = 5

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = run_epoch(train_loader, model, optimizer, train=True)
        val_loss,   val_acc   = run_epoch(val_loader,   model, train=False)

        if scheduler:
            scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(f"[{phase_name}] Epoch {epoch:02d}/{epochs} | "
              f"Train: {train_acc*100:.1f}% ({train_loss:.4f}) | "
              f"Val: {val_acc*100:.1f}% ({val_loss:.4f})")

        # Save best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), f"best_{phase_name.lower().replace(' ','_')}.pth")
            print(f"  ✅ Best val accuracy saved: {best_val_acc*100:.2f}%")
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= PATIENCE:
                print(f"  ⏹ Early stopping at epoch {epoch}")
                break

    # Restore best weights
    best_path = f"best_{phase_name.lower().replace(' ','_')}.pth"
    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path))
        print(f"  🔁 Restored best weights ({best_val_acc*100:.2f}% val acc)")

    return history

# ============================================================
# PHASE 1: TRAIN HEAD ONLY (base frozen)
# ============================================================
print("\n🚀 Phase 1: Training head (base frozen)...")
optimizer1  = optim.Adam(model.classifier.parameters(), lr=LR_BASE)
scheduler1  = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer1, factor=0.5, patience=3, verbose=True)
history1 = train_phase("Phase 1", EPOCHS_BASE, optimizer1, scheduler1)

# ============================================================
# PHASE 2: FINE-TUNE LAST 5 BLOCKS OF MOBILENETV2
# ============================================================
print("\n🔓 Unfreezing top layers for fine-tuning...")

# Unfreeze last 5 feature blocks + classifier
blocks_to_unfreeze = list(model.features.children())[-5:]
for block in blocks_to_unfreeze:
    for param in block.parameters():
        param.requires_grad = True
for param in model.classifier.parameters():
    param.requires_grad = True

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Trainable params after unfreeze: {trainable:,}")

print("\n🚀 Phase 2: Fine-tuning...")
optimizer2 = optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()), lr=LR_FINE)
scheduler2 = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer2, factor=0.3, patience=3, verbose=True)
history2 = train_phase("Phase 2", EPOCHS_FINE, optimizer2, scheduler2)

# ============================================================
# SAVE FINAL MODEL + METADATA
# ============================================================
torch.save({
    "model_state_dict": model.state_dict(),
    "class_names":      class_names,
    "img_size":         IMG_SIZE,
}, MODEL_SAVE)
print(f"\n✅ Model saved → {MODEL_SAVE}")

# ============================================================
# EVALUATION
# ============================================================
print("\n📊 Evaluating on validation set...")
model.eval()
y_true, y_pred = [], []

with torch.no_grad():
    for imgs, labels in val_loader:
        imgs    = imgs.to(device)
        outputs = model(imgs)
        preds   = outputs.argmax(1).cpu().numpy()
        y_pred.extend(preds)
        y_true.extend(labels.numpy())

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(18, 15))
sns.heatmap(cm, annot=True, fmt="d",
            xticklabels=class_names, yticklabels=class_names, cmap="Blues")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=100)
plt.close()
print("✅ confusion_matrix.png saved")

# Training curves
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
split = len(history1["train_acc"])
all_acc     = history1["train_acc"] + history2["train_acc"]
all_val_acc = history1["val_acc"]   + history2["val_acc"]
all_loss    = history1["train_loss"]+ history2["train_loss"]
all_val_loss= history1["val_loss"]  + history2["val_loss"]

axes[0].plot(all_acc, label="Train"); axes[0].plot(all_val_acc, label="Val")
axes[0].axvline(split, color="r", linestyle="--", label="Fine-tune start")
axes[0].set_title("Accuracy"); axes[0].legend()

axes[1].plot(all_loss, label="Train"); axes[1].plot(all_val_loss, label="Val")
axes[1].axvline(split, color="r", linestyle="--")
axes[1].set_title("Loss"); axes[1].legend()

plt.tight_layout()
plt.savefig("training_curves.png", dpi=100)
plt.close()
print("✅ training_curves.png saved")

print("\n📋 Classification Report:")
print(classification_report(y_true, y_pred, target_names=class_names))