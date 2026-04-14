import os
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image

# ── Constants ────────────────────────────────────────────────────────────────
IMG_SIZE    = 384   # EfficientNetV2S native resolution (TF version used 224; PyTorch weights expect 384)
BATCH_SIZE  = 32
NUM_CLASSES = 2
EPOCHS      = 5
LR          = 1e-2
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Using device: {DEVICE}")

# ── Dataset ───────────────────────────────────────────────────────────────────
class MURADataset(Dataset):
    """
    Reads a CSV of image paths.
    Label = 1 if 'positive' appears in the path (abnormal), else 0 (normal).
    """
    def __init__(self, csv_path: str, transform=None):
        df = pd.read_csv(csv_path, header=None, names=["path"])
        self.paths     = df["path"].values
        self.labels    = df["path"].str.contains("positive").astype(int).values
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        image = Image.open(self.paths[idx]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, self.labels[idx]


# ── Transforms ────────────────────────────────────────────────────────────────
# Using ImageNet mean/std since the backbone weights were trained on ImageNet
_mean = [0.485, 0.456, 0.406]
_std  = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(degrees=15),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    transforms.ToTensor(),
    transforms.Normalize(mean=_mean, std=_std),
])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=_mean, std=_std),
])

# ── DataLoaders ───────────────────────────────────────────────────────────────
train_dataset = MURADataset("train_image_paths.csv", transform=train_transform)
val_dataset   = MURADataset("valid_image_paths.csv", transform=val_transform)

train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True,
    num_workers=4, pin_memory=True
)
val_loader = DataLoader(
    val_dataset, batch_size=BATCH_SIZE, shuffle=False,
    num_workers=4, pin_memory=True
)

# ── Model ─────────────────────────────────────────────────────────────────────
# Load EfficientNetV2-S pre-trained on ImageNet
# Docs: https://docs.pytorch.org/vision/main/models/efficientnetv2.html
model = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.IMAGENET1K_V1)

# Freeze the entire backbone — only the new head will be trained
for param in model.parameters():
    param.requires_grad = False

# Replace the classifier head to match our binary task
# torchvision EfficientNet already has avgpool + flatten built in before model.classifier,
# so we just rebuild the classifier block (mirrors: BN → Dropout → Dense from the TF version)
in_features = model.classifier[1].in_features
model.classifier = nn.Sequential(
    nn.BatchNorm1d(in_features),
    nn.Dropout(p=0.2),
    nn.Linear(in_features, NUM_CLASSES),
)

model = model.to(DEVICE)

# ── Training Setup ────────────────────────────────────────────────────────────
criterion = nn.CrossEntropyLoss()
# Only pass classifier params since backbone is frozen
optimizer = torch.optim.Adam(model.classifier.parameters(), lr=LR)


def run_epoch(loader, is_train: bool):
    model.train(is_train)
    total_loss, correct, total = 0.0, 0, 0

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            if is_train:
                optimizer.zero_grad()

            logits = model(images)
            loss   = criterion(logits, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds       = logits.argmax(dim=1)
            correct    += (preds == labels).sum().item()
            total      += images.size(0)

    return total_loss / total, correct / total


# ── Training Loop ─────────────────────────────────────────────────────────────
print("Starting training")
for epoch in range(1, EPOCHS + 1):
    train_loss, train_acc = run_epoch(train_loader, is_train=True)
    val_loss,   val_acc   = run_epoch(val_loader,   is_train=False)
    print(
        f"Epoch {epoch}/{EPOCHS}  |  "
        f"Train Loss: {train_loss:.4f}  Train Acc: {train_acc:.4f}  |  "
        f"Val Loss: {val_loss:.4f}  Val Acc: {val_acc:.4f}"
    )

# ── Save ──────────────────────────────────────────────────────────────────────
os.makedirs("../Models", exist_ok=True)
torch.save(model.state_dict(), "../Models/mura_efficientnet.pth")
print("Saved → ../Models/mura_efficientnet.pth")
