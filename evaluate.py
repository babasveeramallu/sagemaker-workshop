"""
evaluate.py — Confusion matrix + per-class accuracy for the trained multimodal model.

Usage:
    python evaluate.py
    python evaluate.py --csv bone_dataset.csv --model Models/best_multimodal_model.pth \
                       --scaler Models/tabular_scaler.pkl --val-frac 0.2

The validation split is reproduced identically to trainMultiModal.py
(random_state=1, frac=0.8 train → remaining 20% as val).
"""

import argparse
import os
import pickle
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import transforms, models
import torch.nn as nn
from PIL import Image

# ── Constants (must match trainMultiModal.py) ─────────────────────────────────
IMG_SIZE             = 384
BATCH_SIZE           = 32
NUM_CLASSES          = 7
NUM_TABULAR_FEATURES = 8
NUM_WORKERS          = 0 if os.name == "nt" else 4
DEVICE               = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = ["bone_cancer", "osteoporosis", "osteomyelitis", "pagets_disease", "normal", "sprain", "fracture"]


# ── Inline Dataset (mirrors BoneDataset in trainMultiModal.py) ────────────────
class BoneDataset(torch.utils.data.Dataset):
    TABULAR_COLS = ["age", "bp_sys", "bp_dia", "spo2", "calcium", "height_cm", "weight_kg", "gender"]

    def __init__(self, dataframe, transform=None, scaler=None):
        self.df        = dataframe.reset_index(drop=True).copy()
        self.transform = transform
        if scaler is not None:
            self.df[self.TABULAR_COLS] = scaler.transform(self.df[self.TABULAR_COLS])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row   = self.df.iloc[idx]
        image = Image.open(row["image_path"]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        tabular = torch.tensor(row[self.TABULAR_COLS].values.astype("float32"), dtype=torch.float32)
        return image, tabular, int(row["label"])


# ── Model (mirrors MultimodalBoneClassifier in trainMultiModal.py) ────────────
def load_mura_backbone(weights_path: str) -> nn.Module:
    base = models.efficientnet_v2_s(weights=None)
    classifier_layer = base.classifier[1]
    in_features = classifier_layer.in_features if isinstance(classifier_layer, nn.Linear) else 1280
    base.classifier = nn.Sequential(
        nn.BatchNorm1d(in_features),
        nn.Dropout(p=0.2),
        nn.Linear(in_features, 2),
    )
    base.load_state_dict(torch.load(weights_path, map_location=DEVICE))
    base.classifier = nn.Identity()  # type: ignore[assignment]
    for param in base.parameters():
        param.requires_grad = False
    return base.to(DEVICE)


class MultimodalBoneClassifier(nn.Module):
    def __init__(self, vision_backbone, tabular_dim, num_classes):
        super().__init__()
        self.vision_backbone = vision_backbone
        self.tabular_mlp = nn.Sequential(
            nn.Linear(tabular_dim, 64), nn.ReLU(),
            nn.Linear(64, 128),        nn.ReLU(),
            nn.BatchNorm1d(128),
        )
        fused_dim = 1280 + 128
        self.fusion_head = nn.Sequential(
            nn.Linear(fused_dim, 256), nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, image, tabular):
        v = self.vision_backbone(image)
        t = self.tabular_mlp(tabular)
        return self.fusion_head(torch.cat([v, t], dim=1))


# ── Evaluation ────────────────────────────────────────────────────────────────
def run_evaluation(model, loader):
    """Returns (all_labels, all_preds) as numpy arrays."""
    model.eval()
    all_labels, all_preds = [], []
    with torch.no_grad():
        for images, tabular, labels in loader:
            images  = images.to(DEVICE)
            tabular = tabular.to(DEVICE)
            preds   = model(images, tabular).argmax(dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.numpy().tolist())
    return np.array(all_labels), np.array(all_preds)


def print_confusion_matrix(labels, preds, class_names):
    num_classes = len(class_names)
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for true, pred in zip(labels, preds):
        cm[true][pred] += 1

    col_width = max(len(n) for n in class_names) + 2
    header    = "True \\ Pred".ljust(col_width)
    for name in class_names:
        header += name[:col_width - 1].ljust(col_width)
    print("\nConfusion Matrix:")
    print(header)
    print("-" * len(header))
    for i, name in enumerate(class_names):
        row = name[:col_width - 1].ljust(col_width)
        for j in range(num_classes):
            row += str(cm[i][j]).ljust(col_width)
        print(row)


def print_per_class_accuracy(labels, preds, class_names):
    print("\nPer-class Accuracy:")
    for i, name in enumerate(class_names):
        mask        = labels == i
        total       = mask.sum()
        correct     = (preds[mask] == i).sum() if total > 0 else 0
        acc         = correct / total if total > 0 else float("nan")
        print(f"  {name:<20s}  {correct:>4d}/{total:<4d}  ({acc:.1%})")


def main():
    parser = argparse.ArgumentParser(description="Evaluate multimodal bone classifier")
    parser.add_argument("--csv",      default="bone_dataset.csv",
                        help="Path to the dataset CSV")
    parser.add_argument("--model",    default="Models/best_multimodal_model.pth",
                        help="Path to trained multimodal model weights (.pth)")
    parser.add_argument("--backbone", default="Models/mura_efficientnet.pth",
                        help="Path to MURA EfficientNet backbone weights (.pth)")
    parser.add_argument("--scaler",   default="Models/tabular_scaler.pkl",
                        help="Path to fitted StandardScaler (.pkl)")
    parser.add_argument("--val-frac", type=float, default=0.2,
                        help="Fraction of data used as validation split (default 0.2)")
    args = parser.parse_args()

    # ── Validate paths ────────────────────────────────────────────────────────
    for path, label in [
        (args.csv,      "Dataset CSV"),
        (args.model,    "Multimodal model"),
        (args.backbone, "MURA backbone"),
    ]:
        if not os.path.exists(path):
            sys.exit(f"[ERROR] {label} not found: {path}\n"
                     "Run trainMultiModal.py first to generate model weights.")

    # ── Load scaler ───────────────────────────────────────────────────────────
    scaler = None
    if os.path.exists(args.scaler):
        with open(args.scaler, "rb") as f:
            scaler = pickle.load(f)
        print(f"Scaler loaded  : {args.scaler}")
    else:
        print(f"[WARNING] Scaler not found at {args.scaler}. Tabular features will NOT be normalized.")

    # ── Reproduce val split (must match trainMultiModal.py) ───────────────────
    df       = pd.read_csv(args.csv)
    train_df = df.sample(frac=1.0 - args.val_frac, random_state=1)
    val_df   = df.drop(train_df.index)
    print(f"Validation set : {len(val_df)} samples  (train_frac={1 - args.val_frac:.0%}, seed=1)")

    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_ds     = BoneDataset(val_df, transform=val_transform, scaler=scaler)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    # ── Build + load model ────────────────────────────────────────────────────
    print(f"Device         : {DEVICE}")
    backbone = load_mura_backbone(args.backbone)
    model    = MultimodalBoneClassifier(backbone, NUM_TABULAR_FEATURES, NUM_CLASSES).to(DEVICE)
    model.load_state_dict(torch.load(args.model, map_location=DEVICE))
    print(f"Model loaded   : {args.model}")

    # ── Evaluate ──────────────────────────────────────────────────────────────
    print("\nRunning inference on validation set ...")
    labels, preds = run_evaluation(model, val_loader)

    overall_acc = (labels == preds).mean()
    print(f"\nOverall Accuracy: {overall_acc:.4f}  ({(labels == preds).sum()}/{len(labels)})")

    print_per_class_accuracy(labels, preds, CLASS_NAMES)
    print_confusion_matrix(labels, preds, CLASS_NAMES)


if __name__ == "__main__":
    main()
