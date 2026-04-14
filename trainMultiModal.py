import os
import pickle
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms, models
from sklearn.preprocessing import StandardScaler
from PIL import Image

# ── Constants ────────────────────────────────────────────────────────────────
IMG_SIZE             = 384
BATCH_SIZE           = 32
NUM_CLASSES          = 7   # bone_cancer | osteoporosis | osteomyelitis | pagets | normal | sprain | fracture
NUM_TABULAR_FEATURES = 8   # age | bp_sys | bp_dia | spo2 | calcium | height_cm | weight_kg | gender
EPOCHS               = 20
LR                   = 1e-3
# Windows spawns new processes for each DataLoader worker which re-imports
# the module, causing infinite recursion without a __main__ guard.
NUM_WORKERS          = 0 if os.name == "nt" else 4
DEVICE               = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Dataset ───────────────────────────────────────────────────────────────────
class BoneDataset(Dataset):
    """
    Expects a CSV with columns:
        image_path | age | bp_sys | bp_dia | spo2 | calcium |
        height_cm | weight_kg | gender | label

    label is an integer: 0=bone_cancer, 1=osteoporosis, 2=osteomyelitis, 3=pagets, 4=normal, 5=sprain, 6=fracture
    Pass a fitted StandardScaler via `scaler` to z-score the tabular features at load time.
    """
    TABULAR_COLS = ["age", "bp_sys", "bp_dia", "spo2", "calcium", "height_cm", "weight_kg", "gender"]

    def __init__(self, dataframe: pd.DataFrame, transform=None, scaler=None):
        self.df        = dataframe.reset_index(drop=True).copy()
        self.transform = transform
        if scaler is not None:
            self.df[self.TABULAR_COLS] = scaler.transform(self.df[self.TABULAR_COLS])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        image = Image.open(row["image_path"]).convert("RGB")
        if self.transform:
            image = self.transform(image)

        tabular = torch.tensor(
            row[self.TABULAR_COLS].values.astype("float32"),
            dtype=torch.float32
        )

        label = int(row["label"])
        return image, tabular, label


# ── Transforms ────────────────────────────────────────────────────────────────
_mean = [0.485, 0.456, 0.406]
_std  = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(degrees=15),
    transforms.ToTensor(),
    transforms.Normalize(mean=_mean, std=_std),
])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=_mean, std=_std),
])


# ── Vision Feature Extractor (from MURA fine-tune) ────────────────────────────
def load_mura_backbone(weights_path: str) -> nn.Module:
    """
    Rebuilds the EfficientNetV2-S with the same head used in EfficientNetFineTune.py,
    loads saved weights, then strips the head to produce a 1280-d feature extractor.
    """
    base        = models.efficientnet_v2_s(weights=None)
    in_features = base.classifier[1].in_features    # 1280 for V2-S

    base.classifier = nn.Sequential(
        nn.BatchNorm1d(in_features),
        nn.Dropout(p=0.2),
        nn.Linear(in_features, 2),
    )

    base.load_state_dict(torch.load(weights_path, map_location=DEVICE))
    base.classifier = nn.Identity()

    for param in base.parameters():
        param.requires_grad = False

    return base.to(DEVICE)


# ── Multimodal Model ──────────────────────────────────────────────────────────
class MultimodalBoneClassifier(nn.Module):
    """
    Fuses EfficientNetV2-S image features (1280-d) with tabular MLP features,
    then classifies into NUM_CLASSES bone conditions.

    Architecture:
        Image branch  : MURA EfficientNet → 1280-d feature vector
        Tabular branch: FC(8→64) → FC(64→128) → BN → 128-d feature vector
        Fusion        : Concat(1280 + 128) → FC(256) → Dropout → FC(NUM_CLASSES)
    """
    def __init__(self, vision_backbone: nn.Module, tabular_dim: int, num_classes: int):
        super().__init__()
        self.vision_backbone = vision_backbone

        self.tabular_mlp = nn.Sequential(
            nn.Linear(tabular_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
        )

        fused_dim = 1280 + 128
        self.fusion_head = nn.Sequential(
            nn.Linear(fused_dim, 256),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, image, tabular):
        vision_feats  = self.vision_backbone(image)
        tabular_feats = self.tabular_mlp(tabular)
        fused         = torch.cat([vision_feats, tabular_feats], dim=1)
        return self.fusion_head(fused)


# ── Run one epoch ─────────────────────────────────────────────────────────────
def run_epoch(model, loader, criterion, optimizer, is_train: bool):
    model.train(is_train)
    total_loss, correct, total = 0.0, 0, 0

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for images, tabular, labels in loader:
            images  = images.to(DEVICE)
            tabular = tabular.to(DEVICE)
            labels  = labels.to(DEVICE)

            if is_train:
                optimizer.zero_grad()

            logits = model(images, tabular)
            loss   = criterion(logits, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds       = logits.argmax(dim=1)
            correct    += (preds == labels).sum().item()
            total      += images.size(0)

    return total_loss / total, correct / total


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print(f"Using device: {DEVICE}")
    os.makedirs("Models", exist_ok=True)

    # ── Load data ─────────────────────────────────────────────────────────────
    df       = pd.read_csv("bone_dataset.csv")
    train_df = df.sample(frac=0.8, random_state=1)
    val_df   = df.drop(train_df.index)

    # ── Fit scaler on training data only (prevent data leakage to val) ────────
    scaler = StandardScaler()
    scaler.fit(train_df[BoneDataset.TABULAR_COLS])
    with open("Models/tabular_scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    print("Scaler saved → Models/tabular_scaler.pkl")

    # ── Datasets ──────────────────────────────────────────────────────────────
    train_ds = BoneDataset(train_df, transform=train_transform, scaler=scaler)
    val_ds   = BoneDataset(val_df,   transform=val_transform,   scaler=scaler)

    # ── WeightedRandomSampler: gives each class equal representation per batch ─
    class_counts   = train_df["label"].value_counts().sort_index()
    class_weights  = 1.0 / class_counts.values.astype(float)
    sample_weights = torch.tensor(
        [class_weights[lbl] for lbl in train_df["label"].values],
        dtype=torch.float32
    )
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, sampler=sampler,
        num_workers=NUM_WORKERS, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True
    )

    # ── Build model ───────────────────────────────────────────────────────────
    vision_backbone = load_mura_backbone("Models/mura_efficientnet.pth")
    model = MultimodalBoneClassifier(vision_backbone, NUM_TABULAR_FEATURES, NUM_CLASSES).to(DEVICE)
    print(model)

    # ── Training setup ────────────────────────────────────────────────────────
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR
    )

    best_val_acc   = 0.0
    patience       = 3
    patience_count = 0

    # ── Training loop with early stopping ─────────────────────────────────────
    print("Starting training")
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, is_train=True)
        val_loss,   val_acc   = run_epoch(model, val_loader,   criterion, optimizer, is_train=False)

        print(
            f"Epoch {epoch}/{EPOCHS}  |  "
            f"Train Loss: {train_loss:.4f}  Train Acc: {train_acc:.4f}  |  "
            f"Val Loss: {val_loss:.4f}  Val Acc: {val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "Models/best_multimodal_model.pth")
            print(f"  ↳ New best saved (val_acc={val_acc:.4f})")
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

    print(f"\nTraining complete. Best val acc: {best_val_acc:.4f}")
    print("Model saved → Models/best_multimodal_model.pth")


if __name__ == "__main__":
    main()
