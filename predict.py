"""
predict.py

Run inference on a single bone X-ray using the trained multimodal model.

Usage:
    # Minimal — just supply the image, vitals default to population averages
    python predict.py --image path/to/xray.jpg

    # With patient vitals
    python predict.py --image path/to/xray.jpg \
        --age 55 --bp_sys 125 --bp_dia 80 --spo2 95 \
        --calcium 10.8 --height_cm 170 --weight_kg 78 --gender 0

    # Custom model paths
    python predict.py --image path/to/xray.jpg \
        --backbone Models/mura_efficientnet.pth \
        --model    Models/best_multimodal_model.pth

NOTE on classes:
    The current model is trained on 7 classes listed in CLASS_NAMES below.
"""

import argparse
import os
import numpy as np
import torch
import torch.nn as nn
import pickle
from torchvision import transforms, models
from PIL import Image

# ── Constants (must match trainMultiModal.py exactly) ────────────────────────
IMG_SIZE             = 384
NUM_CLASSES          = 7
NUM_TABULAR_FEATURES = 8   # age | bp_sys | bp_dia | spo2 | calcium | height_cm | weight_kg | gender
DEVICE               = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Label → display name mapping
CLASS_NAMES = {
    0: "Bone Cancer",
    1: "Osteoporosis",
    2: "Osteomyelitis",
    3: "Paget's Disease",
    4: "Normal",
    5: "Sprain",
    6: "Fracture",
}

# ── Model (mirrors trainMultiModal.py exactly) ────────────────────────────────
def _build_vision_backbone(weights_path: str) -> nn.Module:
    """Rebuild MURA EfficientNetV2-S backbone and strip the classifier head."""
    base = models.efficientnet_v2_s(weights=None)
    classifier_layer = base.classifier[1]
    in_features = classifier_layer.in_features if isinstance(classifier_layer, nn.Linear) else 1280

    # Rebuild the same binary head that was saved during MURA fine-tuning
    base.classifier = nn.Sequential(
        nn.BatchNorm1d(in_features),
        nn.Dropout(p=0.2),
        nn.Linear(in_features, 2),
    )
    base.load_state_dict(torch.load(weights_path, map_location=DEVICE))

    # Swap classifier out → pure 1280-d feature extractor
    base.classifier = nn.Identity()
    for p in base.parameters():
        p.requires_grad = False
    return base.to(DEVICE)


class MultimodalBoneClassifier(nn.Module):
    def __init__(self, vision_backbone: nn.Module, tabular_dim: int, num_classes: int):
        super().__init__()
        self.vision_backbone = vision_backbone
        self.tabular_mlp = nn.Sequential(
            nn.Linear(tabular_dim, 64), nn.ReLU(),
            nn.Linear(64, 128),         nn.ReLU(),
            nn.BatchNorm1d(128),
        )
        self.fusion_head = nn.Sequential(
            nn.Linear(1280 + 128, 256), nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, image, tabular):
        v = self.vision_backbone(image)
        t = self.tabular_mlp(tabular)
        return self.fusion_head(torch.cat([v, t], dim=1))


# ── Preprocessing ─────────────────────────────────────────────────────────────
_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std= [0.229, 0.224, 0.225]),
])

def load_image(path: str) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    return _transform(img).unsqueeze(0).to(DEVICE)   # (1, 3, H, W)

def build_tabular(args, scaler=None) -> torch.Tensor:
    row = [
        args.age, args.bp_sys, args.bp_dia, args.spo2,
        args.calcium, args.height_cm, args.weight_kg, float(args.gender),
    ]
    arr = np.array([row], dtype="float32")
    if scaler is not None:
        arr = scaler.transform(arr).astype("float32")
    return torch.tensor(arr, dtype=torch.float32).to(DEVICE)   # (1, 8)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Predict bone disease from an X-ray + patient vitals"
    )

    # Required
    parser.add_argument("--image",     required=True,
                        help="Path to the X-ray image (.jpg or .png)")

    # Model paths
    parser.add_argument("--backbone",  default="Models/mura_efficientnet.pth",
                        help="Path to MURA EfficientNet backbone weights (.pth)")
    parser.add_argument("--model",     default="Models/best_multimodal_model.pth",
                        help="Path to trained multimodal model weights (.pth)")
    parser.add_argument("--scaler",    default="Models/tabular_scaler.pkl",
                        help="Path to the fitted StandardScaler (.pkl)")

    # Patient vitals  (defaults = healthy adult population average)
    parser.add_argument("--age",       type=float, default=50.0,   help="Patient age (years)")
    parser.add_argument("--bp_sys",    type=float, default=120.0,  help="Systolic BP (mmHg)")
    parser.add_argument("--bp_dia",    type=float, default=80.0,   help="Diastolic BP (mmHg)")
    parser.add_argument("--spo2",      type=float, default=97.0,   help="O2 saturation (%%)")
    parser.add_argument("--calcium",   type=float, default=9.5,    help="Serum calcium (mg/dL)")
    parser.add_argument("--height_cm", type=float, default=170.0,  help="Height (cm)")
    parser.add_argument("--weight_kg", type=float, default=72.0,   help="Weight (kg)")
    parser.add_argument("--gender",    type=int,   default=0,
                        help="0 = Male, 1 = Female")

    args = parser.parse_args()

    print(f"\nDevice  : {DEVICE}")
    print(f"Image   : {args.image}")
    print(f"Vitals  : age={args.age}, BP={args.bp_sys}/{args.bp_dia}, "
          f"SpO2={args.spo2}%, Ca={args.calcium}, "
          f"height={args.height_cm}cm, weight={args.weight_kg}kg, "
          f"gender={'F' if args.gender else 'M'}")

    # ── Load models ───────────────────────────────────────────────────────────
    scaler = None
    if args.scaler and os.path.exists(args.scaler):
        with open(args.scaler, "rb") as f:
            scaler = pickle.load(f)
        print(f"Scaler  : {args.scaler}")
    else:
        print("Scaler  : not found — tabular features will NOT be normalized (may reduce accuracy)")

    print("\nLoading backbone ...")
    backbone = _build_vision_backbone(args.backbone)

    print("Loading multimodal model ...")
    model = MultimodalBoneClassifier(backbone, NUM_TABULAR_FEATURES, NUM_CLASSES).to(DEVICE)
    model.load_state_dict(torch.load(args.model, map_location=DEVICE))
    model.eval()

    # ── Run inference ─────────────────────────────────────────────────────────
    image   = load_image(args.image)
    tabular = build_tabular(args, scaler=scaler)

    with torch.no_grad():
        logits = model(image, tabular)
        probs  = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

    # ── Print results ─────────────────────────────────────────────────────────
    print("\n── Prediction ──────────────────────────────────────")
    for idx, (name, prob) in enumerate(zip(CLASS_NAMES.values(), probs)):
        bar   = "█" * int(prob * 40)
        marker = " ◄" if idx == int(probs.argmax()) else ""
        print(f"  {name:<20} {prob * 100:5.1f}%  {bar}{marker}")

    predicted = int(probs.argmax())
    print(f"\n  → Predicted: {CLASS_NAMES[predicted]}  "
          f"({probs[predicted] * 100:.1f}% confidence)")
    print("────────────────────────────────────────────────────\n")


if __name__ == "__main__":
    main()
