"""
build_csv.py

Scans all your dataset folders and builds the unified bone_dataset.csv
that trainMultiModal.py expects.

Expected folder structure (put everything under datasets/):
    datasets/
        bone_cancer/          ← from Kaggle (ziya07/bone-cancer-detection-dataset)
        osteoporosis/         ← from Kaggle (mohamedgobara/multi-class-knee-osteoporosis-x-ray-dataset)
        osteomyelitis/        ← from collect_rare_diseases.py
        pagets_disease/       ← from collect_rare_diseases.py
        normal/               ← pulled from MURA (negative/normal cases) or Open-i normal studies
        sprain/               ← public trauma studies from Open-i
        fracture/             ← public trauma studies from Open-i

Output: bone_dataset.csv with columns:
    image_path | patient_name | gender | age | bp_sys | bp_dia | spo2 | calcium | height_cm | weight_kg | label

Since we don't have real patient tabular data paired per-image, this script
generates plausible synthetic vitals per class based on typical clinical ranges.
Replace with real MIMIC-III data if/when available.

Label mapping:
    0 = bone_cancer
    1 = osteoporosis
    2 = osteomyelitis
    3 = pagets_disease
    4 = normal
    5 = sprain
    6 = fracture
"""

import os
import random
import pandas as pd
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
DATASETS_DIR = Path("datasets")
OUTPUT_CSV   = Path("bone_dataset.csv")
EXTENSIONS   = {".jpg", ".jpeg", ".png"}
RANDOM_SEED  = 42
random.seed(RANDOM_SEED)

# ── Patient name pool ─────────────────────────────────────────────────────────
_FIRST_MALE   = ["James", "John", "Robert", "Michael", "William", "David",
                 "Richard", "Joseph", "Thomas", "Charles", "Daniel", "Matthew",
                 "Anthony", "Mark", "Donald", "Steven", "Paul", "Andrew",
                 "Kenneth", "Joshua", "Kevin", "Brian", "George", "Timothy"]
_FIRST_FEMALE = ["Mary", "Patricia", "Jennifer", "Linda", "Barbara", "Susan",
                 "Jessica", "Sarah", "Karen", "Lisa", "Nancy", "Betty",
                 "Margaret", "Sandra", "Ashley", "Dorothy", "Kimberly", "Emily",
                 "Donna", "Michelle", "Carol", "Amanda", "Melissa", "Deborah"]
_LAST         = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia",
                 "Miller", "Davis", "Martinez", "Wilson", "Anderson", "Taylor",
                 "Thomas", "Hernandez", "Moore", "Martin", "Jackson", "Thompson",
                 "White", "Lopez", "Lee", "Gonzalez", "Harris", "Clark"]

def generate_patient(label: int) -> dict:
    """Returns name, gender (0=Male, 1=Female), and sampled vitals for the given class."""
    # Osteoporosis skews female; trauma classes skew slightly male; others ~50/50
    female_prob = {0: 0.50, 1: 0.75, 2: 0.40, 3: 0.45, 4: 0.50, 5: 0.45, 6: 0.42}.get(label, 0.50)
    is_female   = random.random() < female_prob
    gender      = 1 if is_female else 0
    first       = random.choice(_FIRST_FEMALE if is_female else _FIRST_MALE)
    last        = random.choice(_LAST)
    name        = f"{first} {last}"
    return name, gender

# ── Class definitions ─────────────────────────────────────────────────────────
# (folder_name, label_int, display_name)
CLASSES = [
    ("bone_cancer",    0, "Bone Cancer"),
    ("osteoporosis",   1, "Osteoporosis"),
    ("osteomyelitis",  2, "Osteomyelitis"),
    ("pagets_disease", 3, "Paget's Disease"),
    ("normal",         4, "Normal"),
    ("sprain",         5, "Sprain"),
    ("fracture",       6, "Fracture"),
]

# ── Synthetic vital ranges per class ─────────────────────────────────────────
# These are approximate plausible clinical ranges for demo purposes.
# Format: (mean, std_dev)  — values are clamped to realistic bounds after sampling
VITALS_BY_CLASS = {
    0: {  # Bone Cancer — often elevated calcium (hypercalcemia), slightly lower SpO2
        "age"    : (55, 12),
        "bp_sys" : (125, 15),
        "bp_dia" : (80, 10),
        "spo2"   : (95, 2),
        "calcium": (10.8, 1.2),    # often elevated (hypercalcemia of malignancy)
        "height_cm": (170, 10),
        "weight_kg": (78, 15),
    },
    1: {  # Osteoporosis — older patients, lower body weight (bone loss), slightly low calcium
        "age"    : (68, 10),
        "bp_sys" : (135, 18),
        "bp_dia" : (82, 10),
        "spo2"   : (97, 1.5),
        "calcium": (9.0, 0.6),
        "height_cm": (163, 9),     # slight height loss common in osteoporosis
        "weight_kg": (65, 12),
    },
    2: {  # Osteomyelitis — infection → elevated temp, lower O2, higher BP
        "age"    : (38, 18),
        "bp_sys" : (132, 20),
        "bp_dia" : (85, 12),
        "spo2"   : (94, 3),        # infection can dip SpO2
        "calcium": (9.3, 0.7),
        "height_cm": (172, 11),
        "weight_kg": (75, 14),
    },
    3: {  # Paget's Disease — older, elevated alkaline phosphatase (use calcium as proxy)
        "age"    : (65, 9),
        "bp_sys" : (138, 16),
        "bp_dia" : (84, 10),
        "spo2"   : (96, 1.5),
        "calcium": (9.6, 0.8),
        "height_cm": (167, 9),
        "weight_kg": (72, 13),
    },
    4: {  # Normal
        "age"    : (45, 15),
        "bp_sys" : (118, 12),
        "bp_dia" : (76, 8),
        "spo2"   : (98, 1),
        "calcium": (9.5, 0.5),
        "height_cm": (170, 10),
        "weight_kg": (72, 13),
    },
    5: {  # Sprain — younger, generally normal labs, mild pain/stress response
        "age"    : (29, 12),
        "bp_sys" : (124, 14),
        "bp_dia" : (79, 9),
        "spo2"   : (98, 1),
        "calcium": (9.4, 0.5),
        "height_cm": (171, 10),
        "weight_kg": (74, 14),
    },
    6: {  # Fracture — wider age spread, pain can elevate BP slightly
        "age"    : (41, 20),
        "bp_sys" : (130, 18),
        "bp_dia" : (83, 11),
        "spo2"   : (97, 1.5),
        "calcium": (9.4, 0.6),
        "height_cm": (170, 10),
        "weight_kg": (76, 16),
    },
}

# Physiologically realistic bounds for clamping
BOUNDS = {
    "age"      : (5,    95),
    "bp_sys"   : (80,   200),
    "bp_dia"   : (50,   120),
    "spo2"     : (85,   100),
    "calcium"  : (6.5,  14.0),
    "height_cm": (140,  210),
    "weight_kg": (35,   180),
}


def sample_vitals(label: int) -> dict:
    ranges = VITALS_BY_CLASS[label]
    result = {}
    for feature, (mean, std) in ranges.items():
        val = random.gauss(mean, std)
        lo, hi = BOUNDS[feature]
        result[feature] = round(max(lo, min(hi, val)), 2)
    return result


def collect_images(class_dir: Path) -> list[str]:
    """Recursively find all valid image files under class_dir."""
    seen  = set()
    paths = []
    for p in class_dir.rglob("*"):
        if p.suffix.lower() in EXTENSIONS and p.resolve() not in seen:
            seen.add(p.resolve())
            # Store as forward-slash relative path so it works on Linux / SageMaker
            paths.append(p.as_posix())
    return paths


# ── Build CSV ─────────────────────────────────────────────────────────────────
def main():
    rows = []
    total_by_class = {}

    for folder, label, display_name in CLASSES:
        class_dir = DATASETS_DIR / folder
        if not class_dir.exists():
            print(f"⚠️  Folder not found, skipping: {class_dir}")
            total_by_class[display_name] = 0
            continue

        image_paths = collect_images(class_dir)
        print(f"  {display_name}: {len(image_paths)} images found")
        total_by_class[display_name] = len(image_paths)

        for path in image_paths:
            name, gender = generate_patient(label)
            vitals = sample_vitals(label)
            rows.append({
                "image_path"   : path,
                "patient_name" : name,
                "gender"       : gender,   # 0 = Male, 1 = Female
                "age"          : vitals["age"],
                "bp_sys"       : vitals["bp_sys"],
                "bp_dia"       : vitals["bp_dia"],
                "spo2"         : vitals["spo2"],
                "calcium"      : vitals["calcium"],
                "height_cm"    : vitals["height_cm"],
                "weight_kg"    : vitals["weight_kg"],
                "label"        : label,
            })

    if not rows:
        print("\n❌ No images found. Make sure your datasets/ folder is set up correctly.")
        return

    df = pd.DataFrame(rows)
    df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)  # shuffle
    df.to_csv(OUTPUT_CSV, index=False)

    print(f"\n✅ CSV saved to: {OUTPUT_CSV}")
    print(f"   Total rows   : {len(df)}")
    print(f"\n   Per-class breakdown:")
    for name, count in total_by_class.items():
        label_count = df[df["label"] == next(l for _, l, d in CLASSES if d == name)].shape[0]
        print(f"     {name:<20} {label_count:>5} rows")

    # Warn about class imbalance
    counts = df["label"].value_counts()
    min_c  = counts.min()
    max_c  = counts.max()
    if max_c / max(min_c, 1) > 3:
        print(f"\n⚠️  Class imbalance detected (max/min ratio: {max_c/min_c:.1f}x)")
        print("   Consider using WeightedRandomSampler in your DataLoader or class_weight in loss.")


if __name__ == "__main__":
    main()
