# AIMD X UTD Cloud Computing Club Workshop — Bone Disease Multimodal Classifier

A multimodal deep learning model that classifies bone diseases from X-ray images combined with patient vitals (age, blood pressure, O2 saturation, calcium, height, weight, gender). Built with PyTorch and deployable on AWS SageMaker.

---

## What the model does

The model takes two inputs simultaneously:

1. **A bone X-ray image** — processed by a fine-tuned EfficientNetV2-S CNN
2. **Patient vitals** — processed by a small MLP (multi-layer perceptron)

Both outputs are fused together and passed through a classification head to predict one of **7 classes**:

| Label | Class |
|---|---|
| 0 | Bone Cancer |
| 1 | Osteoporosis |
| 2 | Osteomyelitis |
| 3 | Paget's Disease |
| 4 | Normal |
| 5 | Sprain |
| 6 | Fracture |

---

## Architecture overview

```
X-ray image (384x384)
       │
  EfficientNetV2-S          ← pre-trained on ImageNet, fine-tuned on MURA bone X-rays
  (frozen backbone)
       │
  1280-d feature vector
               \
               ──── Concat ──── Dense(256) ──── Dropout ──── Dense(7) ──→ Prediction
               /
  128-d feature vector
       │
  MLP: Dense(64) → Dense(128) → BatchNorm
       │
Patient vitals [age, bp_sys, bp_dia, spo2, calcium, height_cm, weight_kg, gender]
```

Training is two-stage:
1. **EfficientNetFineTune.py** — fine-tunes EfficientNetV2-S on the MURA dataset (normal vs. abnormal bone X-rays)
2. **trainMultiModal.py** — trains the full multimodal model on the bone disease dataset

---

## File structure

```
├── EfficientNetFineTune.py     Fine-tunes EfficientNetV2-S on MURA (Stage 1)
├── trainMultiModal.py          Trains the full multimodal classifier (Stage 2)
├── predict.py                  Run inference on any X-ray from the command line
├── evaluate.py                 Evaluate the trained model on the validation split
├── collect_rare_diseases.py    Downloads osteomyelitis + Paget's X-rays from NIH Open-i
├── build_csv.py                Builds bone_dataset.csv with images + synthetic patient vitals
├── sagemaker_workshop.ipynb    End-to-end SageMaker training + deployment notebook
├── requirements.txt            Python dependencies
├── bone_dataset.csv            Generated dataset CSV (image path + vitals + label per row)
├── Models/                     Saved weights + fitted tabular scaler
└── datasets/
     ├── osteoporosis/           3,746 X-ray images (from Kaggle)
     ├── bone_cancer/            scraped from Open-i and/or add manually (see Step 3 below)
     ├── osteomyelitis/          scraped from Open-i and augmented
     ├── pagets_disease/         scraped from Open-i and augmented
     ├── normal/                 scraped from Open-i and/or add manually (see Step 3 below)
     ├── sprain/                 scraped from Open-i (see Step 3 below)
     └── fracture/               scraped from Open-i (see Step 3 below)
```

---

## Setup

### Prerequisites

- Python 3.10+
- pip
- (Optional) NVIDIA GPU with CUDA for faster training

### 1 — Create a virtual environment (recommended, especially on Ubuntu/Debian)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
```

### 2 — Install dependencies

```bash
pip install -r requirements.txt
```

If your system blocks global pip installs with an `externally-managed-environment` error (PEP 668), make sure you are inside `.venv` before running `pip install`.

---

## Building the dataset

### 3 — Collect public X-ray images from NIH Open-i

This downloads public X-rays from the NIH Open-i API and augments them to a target count.

```bash
python collect_rare_diseases.py
```

To focus only on the added classes:

```bash
python collect_rare_diseases.py --classes bone_cancer normal sprain fracture
```

`osteomyelitis` and `pagets_disease` are auto-included when `--classes` is provided.

Output goes to class folders under `datasets/`.

If the NIH API returns no images (URLs occasionally move), run in augment-only mode after manually placing images in the folders:

```bash
python collect_rare_diseases.py --augment-only
```

### 4 — Add remaining datasets manually

These classes can be supplemented manually when Open-i is sparse:

| Class | Source | Folder |
|---|---|---|
| Bone Cancer | [kaggle.com/datasets/ziya07/bone-cancer-detection-dataset](https://www.kaggle.com/datasets/ziya07/bone-cancer-detection-dataset) | `datasets/bone_cancer/` |
| Normal | Negative cases from [MURA (Stanford AIMI)](https://stanfordaimi.azurewebsites.net/datasets/3e00d22d-9d45-4378-b1a1-37cef5c3e290) or BTXRD normal class | `datasets/normal/` |
| Sprain | Extra trauma cases from public radiology case repositories if Open-i results are weak | `datasets/sprain/` |
| Fracture | Additional fracture X-rays from public case repositories if needed | `datasets/fracture/` |

Just unzip the downloads directly into the respective folders — the script finds all `.jpg`, `.jpeg`, and `.png` files recursively.

### 5 — Generate the CSV

This scans all dataset folders and creates `bone_dataset.csv` with one row per image, paired with synthetically generated patient vitals.

```bash
python build_csv.py
```

The CSV will have these columns:

```
image_path | patient_name | gender | age | bp_sys | bp_dia | spo2 | calcium | height_cm | weight_kg | label
```

> **Note:** Patient vitals are synthetically generated from clinically plausible ranges per disease class. They are for demo purposes only. Replace with real MIMIC-III data for production use.

---

## Training

### 6 — Fine-tune EfficientNetV2-S on MURA (Stage 1)

If the Stanford AIMI MURA page is unavailable, use a Kaggle MURA mirror (for example: `cjinny/mura-v11`) and place equivalent train/valid image-path CSVs in the project root:

```
train_image_paths.csv
valid_image_paths.csv
```

Optional Kaggle CLI setup:

```bash
python -m pip install kaggle
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
python -m kaggle datasets download -d cjinny/mura-v11 -p ./datasets/mura --unzip
```

Then run:

```bash
python EfficientNetFineTune.py
```

This trains for 5 epochs and saves the backbone weights to:

```
Models/mura_efficientnet.pth
```

### 7 — Train the multimodal classifier (Stage 2)

```bash
python trainMultiModal.py
```

This loads the MURA backbone, fuses it with the tabular MLP, and trains the full model across the current 7-class label set. Best weights are saved to:

```
Models/best_multimodal_model.pth
```

The fitted tabular normalizer is also saved to:

```
Models/tabular_scaler.pkl
```

Training includes:

- early stopping (`patience=3`)
- `WeightedRandomSampler` to reduce the effect of class imbalance
- `StandardScaler` fit on the training split only, then reused for validation and inference
- `num_workers=0` on Windows to avoid DataLoader multiprocessing issues

On a GPU this takes ~20–40 minutes for the current dataset size.

---

## Running inference

### 8 — Predict on a single X-ray

**Minimal — just the image (vitals default to healthy adult averages):**

```bash
python predict.py --image datasets/osteoporosis/IMG000001.jpeg
```

**With full patient vitals:**

```bash
python predict.py \
  --image datasets/osteoporosis/IMG000001.jpeg \
  --age 68 \
  --bp_sys 135 \
  --bp_dia 82 \
  --spo2 97 \
  --calcium 9.0 \
  --height_cm 163 \
  --weight_kg 65 \
  --gender 1
```

**All arguments:**

| Argument | Default | Description |
|---|---|---|
| `--image` | *(required)* | Path to X-ray image (.jpg or .png) |
| `--backbone` | `Models/mura_efficientnet.pth` | Path to Stage 1 weights |
| `--model` | `Models/best_multimodal_model.pth` | Path to Stage 2 weights |
| `--scaler` | `Models/tabular_scaler.pkl` | Path to the fitted tabular `StandardScaler` |
| `--age` | 50 | Patient age (years) |
| `--bp_sys` | 120 | Systolic blood pressure (mmHg) |
| `--bp_dia` | 80 | Diastolic blood pressure (mmHg) |
| `--spo2` | 97 | O2 saturation (%) |
| `--calcium` | 9.5 | Serum calcium (mg/dL) |
| `--height_cm` | 170 | Height (cm) |
| `--weight_kg` | 72 | Weight (kg) |
| `--gender` | 0 | 0 = Male, 1 = Female |

**Example output:**

```
── Prediction ──────────────────────────────────────
  Bone Cancer           3.1%  █
  Osteoporosis         81.4%  █████████████████████████████████  ◄
  Osteomyelitis         8.2%  ███
  Paget's Disease       5.5%  ██
  Normal                1.8%  

  → Predicted: Osteoporosis  (81.4% confidence)
────────────────────────────────────────────────────
```

If the scaler file is missing, `predict.py` will still run, but it prints a warning and uses unnormalized tabular features, which can reduce accuracy.

---

## Evaluation

### 9 — Evaluate the trained model

Run validation-set evaluation with the same split used in training:

```bash
python evaluate.py
```

Custom paths are also supported:

```bash
python evaluate.py --csv bone_dataset.csv --model Models/best_multimodal_model.pth --backbone Models/mura_efficientnet.pth --scaler Models/tabular_scaler.pkl
```

The script prints:

- overall accuracy
- per-class accuracy
- a confusion matrix

This script requires the following files to exist first:

```
Models/mura_efficientnet.pth
Models/best_multimodal_model.pth
Models/tabular_scaler.pkl
```

---

## AWS SageMaker deployment

Open `sagemaker_workshop.ipynb` inside SageMaker Studio (JupyterLab). The notebook walks through:

| Step | What it does |
|---|---|
| 1 | Set up SageMaker session and get IAM execution role |
| 2 | Upload dataset (images + CSV) to S3 |
| 3 | Smoke test on 5% of data to verify the pipeline works |
| 4 | Configure and launch a `ml.c5.4xlarge` training job ($0.816/hr) |
| 5 | Deploy a live REST inference endpoint on `ml.m5.large` |
| 6 | **Demo cell** — feed any X-ray + vitals, see predictions live |
| 7 | CloudWatch monitoring (invocation count, latency) |
| 8 | Cleanup — delete endpoint to stop charges |

### SageMaker quick-start commands (run inside Studio terminal)

```bash
# Clone/upload the project files into your JupyterLab EFS space, then:
pip install -r requirements.txt

# Rebuild the CSV pointing to your S3-mounted paths if needed
python build_csv.py

# Then open sagemaker_workshop.ipynb and run cells top to bottom
```

---

## Validation checks

These smoke tests are safe to run even before model weights exist:

```bash
python -m compileall build_csv.py collect_rare_diseases.py EfficientNetFineTune.py evaluate.py predict.py trainMultiModal.py
python predict.py --help
python evaluate.py --help
```

Full inference and evaluation require trained files in `Models/`.

---

## Security notes (HIPAA)

| Control | Status |
|---|---|
| All patient data in `bone_dataset.csv` is **synthetic** | ✅ Safe for demo |
| Enable S3 default encryption (SSE-S3 or SSE-KMS) | Required for real PHI |
| SageMaker endpoints use TLS 1.2 in transit | ✅ Automatic |
| IAM execution role should have least-privilege (no `AdministratorAccess`) | Configure before production |
| Enable AWS CloudTrail for audit logging | Required for real PHI |
| Deploy inside a VPC with no public internet access for PHI workloads | Required for real PHI |

---

## Common errors

| Error | Fix |
|---|---|
| `ResourceLimitExceeded` in SageMaker | You're using a restricted instance type — request a quota increase in Service Quotas > SageMaker |
| S3 CSV load hangs in SageMaker | IAM issue — rename your bucket to include `sagemaker` (e.g. `yourname-sagemaker-bucket`) or add explicit S3 permissions to the execution role |
| `FileNotFoundError: mura_efficientnet.pth` | Run `EfficientNetFineTune.py` first (Stage 1) before `trainMultiModal.py` |
| `FileNotFoundError: best_multimodal_model.pth` or `tabular_scaler.pkl` | Run `trainMultiModal.py` after Stage 1 finishes |
| `externally-managed-environment` on Ubuntu/Debian | Create and activate `.venv`, then install dependencies inside it |
| `kaggle: command not found` | Install via `python -m pip install kaggle` and use `python -m kaggle ...` |
| NIH Open-i returns 0 images | MedPix migrated servers in 2024 — manually place images in `datasets/osteomyelitis/` or `datasets/pagets_disease/` and re-run with `--augment-only` |
| Class imbalance warning from `build_csv.py` | Add `bone_cancer/` and `normal/` datasets — the current imbalance (31x) will cause the model to over-predict osteoporosis |
