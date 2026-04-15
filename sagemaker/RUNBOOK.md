# SageMaker Runbook (End-to-End)

Use this runbook when you want to run the full project in SageMaker with code from GitHub and data from S3.

## 1) Define required values

Set these in the first notebook/config cell:

- `AWS_REGION`: your region (example: `us-east-1`)
- `BUCKET`: your S3 bucket
- `PREFIX`: `sagemaker-workshop`
- `DATA_S3_URI` (lead/shared): `s3://<BUCKET>/<PREFIX>/shared/data/`
- `OUTPUT_S3_URI` (student): `s3://<BUCKET>/<PREFIX>/students/<student-id>/output/`
- `CODE_REPO`: `https://github.com/babasveeramallu/sagemaker-workshop`

Suggested S3 layout:

- `s3://<BUCKET>/<PREFIX>/shared/data/datasets/...`
- `s3://<BUCKET>/<PREFIX>/shared/data/bone_dataset.csv`
- `s3://<BUCKET>/<PREFIX>/students/<student-id>/output/...`

Workshop-friendly layout (recommended):

- Shared source data (read-only for students):
  - `s3://<BUCKET>/<PREFIX>/shared/data/datasets/...`
  - `s3://<BUCKET>/<PREFIX>/shared/data/bone_dataset.csv`
- Per-student data + outputs:
  - `s3://<BUCKET>/<PREFIX>/students/<student-id>/data/...`
  - `s3://<BUCKET>/<PREFIX>/students/<student-id>/output/...`

## 2) Start SageMaker Studio and get code

In Studio terminal:

```bash
git clone https://github.com/babasveeramallu/sagemaker-workshop.git
cd sagemaker-workshop
pip install -r requirements.txt
```

## 3) Upload data to S3 (if not already uploaded)

From Studio terminal in repo root:

```bash
aws s3 sync datasets s3://<BUCKET>/<PREFIX>/shared/data/datasets/
aws s3 cp bone_dataset.csv s3://<BUCKET>/<PREFIX>/shared/data/bone_dataset.csv
```

Or use the helper script (recommended):

```bash
bash sagemaker/upload_data_to_s3.sh <BUCKET> <PREFIX> <AWS_REGION>
```

Example:

```bash
bash sagemaker/upload_data_to_s3.sh my-bucket sagemaker-workshop us-east-1
```

## 4) Run notebook in order

Open and run:

- `sagemaker_workshop.ipynb`

Run cells in this order:

1. Setup session, role, bucket/prefix variables
2. Upload/point to S3 data paths
3. Smoke test training on reduced subset
4. Full training job
5. Deploy endpoint
6. Run demo inference
7. Check CloudWatch metrics
8. Cleanup (delete endpoint)

## Optional: create per-student S3 copies

If students should each have their own data prefix, do this once after shared upload:

```bash
bash sagemaker/create_student_s3_copies.sh <BUCKET> <PREFIX> sagemaker/students.example.txt
```

Then each student can set:

- `DATA_S3_URI=s3://<BUCKET>/<PREFIX>/students/<student-id>/data/`
- `OUTPUT_S3_URI=s3://<BUCKET>/<PREFIX>/students/<student-id>/output/`

## 5) Stage dependencies

This project assumes:

- Stage 1 backbone training produces `Models/mura_efficientnet.pth`
- Stage 2 multimodal training uses Stage 1 output and produces:
  - `Models/best_multimodal_model.pth`
  - `Models/tabular_scaler.pkl`

If Stage 1 source (MURA) is unavailable, use a mirror dataset and equivalent train/valid path CSV files.

## 6) Quick smoke-test command references

```bash
python -m compileall build_csv.py collect_rare_diseases.py EfficientNetFineTune.py trainMultiModal.py predict.py evaluate.py
python predict.py --help
python evaluate.py --help
```

## 7) Cleanup (mandatory)

After demo/testing:

- Delete SageMaker endpoint
- Delete endpoint config if created
- Stop idle Studio kernels
- Remove temporary test jobs/artifacts if needed

This is the main cost-control step.
