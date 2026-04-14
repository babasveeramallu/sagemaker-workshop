# SageMaker Deployment Pack

This folder contains the minimum information needed to run this project fully in AWS SageMaker.

## Files in this folder

- `RUNBOOK.md`: end-to-end steps (setup, upload, train, deploy, cleanup)
- `CHECKLIST.md`: preflight checklist before launching expensive jobs
- `upload_data_to_s3.sh`: helper script to create/use a bucket and sync `datasets/` + `bone_dataset.csv`

## Recommended workflow

1. Read `CHECKLIST.md`
2. Follow `RUNBOOK.md` top-to-bottom
3. Delete endpoint immediately after demo/testing to avoid extra cost

## Quick upload helper

From repo root in SageMaker Studio terminal:

```bash
bash sagemaker/upload_data_to_s3.sh <bucket> [prefix] [region]
```

Example:

```bash
bash sagemaker/upload_data_to_s3.sh my-bucket sagemaker-workshop us-east-1
```
