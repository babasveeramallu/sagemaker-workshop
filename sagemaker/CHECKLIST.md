# SageMaker Preflight Checklist

## AWS and IAM

- [ ] You can open SageMaker Studio in the correct AWS region
- [ ] You have an execution role with permissions for:
  - [ ] S3 read/write on your project bucket/prefix
  - [ ] SageMaker training jobs
  - [ ] SageMaker endpoint create/update/delete
  - [ ] CloudWatch logs/metrics read

## Data and Code

- [ ] Code is available from GitHub: `https://github.com/babasveeramallu/sagemaker-workshop`
- [ ] `datasets/` is available in S3 (not only local)
- [ ] `bone_dataset.csv` is available in S3
- [ ] Folder labels match training assumptions:
  - [ ] `bone_cancer`
  - [ ] `osteoporosis`
  - [ ] `osteomyelitis`
  - [ ] `pagets_disease`
  - [ ] `normal`
  - [ ] `sprain`
  - [ ] `fracture`

## Python and Packages

- [ ] Kernel/environment has Python 3.10+ (or compatible with your selected PyTorch wheel)
- [ ] `pip install -r requirements.txt` succeeds in Studio

## Cost Safety

- [ ] You will run a smoke test first (small subset)
- [ ] You know the instance types and hourly costs you selected
- [ ] You will run cleanup cells after testing (delete endpoint)
