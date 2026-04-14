#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash sagemaker/upload_data_to_s3.sh <bucket> [prefix] [region]
# Example:
#   bash sagemaker/upload_data_to_s3.sh my-bucket sagemaker-workshop us-east-1

if [[ $# -lt 1 ]]; then
  echo "Usage: bash sagemaker/upload_data_to_s3.sh <bucket> [prefix] [region]"
  exit 1
fi

BUCKET="$1"
PREFIX="${2:-sagemaker-workshop}"
REGION="${3:-${AWS_REGION:-us-east-1}}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "[1/4] Ensuring bucket exists: s3://$BUCKET (region=$REGION)"
if ! aws s3api head-bucket --bucket "$BUCKET" 2>/dev/null; then
  if [[ "$REGION" == "us-east-1" ]]; then
    aws s3api create-bucket --bucket "$BUCKET"
  else
    aws s3api create-bucket --bucket "$BUCKET" \
      --create-bucket-configuration LocationConstraint="$REGION"
  fi
fi

echo "[2/4] Uploading datasets/"
aws s3 sync datasets "s3://$BUCKET/$PREFIX/data/datasets/"

echo "[3/4] Uploading bone_dataset.csv"
aws s3 cp bone_dataset.csv "s3://$BUCKET/$PREFIX/data/bone_dataset.csv"

echo "[4/4] Verifying uploaded paths"
aws s3 ls "s3://$BUCKET/$PREFIX/data/"

echo "Done."
echo "DATA_S3_URI=s3://$BUCKET/$PREFIX/data/"
echo "OUTPUT_S3_URI=s3://$BUCKET/$PREFIX/output/"
