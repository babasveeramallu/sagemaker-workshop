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

SHARED_DATA_URI="s3://$BUCKET/$PREFIX/shared/data"

echo "[2/4] Uploading datasets/ -> $SHARED_DATA_URI/datasets/"
aws s3 sync datasets "$SHARED_DATA_URI/datasets/"

echo "[3/4] Uploading bone_dataset.csv -> $SHARED_DATA_URI/bone_dataset.csv"
aws s3 cp bone_dataset.csv "$SHARED_DATA_URI/bone_dataset.csv"

echo "[4/4] Verifying uploaded paths"
aws s3 ls "$SHARED_DATA_URI/"

echo "Done."
echo "Shared data URI for workshop lead: $SHARED_DATA_URI/"
echo "Per-student data URI pattern: s3://$BUCKET/$PREFIX/students/<student-id>/data/"
echo "Per-student output URI pattern: s3://$BUCKET/$PREFIX/students/<student-id>/output/"
