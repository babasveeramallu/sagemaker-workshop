#!/usr/bin/env bash
set -euo pipefail

# Create per-student S3 copies from a shared dataset prefix.
#
# Usage:
#   bash sagemaker/create_student_s3_copies.sh <bucket> <prefix> <students_file>
#
# Example:
#   bash sagemaker/create_student_s3_copies.sh my-bucket sagemaker-workshop sagemaker/students.example.txt
#
# Expected student file format (one student id per line):
#   alice
#   bob
#   charlie

if [[ $# -lt 3 ]]; then
  echo "Usage: bash sagemaker/create_student_s3_copies.sh <bucket> <prefix> <students_file>"
  exit 1
fi

BUCKET="$1"
PREFIX="$2"
STUDENTS_FILE="$3"

if [[ ! -f "$STUDENTS_FILE" ]]; then
  echo "Students file not found: $STUDENTS_FILE"
  exit 1
fi

SHARED_DATA_URI="s3://$BUCKET/$PREFIX/shared/data"
SHARED_DATASETS_URI="$SHARED_DATA_URI/datasets"
SHARED_CSV_URI="$SHARED_DATA_URI/bone_dataset.csv"

echo "Checking shared source paths..."
aws s3 ls "$SHARED_DATASETS_URI/" >/dev/null
aws s3 ls "$SHARED_CSV_URI" >/dev/null

echo "Creating per-student copies from: $SHARED_DATA_URI"

while IFS= read -r student || [[ -n "$student" ]]; do
  # Trim spaces and skip blanks/comments
  student="${student%%#*}"
  student="${student//[$'\t\r\n ']/}"
  if [[ -z "$student" ]]; then
    continue
  fi

  STUDENT_DATA_URI="s3://$BUCKET/$PREFIX/students/$student/data"
  STUDENT_OUTPUT_URI="s3://$BUCKET/$PREFIX/students/$student/output/"

  echo "---"
  echo "Student: $student"
  echo "Copy datasets -> $STUDENT_DATA_URI/datasets/"
  aws s3 sync "$SHARED_DATASETS_URI/" "$STUDENT_DATA_URI/datasets/"

  echo "Copy bone_dataset.csv -> $STUDENT_DATA_URI/bone_dataset.csv"
  aws s3 cp "$SHARED_CSV_URI" "$STUDENT_DATA_URI/bone_dataset.csv"

  # Pre-create output prefix
  aws s3api put-object --bucket "$BUCKET" --key "$PREFIX/students/$student/output/" >/dev/null

  echo "DATA_S3_URI=s3://$BUCKET/$PREFIX/students/$student/data/"
  echo "OUTPUT_S3_URI=$STUDENT_OUTPUT_URI"
done < "$STUDENTS_FILE"

echo "Done. All student copies created."
