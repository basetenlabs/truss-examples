#!/usr/bin/env bash
set -euo pipefail

# ──────────────────────────────────────────────
# FILL ME: replace these with your values
# ──────────────────────────────────────────────
AWS_ACCOUNT_ID=""  # Existing AWS account ID
AWS_REGION=""      # AWS region for S3 and KMS (e.g. us-west-2)
S3_BUCKET=""       # Globally unique S3 bucket name (created or reused)
S3_PREFIX=""       # S3 key prefix for the encrypted dataset (e.g. datasets/linear)
CHECKPOINT_PREFIX="" # S3 key prefix for encrypted checkpoints (e.g. checkpoints/linear)
KMS_ALIAS=""       # KMS alias to create or reuse (must start with alias/)
ROLE_NAME=""       # New IAM role name (a rerun reuses the role this script created)
BASETEN_ORG_ID=""  # From `truss whoami --show-oidc`
BASETEN_TEAM_ID="" # From `truss whoami --show-oidc`
TRAINING_PROJECT_ID="*" # Optional: a training project ID to trust only that project's jobs

# ──────────────────────────────────────────────
# Helpers and configuration validation
# ──────────────────────────────────────────────
require_command() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "error: required command '$1' was not found" >&2
    exit 1
  fi
}

require_value() {
  if [[ -z "$2" ]]; then
    echo "error: $1 must be set" >&2
    exit 1
  fi
}

file_hex() {
  od -An -tx1 "$1" | tr -d ' \n'
}

for command in aws awk jq od openssl tr; do
  require_command "${command}"
done

require_value AWS_ACCOUNT_ID "${AWS_ACCOUNT_ID}"
require_value AWS_REGION "${AWS_REGION}"
require_value S3_BUCKET "${S3_BUCKET}"
require_value S3_PREFIX "${S3_PREFIX}"
require_value CHECKPOINT_PREFIX "${CHECKPOINT_PREFIX}"
require_value KMS_ALIAS "${KMS_ALIAS}"
require_value ROLE_NAME "${ROLE_NAME}"
require_value BASETEN_ORG_ID "${BASETEN_ORG_ID}"
require_value BASETEN_TEAM_ID "${BASETEN_TEAM_ID}"
require_value TRAINING_PROJECT_ID "${TRAINING_PROJECT_ID}"

if [[ "${KMS_ALIAS}" != alias/* ]]; then
  echo "error: KMS_ALIAS must start with alias/" >&2
  exit 1
fi

# ──────────────────────────────────────────────
# 1. Authenticate the AWS CLI and verify the account
# ──────────────────────────────────────────────
if ! aws sts get-caller-identity --region "${AWS_REGION}" >/dev/null 2>&1; then
  echo "No valid AWS CLI credentials were found."
  echo "  1) Log in with AWS Console credentials (recommended)"
  echo "  2) Configure an access key"
  read -r -p "Choose an authentication method [1]: " auth_method

  case "${auth_method:-1}" in
    1) aws login --region "${AWS_REGION}" ;;
    2) aws configure ;;
    *)
      echo "error: invalid authentication method: ${auth_method}" >&2
      exit 1
      ;;
  esac
fi

caller_account=$(aws sts get-caller-identity \
  --region "${AWS_REGION}" \
  --query Account \
  --output text)
if [[ "${caller_account}" != "${AWS_ACCOUNT_ID}" ]]; then
  echo "error: authenticated to AWS account ${caller_account}, expected ${AWS_ACCOUNT_ID}" >&2
  exit 1
fi

# Reuse only a role this script created: every training job the trust policy
# matches can use all of the role's permissions.
ROLE_TAG_KEY="baseten-oidc-recipe"
ROLE_TAG_VALUE="oidc-training-envelope-encryption"
role_exists=false
if aws iam get-role --role-name "${ROLE_NAME}" >/dev/null 2>&1; then
  role_tag=$(aws iam list-role-tags \
    --role-name "${ROLE_NAME}" \
    --query "Tags[?Key=='${ROLE_TAG_KEY}'].Value" \
    --output text)
  if [[ "${role_tag}" != "${ROLE_TAG_VALUE}" ]]; then
    echo "error: IAM role ${ROLE_NAME} already exists and was not created by this script." >&2
    echo "Set ROLE_NAME to a new role name. Baseten training jobs will be able to use every permission on this role." >&2
    exit 1
  fi
  role_exists=true
fi

# ──────────────────────────────────────────────
# 2. Create the bucket that will hold the encrypted dataset and checkpoints
# ──────────────────────────────────────────────
echo "Creating S3 bucket ${S3_BUCKET} in ${AWS_REGION}..."
create_bucket_args=(--bucket "${S3_BUCKET}" --region "${AWS_REGION}")
if [[ "${AWS_REGION}" != "us-east-1" ]]; then
  create_bucket_args+=(
    --create-bucket-configuration "LocationConstraint=${AWS_REGION}"
  )
fi

if ! output=$(aws s3api create-bucket "${create_bucket_args[@]}" 2>&1); then
  if [[ "${output}" == *"BucketAlreadyOwnedByYou"* ]]; then
    echo "S3 bucket already exists and is owned by you, continuing..."
  else
    echo "${output}" >&2
    exit 1
  fi
fi

# ──────────────────────────────────────────────
# 3. Create or reuse the KMS key-encryption key
#
# KMS protects the generated data keys. It does not encrypt the training data
# or checkpoints directly, which avoids KMS payload-size limits.
# ──────────────────────────────────────────────
if KMS_KEY_ARN=$(aws kms describe-key \
  --key-id "${KMS_ALIAS}" \
  --region "${AWS_REGION}" \
  --query KeyMetadata.Arn \
  --output text 2>/dev/null); then
  echo "Using existing KMS key ${KMS_KEY_ARN}."
else
  echo "Creating KMS key ${KMS_ALIAS}..."
  KMS_KEY_ARN=$(aws kms create-key \
    --region "${AWS_REGION}" \
    --description "Envelope encryption key for Baseten training jobs" \
    --query KeyMetadata.Arn \
    --output text)
  aws kms create-alias \
    --region "${AWS_REGION}" \
    --alias-name "${KMS_ALIAS}" \
    --target-key-id "${KMS_KEY_ARN}"
fi

# ──────────────────────────────────────────────
# 4. Create a small fictional dataset
#
# 100 points on y = 3x + 2. All plaintext keys and data remain in a temporary
# directory that is deleted when this script exits.
# ──────────────────────────────────────────────
work_dir=$(mktemp -d)
trap 'rm -rf "${work_dir}"' EXIT

awk 'BEGIN { print "x,y"; for (i = 0; i < 100; i++) printf "%.1f,%.1f\n", i / 10, 3 * i / 10 + 2 }' \
  >"${work_dir}/data.csv"

# ──────────────────────────────────────────────
# 5. Ask KMS for an envelope data key
#
# KMS returns the same 64-byte key in two forms: plaintext for this one-time
# encryption operation and encrypted for storage alongside the ciphertext.
# The encryption context must match when the training job later calls KMS
# Decrypt.
# ──────────────────────────────────────────────
encryption_context="purpose=baseten-training-data,bucket=${S3_BUCKET}"
data_key_response=$(aws kms generate-data-key \
  --key-id "${KMS_KEY_ARN}" \
  --number-of-bytes 64 \
  --encryption-context "${encryption_context}" \
  --region "${AWS_REGION}" \
  --output json)

jq -r '.Plaintext' <<<"${data_key_response}" \
  | tr -d '\n' \
  | openssl base64 -d -A >"${work_dir}/data-key"
jq -r '.CiphertextBlob' <<<"${data_key_response}" \
  | tr -d '\n' \
  | openssl base64 -d -A >"${work_dir}/encrypted-data-key"

# ──────────────────────────────────────────────
# 6. Encrypt and authenticate the dataset
#
# Split the data key into independent encryption and MAC keys. The HMAC covers
# IV || ciphertext, so the training job verifies integrity before decrypting.
# ──────────────────────────────────────────────
dd if="${work_dir}/data-key" of="${work_dir}/encryption-key" bs=1 count=32 2>/dev/null
dd if="${work_dir}/data-key" of="${work_dir}/mac-key" bs=1 skip=32 count=32 2>/dev/null
openssl rand 16 >"${work_dir}/iv"

openssl enc -aes-256-cbc \
  -K "$(file_hex "${work_dir}/encryption-key")" \
  -iv "$(file_hex "${work_dir}/iv")" \
  -in "${work_dir}/data.csv" \
  -out "${work_dir}/data.enc"

cat "${work_dir}/iv" "${work_dir}/data.enc" >"${work_dir}/authenticated-data"
openssl dgst -sha256 \
  -mac HMAC \
  -macopt "hexkey:$(file_hex "${work_dir}/mac-key")" \
  -binary "${work_dir}/authenticated-data" >"${work_dir}/data.hmac"

# ──────────────────────────────────────────────
# 7. Build the envelope manifest
#
# The training job writes checkpoints in the same format, so one decrypt
# function reads both.
# ──────────────────────────────────────────────
jq --null-input \
  --arg iv "$(openssl base64 -A -in "${work_dir}/iv")" \
  --arg hmac "$(openssl base64 -A -in "${work_dir}/data.hmac")" \
  --arg bucket "${S3_BUCKET}" \
  '{
    version: 1,
    algorithm: "AES-256-CBC-HMAC-SHA256",
    iv: $iv,
    hmac: $hmac,
    encryption_context: {
      purpose: "baseten-training-data",
      bucket: $bucket
    }
  }' >"${work_dir}/envelope.json"

# ──────────────────────────────────────────────
# 8. Upload the encrypted dataset and its companion files
#
# No plaintext data or data keys are uploaded.
# ──────────────────────────────────────────────
echo "Uploading the encrypted dataset to s3://${S3_BUCKET}/${S3_PREFIX}/..."
for artifact in data.enc encrypted-data-key envelope.json; do
  aws s3 cp "${work_dir}/${artifact}" \
    "s3://${S3_BUCKET}/${S3_PREFIX}/${artifact}" \
    --region "${AWS_REGION}" \
    --only-show-errors
done

# ──────────────────────────────────────────────
# 9. Register the Baseten OIDC identity provider
# ──────────────────────────────────────────────
OIDC_ISSUER="oidc.baseten.co"
if ! output=$(aws iam create-open-id-connect-provider \
  --url "https://${OIDC_ISSUER}" 2>&1); then
  if [[ "${output}" != *"EntityAlreadyExists"* ]]; then
    echo "${output}" >&2
    exit 1
  fi
fi

# ──────────────────────────────────────────────
# 10. Create the OIDC role and restrict who may assume it
#
# Only training runtime tokens may assume the role. Every run has a new job ID,
# so the subject matches any job.
# ──────────────────────────────────────────────
trust_policy=$(jq --null-input \
  --arg provider "arn:aws:iam::${AWS_ACCOUNT_ID}:oidc-provider/${OIDC_ISSUER}" \
  --arg audience "${OIDC_ISSUER}" \
  --arg subject "v=1:org=${BASETEN_ORG_ID}:team=${BASETEN_TEAM_ID}:project=${TRAINING_PROJECT_ID}:job=*:type=training_container" \
  --arg audience_key "${OIDC_ISSUER}:aud" \
  --arg subject_key "${OIDC_ISSUER}:sub" \
  '{
    Version: "2012-10-17",
    Statement: [{
      Effect: "Allow",
      Principal: {Federated: $provider},
      Action: "sts:AssumeRoleWithWebIdentity",
      Condition: {
        StringEquals: {($audience_key): $audience},
        StringLike: {($subject_key): $subject}
      }
    }]
  }')

if [[ "${role_exists}" == true ]]; then
  aws iam update-assume-role-policy \
    --role-name "${ROLE_NAME}" \
    --policy-document "${trust_policy}"
else
  aws iam create-role \
    --role-name "${ROLE_NAME}" \
    --assume-role-policy-document "${trust_policy}" \
    --description "Baseten OIDC role for envelope encryption in training jobs" \
    --tags "Key=${ROLE_TAG_KEY},Value=${ROLE_TAG_VALUE}" \
    >/dev/null
fi

# ──────────────────────────────────────────────
# 11. Grant S3 and KMS permissions
#
# The role may read the encrypted dataset, and read and write encrypted
# checkpoints. It may only unwrap data keys for the dataset and checkpoints,
# and only generate data keys for checkpoints.
# ──────────────────────────────────────────────
training_policy=$(jq --null-input \
  --arg bucket_arn "arn:aws:s3:::${S3_BUCKET}" \
  --arg dataset_arn "arn:aws:s3:::${S3_BUCKET}/${S3_PREFIX}/*" \
  --arg checkpoint_arn "arn:aws:s3:::${S3_BUCKET}/${CHECKPOINT_PREFIX}/*" \
  --arg dataset_prefix "${S3_PREFIX}" \
  --arg checkpoint_prefix "${CHECKPOINT_PREFIX}" \
  --arg key_arn "${KMS_KEY_ARN}" \
  '{
    Version: "2012-10-17",
    Statement: [
      {
        Effect: "Allow",
        Action: "s3:ListBucket",
        Resource: $bucket_arn,
        Condition: {
          StringLike: {
            "s3:prefix": [
              $dataset_prefix,
              ($dataset_prefix + "/*"),
              $checkpoint_prefix,
              ($checkpoint_prefix + "/*")
            ]
          }
        }
      },
      {
        Effect: "Allow",
        Action: "s3:GetObject",
        Resource: [$dataset_arn, $checkpoint_arn]
      },
      {
        Effect: "Allow",
        Action: "s3:PutObject",
        Resource: $checkpoint_arn
      },
      {
        Effect: "Allow",
        Action: "kms:Decrypt",
        Resource: $key_arn,
        Condition: {
          StringEquals: {
            "kms:EncryptionContext:purpose": [
              "baseten-training-data",
              "baseten-training-checkpoint"
            ]
          }
        }
      },
      {
        Effect: "Allow",
        Action: "kms:GenerateDataKey",
        Resource: $key_arn,
        Condition: {
          StringEquals: {
            "kms:EncryptionContext:purpose": "baseten-training-checkpoint"
          }
        }
      }
    ]
  }')
aws iam put-role-policy \
  --role-name "${ROLE_NAME}" \
  --policy-name "BasetenTrainingEnvelopeAccess" \
  --policy-document "${training_policy}"

# ──────────────────────────────────────────────
# Done
# ──────────────────────────────────────────────
role_arn="arn:aws:iam::${AWS_ACCOUNT_ID}:role/${ROLE_NAME}"
echo
echo "Setup complete. Set these values in config.py:"
echo "  AWS_ROLE_ARN = \"${role_arn}\""
echo "  AWS_REGION = \"${AWS_REGION}\""
echo "  S3_BUCKET = \"${S3_BUCKET}\""
echo "  S3_PREFIX = \"${S3_PREFIX}\""
echo "  CHECKPOINT_PREFIX = \"${CHECKPOINT_PREFIX}\""
echo "  KMS_KEY_ARN = \"${KMS_KEY_ARN}\""
