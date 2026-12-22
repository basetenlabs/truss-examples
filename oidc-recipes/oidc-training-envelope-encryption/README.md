# OIDC: Envelope Encryption for Training Jobs
_Use a customer-owned AWS KMS key to protect training data and checkpoints._

This recipe is the training-job version of [`oidc-envelope-encryption`](../oidc-envelope-encryption); read that recipe's [terminology](../oidc-envelope-encryption#terminology) and [how envelope encryption works](../oidc-envelope-encryption#how-envelope-encryption-works) first. A training job uses its Baseten OIDC token to obtain short-lived AWS credentials, so it can ask AWS KMS for data keys without storing a long-lived AWS access key.

The job:

- downloads an encrypted dataset from a customer-owned S3 bucket and decrypts it in memory
- trains a small linear model
- encrypts every checkpoint with a new data key and uploads it to the same bucket
- resumes from the latest encrypted checkpoint in the bucket on a later run

Checkpoints are stored only in your bucket, not in Baseten checkpoint storage. Revoking or deleting the KMS key makes the dataset and every checkpoint unreadable, wherever copies of them live.

## Flow

```text
Setup:
  KMS GenerateDataKey
    -> plaintext DEK encrypts data.csv
    -> s3://<bucket>/<dataset prefix>/{data.enc, encrypted-data-key, envelope.json}

Training job:
  Baseten OIDC token is exchanged with AWS STS
    -> short-lived credentials download the encrypted dataset
    -> KMS Decrypt unwraps the dataset DEK
    -> the job verifies and decrypts the dataset in memory

  On start:
    the job lists <checkpoint prefix>/ and picks the highest checkpoint-<step>
      -> KMS Decrypt unwraps that checkpoint's DEK
      -> the job verifies and decrypts the checkpoint in memory
    with no checkpoint, the job starts from step 0

  Every checkpoint:
    KMS GenerateDataKey returns a new DEK
      -> the job encrypts the checkpoint
      -> s3://<bucket>/<checkpoint prefix>/checkpoint-<step>/{data.enc, encrypted-data-key, envelope.json}
```

The bucket holds:

```text
s3://<bucket>/
├── <dataset prefix>/
│   ├── data.enc
│   ├── encrypted-data-key
│   └── envelope.json
└── <checkpoint prefix>/
    └── checkpoint-<step>/
        ├── data.enc
        ├── encrypted-data-key
        └── envelope.json
```

The dataset and checkpoints use the same layout as the [weight encryption](../oidc-envelope-encryption#weight-encryption) recipe: a 64-byte DEK split into AES-256-CBC and HMAC-SHA256 keys, with the HMAC over `IV || ciphertext` verified before decryption. `encrypted-data-key` holds the wrapped DEK, and `envelope.json` holds the IV, HMAC, and KMS encryption context. [`envelope.py`](envelope.py) streams in 8 MiB chunks, so the same code handles multi-gigabyte checkpoints. Only ciphertext is written to the job's disk.

## Setup

Prerequisites:

- AWS CLI v2
- `jq`
- OpenSSL
- Truss 0.18.45 or later
- A Baseten organization and team with OIDC enabled

Get the Baseten OIDC identifiers:

```bash
truss whoami --show-oidc
```

Fill in the values at the top of [`setup.sh`](setup.sh), then run it. Pick a new `ROLE_NAME`: the script stops if the role exists and it didn't create it. If you sign in with AWS SSO, run `AWS_PROFILE=<profile> ./setup.sh`.

```bash
./setup.sh
```

The script creates or configures the S3 bucket, KMS key, OIDC provider, IAM role, and the encrypted example dataset. The role can only:

- assume itself from a training runtime token (`type=training_container`) in your team, or one project if you set `TRAINING_PROJECT_ID`
- read the dataset prefix, and read and write the checkpoint prefix
- unwrap data keys whose encryption context `purpose` is `baseten-training-data` or `baseten-training-checkpoint`
- generate data keys for `baseten-training-checkpoint`

## Train

Copy the values printed by the setup script into [`config.py`](config.py), then start the job. If your organization has several teams, add `--team <name>`.

```bash
truss train push config.py
```

The job trains to `TOTAL_STEPS` (1,000) and saves an encrypted checkpoint every 250 steps:

```text
Decrypted 100 training rows
Saved encrypted checkpoint-250
...
Saved encrypted checkpoint-1000
Finished at step 1000: w=3.002, b=1.990
```

## Resume

Every run resumes from the highest checkpoint under `CHECKPOINT_PREFIX`. Set `TOTAL_STEPS = 2000` in `config.py` and push again; the job decrypts `checkpoint-1000` and trains to step 2,000:

```text
Decrypted 100 training rows
Resumed from encrypted checkpoint-1000 at step 1000
...
Finished at step 2000: w=3.000, b=2.000
```

To start over, delete the objects under `CHECKPOINT_PREFIX`.

## Serve an encrypted checkpoint

A checkpoint has the same files as the [weight encryption](../oidc-envelope-encryption#weight-encryption) bundle, so its model can decrypt one at startup. In [`standard-truss/config.yaml`](../oidc-envelope-encryption/weight-encryption/standard-truss/config.yaml), set the weights source to the checkpoint:

```yaml
weights:
  - source: s3://<bucket>/<checkpoint prefix>/checkpoint-<step>/
    mount_location: /models/custom
```

In [`model.py`](../oidc-envelope-encryption/weight-encryption/standard-truss/model/model.py), change `ENCRYPTED_WEIGHTS_FILE` to `data.enc`, and adapt `predict` to the checkpoint's `w` and `b`.

The model's role is separate from the training role. It must trust `type=model_build` and `type=model_container` tokens, read the checkpoint prefix, and call `kms:Decrypt` on this recipe's KMS key. A checkpoint's encryption context `purpose` is `baseten-training-checkpoint`; scope `kms:Decrypt` to it if you add a condition. Don't point the weight encryption `setup.sh` at the checkpoint prefix: it uploads its example weights there.

## Revoke access or shred the data

The KMS key is the only way to read the dataset and checkpoints, so the customer controls access through it:

- **Revoke (reversible):** disable the key, or remove the role's trust policy. New jobs fail at the first KMS call; enabling the key again restores access.

  ```bash
  aws kms disable-key --key-id "${KMS_KEY_ARN}" --region "${AWS_REGION}"
  aws kms enable-key --key-id "${KMS_KEY_ARN}" --region "${AWS_REGION}"
  ```

- **Crypto-shred (permanent):** schedule the key for deletion. AWS disables the key immediately and deletes it after a 7–30 day waiting period. After that, every copy of the ciphertext is unreadable: the dataset and checkpoints in your bucket, and any cache or backup of them.

  ```bash
  aws kms schedule-key-deletion --key-id "${KMS_KEY_ARN}" --pending-window-in-days 7 --region "${AWS_REGION}"
  ```

Key granularity decides what can be shredded independently. Use a separate KMS key per dataset, customer, or project when one must be destroyed without the others.

Shredding stops new decryption, not processes that already hold a plaintext DEK: a job that is running keeps its decrypted data until it exits. Plaintext the job writes to disk is not covered either; see below.

## Security boundary

The OIDC token is exchanged for temporary AWS credentials; it is not sent in the KMS request body. The KEK never leaves AWS KMS. Only the plaintext DEK leaves KMS after an authorized call.

The training code is customer-owned. After KMS returns a plaintext DEK, that code is responsible for protecting it and the decrypted data:

- Keep plaintext in memory or `/dev/shm`. Plaintext written to node-local disk, such as a Hugging Face or PyTorch cache, a dataloader temporary file, or a core dump, is outside this protection and isn't removed by shredding the key.
- Don't log plaintext DEKs, decrypted data, OIDC tokens, or temporary AWS credentials. Job logs are stored by Baseten and aren't encrypted with your key.
- Checkpoints are stored in your bucket, so `truss train deploy_checkpoints` can't deploy them. [Serve them](#serve-an-encrypted-checkpoint) with the weight encryption model instead.
- S3 object names and sizes are not encrypted.

AWS CloudTrail records every KMS operation.

## Performance cost

Each run adds STS and KMS calls at startup, and one `GenerateDataKey` call and an S3 upload per checkpoint. Encrypting and decrypting add CPU time proportional to the data size; for large checkpoints or datasets streamed from shared storage, this can lower training throughput. In multi-node jobs each container calls KMS on its own, so stay within your account's [KMS request quotas](https://docs.aws.amazon.com/kms/latest/developerguide/requests-per-second.html).

## Other use cases

The same pattern can protect other training assets:

- Decrypt a customer-specific base model or LoRA adapter before fine-tuning it.
- Encrypt evaluation results or generated samples before writing them to shared storage.
- Revoke a project's access to its data and checkpoints without deleting them.
