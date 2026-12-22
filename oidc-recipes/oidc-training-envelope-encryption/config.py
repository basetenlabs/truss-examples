from truss_train import definitions

# FILL ME: copy these from the output of setup.sh
AWS_ROLE_ARN = ""  # e.g. arn:aws:iam::123456789012:role/BasetenTrainingEnvelopeRole
AWS_REGION = ""  # e.g. us-west-2
S3_BUCKET = ""  # e.g. mybucket
S3_PREFIX = ""  # e.g. datasets/linear
CHECKPOINT_PREFIX = ""  # e.g. checkpoints/linear
KMS_KEY_ARN = ""  # e.g. arn:aws:kms:us-west-2:123456789012:key/example

# Each run resumes from the latest checkpoint and trains up to this step.
TOTAL_STEPS = 1000

runtime = definitions.Runtime(
    start_commands=["pip install --quiet boto3 cryptography", "python train.py"],
    environment_variables={
        "AWS_ROLE_ARN": AWS_ROLE_ARN,
        "AWS_REGION": AWS_REGION,
        "S3_BUCKET": S3_BUCKET,
        "S3_PREFIX": S3_PREFIX,
        "CHECKPOINT_PREFIX": CHECKPOINT_PREFIX,
        "KMS_KEY_ARN": KMS_KEY_ARN,
        "TOTAL_STEPS": str(TOTAL_STEPS),
        "CHECKPOINT_EVERY": "250",
    },
    oidc=definitions.RuntimeOIDC(enabled=True),
)

training_job = definitions.TrainingJob(
    image=definitions.Image(base_image="python:3.13-slim"),
    compute=definitions.Compute(cpu_count=1, memory="2Gi"),
    runtime=runtime,
)

project = definitions.TrainingProject(
    name="oidc-training-envelope-encryption", job=training_job
)
