from truss_train import definitions

# FILL ME: copy these from the output of setup.sh
AWS_ROLE_ARN = ""  # e.g. arn:aws:iam::123456789012:role/BasetenTrainingOIDCRole
AWS_REGION = ""  # e.g. us-west-2
S3_BUCKET = ""  # e.g. mybucket
S3_KEY = ""  # e.g. inputs/review.txt

runtime = definitions.Runtime(
    start_commands=["pip install --quiet boto3", "python train.py"],
    environment_variables={
        "AWS_ROLE_ARN": AWS_ROLE_ARN,
        "AWS_REGION": AWS_REGION,
        "S3_BUCKET": S3_BUCKET,
        "S3_KEY": S3_KEY,
    },
    oidc=definitions.RuntimeOIDC(enabled=True),
)

training_job = definitions.TrainingJob(
    image=definitions.Image(base_image="python:3.13-slim"),
    compute=definitions.Compute(cpu_count=1, memory="2Gi"),
    runtime=runtime,
)

project = definitions.TrainingProject(
    name="oidc-training-fetch-a-resource", job=training_job
)
