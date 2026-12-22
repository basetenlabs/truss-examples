# OIDC: Fetch a Resource from a Training Job
_Application: Reading text from an object in an S3 bucket during training_

This recipe is the training-job version of [`oidc-fetch-a-resource`](../oidc-fetch-a-resource). A training job reads a customer-owned S3 object _without_ storing any long-term credentials. Instead, configure trust in the B10 IdP and establish a session by sending the job's OIDC token.

## Setup

This recipe requires Truss 0.18.45 or later.

1. Run `truss whoami --show-oidc` to get your Baseten organization and team IDs.
2. Fill in the values at the top of [`setup.sh`](setup.sh). Leave `TRAINING_PROJECT_ID` as `*` to trust every training project in the team, or set it to one project's ID. Pick a new `ROLE_NAME`: the script stops if the role exists and it didn't create it.
3. Run `./setup.sh`. If you sign in with AWS SSO, run `AWS_PROFILE=<profile> ./setup.sh`.
4. Copy the printed role, region, bucket, and key into [`config.py`](config.py).
5. Start the job with `truss train push config.py`. If your organization has several teams, add `--team <name>`.

`config.py` turns on runtime OIDC with `oidc=definitions.RuntimeOIDC(enabled=True)`. Baseten mounts the token in every container before `start_commands` run. [`train.py`](train.py) maps `B10_OIDC_TOKEN_PATH` to boto3's web-identity token variable, and boto3 exchanges the token for short-lived AWS credentials. The job logs the object's text:

```text
Read from s3://mybucket/inputs/review.txt: Contents of the S3 object
```

## Trust policy

Training runtime tokens have `type` set to `training_container` and a subject that names the project and job:

```text
v=1:org={org_id}:team={team_id}:project={project_id}:job={job_id}:type=training_container
```

The setup script trusts `job=*`. Every run gets a new job ID, so a trust policy that names a job stops working on the next run. Scope trust to an organization, team, or project instead.

## Other uses

The same pattern works for any resource a training job needs from a customer-owned account:

- stream a training dataset from S3 instead of uploading it to Baseten
- write checkpoints, metrics, or evaluation results to a customer-owned bucket
- pull a base model, tokenizer, or LoRA adapter that can't leave the customer's account
- read hyperparameters or a data manifest that lives in one place for every run

For data that should stay encrypted with a customer-owned key, see [`oidc-training-envelope-encryption`](../oidc-training-envelope-encryption).
