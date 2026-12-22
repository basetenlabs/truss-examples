# OIDC Recipes

These examples use the OIDC token available to running model and training job code through [runtime OIDC](https://docs.baseten.co/organization/oidc#use-oidc-at-runtime). They show how a model or training job can access customer-owned resources without storing long-lived credentials.

The recipes use AWS, but the same pattern is available from other OIDC-compatible providers:

- [AWS](https://docs.aws.amazon.com/IAM/latest/UserGuide/id_roles_providers_oidc.html)
- [GCP](https://docs.cloud.google.com/iam/docs/workload-identity-federation)
- [Azure](https://learn.microsoft.com/en-us/entra/workload-id/workload-identity-federation)
- [HashiCorp Vault](https://developer.hashicorp.com/vault/docs/auth/jwt#jwt-authentication)
- [Snowflake](https://docs.snowflake.com/en/user-guide/workload-identity-federation)
- [Databricks](https://docs.databricks.com/aws/en/dev-tools/auth/oauth-federation)

## Recipes

- [`oidc-fetch-a-resource`](oidc-fetch-a-resource): Fetch an object from S3 at request time.
- [`oidc-envelope-encryption`](oidc-envelope-encryption): Protect model weights and inference payloads with customer-owned AWS KMS keys.
- [`oidc-training-fetch-a-resource`](oidc-training-fetch-a-resource): Read an object from S3 in a training job.
- [`oidc-training-envelope-encryption`](oidc-training-envelope-encryption): Protect training data and checkpoints with a customer-owned AWS KMS key.

## Folder structure

Recipes contain:

- `README.md`: What the recipe does and how to run it.
- `setup.sh`: Creates the example AWS resources and OIDC trust.
- `standard-truss/`: A regular Truss with `config.yaml` and `model/model.py`.
- `custom-base-image/`: An optional custom-server Truss.

Training recipes contain a `config.py` training project and a `train.py` script in place of the Truss directories.

The envelope-encryption recipe has separate `weight-encryption/` and `payload-encryption/` flows. Fill in values marked `FILL ME` or left empty in `setup.sh` and in `config.yaml` or `config.py`. Run the setup script first and copy its output into the config. Then run `truss push` on the relevant Truss directory, or `truss train push config.py` for a training recipe.
