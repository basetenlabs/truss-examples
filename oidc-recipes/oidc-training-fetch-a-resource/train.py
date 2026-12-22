import os

import boto3


def get_s3_client():
    os.environ["AWS_WEB_IDENTITY_TOKEN_FILE"] = os.environ["B10_OIDC_TOKEN_PATH"]
    return boto3.client("s3")


def main():
    bucket = os.environ["S3_BUCKET"]
    key = os.environ["S3_KEY"]
    resp = get_s3_client().get_object(Bucket=bucket, Key=key)
    text = resp["Body"].read().decode("utf-8").strip()
    print(f"Read from s3://{bucket}/{key}: {text}")


if __name__ == "__main__":
    main()
