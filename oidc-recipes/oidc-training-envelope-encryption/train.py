import io
import json
import os
import re
import tempfile
from pathlib import Path

import boto3

from envelope import ENVELOPE_FILE, ENVELOPE_FILES, decrypt, encrypt

CHECKPOINT_CONTEXT_PURPOSE = "baseten-training-checkpoint"
# envelope.json is uploaded last, so its presence marks a complete checkpoint.
COMPLETE_CHECKPOINT_KEY = re.compile(rf"checkpoint-(\d+)/{re.escape(ENVELOPE_FILE)}")
LEARNING_RATE = 0.01


def get_aws_clients():
    os.environ["AWS_WEB_IDENTITY_TOKEN_FILE"] = os.environ["B10_OIDC_TOKEN_PATH"]
    os.environ["AWS_ROLE_SESSION_NAME"] = "baseten-training-envelope"
    session = boto3.Session(region_name=os.environ["AWS_REGION"])
    return session.client("s3"), session.client("kms")


def read_encrypted(s3, kms, prefix: str) -> bytes:
    plaintext = io.BytesIO()
    with tempfile.TemporaryDirectory() as encrypted_dir:
        for name in ENVELOPE_FILES:
            s3.download_file(
                os.environ["S3_BUCKET"],
                f"{prefix}/{name}",
                str(Path(encrypted_dir) / name),
            )
        decrypt(kms, Path(encrypted_dir), plaintext)
    return plaintext.getvalue()


def load_dataset(s3, kms) -> list[tuple[float, float]]:
    rows = read_encrypted(s3, kms, os.environ["S3_PREFIX"]).decode().splitlines()[1:]
    return [tuple(float(v) for v in row.split(",")) for row in rows]


def latest_checkpoint_step(s3) -> int | None:
    root = f"{os.environ['CHECKPOINT_PREFIX']}/"
    steps = []
    pages = s3.get_paginator("list_objects_v2").paginate(
        Bucket=os.environ["S3_BUCKET"], Prefix=root
    )
    for page in pages:
        for obj in page.get("Contents", []):
            key = obj["Key"].removeprefix(root)
            if match := COMPLETE_CHECKPOINT_KEY.fullmatch(key):
                steps.append(int(match[1]))
    return max(steps, default=None)


def load_checkpoint(s3, kms, step: int) -> dict:
    prefix = f"{os.environ['CHECKPOINT_PREFIX']}/checkpoint-{step}"
    return json.loads(read_encrypted(s3, kms, prefix))


def save_checkpoint(s3, kms, state: dict) -> None:
    name = f"checkpoint-{state['step']}"
    with tempfile.TemporaryDirectory() as encrypted_dir:
        encrypt(
            kms,
            os.environ["KMS_KEY_ARN"],
            {"purpose": CHECKPOINT_CONTEXT_PURPOSE, "checkpoint": name},
            io.BytesIO(json.dumps(state).encode()),
            Path(encrypted_dir),
        )
        for file_name in ENVELOPE_FILES:
            s3.upload_file(
                str(Path(encrypted_dir) / file_name),
                os.environ["S3_BUCKET"],
                f"{os.environ['CHECKPOINT_PREFIX']}/{name}/{file_name}",
            )
    print(f"Saved encrypted {name}")


def train_step(state: dict, data: list[tuple[float, float]]) -> None:
    grad_w = grad_b = 0.0
    for x, y in data:
        error = state["w"] * x + state["b"] - y
        grad_w += 2 * error * x / len(data)
        grad_b += 2 * error / len(data)
    state["w"] -= LEARNING_RATE * grad_w
    state["b"] -= LEARNING_RATE * grad_b
    state["step"] += 1


def main():
    total_steps = int(os.environ["TOTAL_STEPS"])
    checkpoint_every = int(os.environ["CHECKPOINT_EVERY"])

    s3, kms = get_aws_clients()
    data = load_dataset(s3, kms)
    print(f"Decrypted {len(data)} training rows")

    state = {"step": 0, "w": 0.0, "b": 0.0}
    if (step := latest_checkpoint_step(s3)) is not None:
        state = load_checkpoint(s3, kms, step)
        print(f"Resumed from encrypted checkpoint-{step} at step {state['step']}")

    while state["step"] < total_steps:
        train_step(state, data)
        if state["step"] % checkpoint_every == 0:
            save_checkpoint(s3, kms, state)

    print(f"Finished at step {state['step']}: w={state['w']:.3f}, b={state['b']:.3f}")


if __name__ == "__main__":
    main()
