import base64
import hashlib
import hmac
import json
import os
from pathlib import Path
from typing import BinaryIO

from cryptography.hazmat.primitives import padding
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

ENVELOPE_VERSION = 1
ENVELOPE_ALGORITHM = "AES-256-CBC-HMAC-SHA256"
CIPHERTEXT_FILE = "data.enc"
ENCRYPTED_DATA_KEY_FILE = "encrypted-data-key"
ENVELOPE_FILE = "envelope.json"
ENVELOPE_FILES = (CIPHERTEXT_FILE, ENCRYPTED_DATA_KEY_FILE, ENVELOPE_FILE)
CHUNK_BYTES = 8 << 20


def split_data_key(data_key: bytes) -> tuple[bytes, bytes]:
    if len(data_key) != 64:
        raise ValueError("Expected a 64-byte envelope data key from KMS.")
    return data_key[:32], data_key[32:]


def encrypt(kms, key_id: str, context: dict, src: BinaryIO, out_dir: Path) -> None:
    """Encrypt `src` into `out_dir` with a new data key, and write its wrapped key and envelope."""
    response = kms.generate_data_key(
        KeyId=key_id, NumberOfBytes=64, EncryptionContext=context
    )
    encryption_key, mac_key = split_data_key(response["Plaintext"])
    iv = os.urandom(16)

    encryptor = Cipher(algorithms.AES(encryption_key), modes.CBC(iv)).encryptor()
    padder = padding.PKCS7(algorithms.AES.block_size).padder()
    mac = hmac.new(mac_key, iv, hashlib.sha256)

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / CIPHERTEXT_FILE, "wb") as out:
        while chunk := src.read(CHUNK_BYTES):
            ciphertext = encryptor.update(padder.update(chunk))
            mac.update(ciphertext)
            out.write(ciphertext)
        ciphertext = encryptor.update(padder.finalize()) + encryptor.finalize()
        mac.update(ciphertext)
        out.write(ciphertext)

    (out_dir / ENCRYPTED_DATA_KEY_FILE).write_bytes(response["CiphertextBlob"])
    envelope = {
        "version": ENVELOPE_VERSION,
        "algorithm": ENVELOPE_ALGORITHM,
        "iv": base64.b64encode(iv).decode(),
        "hmac": base64.b64encode(mac.digest()).decode(),
        "encryption_context": context,
    }
    (out_dir / ENVELOPE_FILE).write_text(json.dumps(envelope, indent=2))


def decrypt(kms, in_dir: Path, dst: BinaryIO) -> None:
    """Verify `in_dir/data.enc` against its envelope, then decrypt it into `dst`."""
    envelope = json.loads((in_dir / ENVELOPE_FILE).read_text())
    if envelope.get("version") != ENVELOPE_VERSION:
        raise ValueError("Unsupported envelope version.")
    if envelope.get("algorithm") != ENVELOPE_ALGORITHM:
        raise ValueError("Unsupported envelope algorithm.")

    response = kms.decrypt(
        CiphertextBlob=(in_dir / ENCRYPTED_DATA_KEY_FILE).read_bytes(),
        EncryptionContext=envelope["encryption_context"],
    )
    encryption_key, mac_key = split_data_key(response["Plaintext"])
    iv = base64.b64decode(envelope["iv"], validate=True)
    expected_mac = base64.b64decode(envelope["hmac"], validate=True)
    ciphertext_path = in_dir / CIPHERTEXT_FILE

    # Verify the whole file before decrypting any of it.
    mac = hmac.new(mac_key, iv, hashlib.sha256)
    with open(ciphertext_path, "rb") as f:
        while chunk := f.read(CHUNK_BYTES):
            mac.update(chunk)
    if not hmac.compare_digest(mac.digest(), expected_mac):
        raise ValueError(f"{ciphertext_path} failed integrity verification.")

    decryptor = Cipher(algorithms.AES(encryption_key), modes.CBC(iv)).decryptor()
    unpadder = padding.PKCS7(algorithms.AES.block_size).unpadder()
    with open(ciphertext_path, "rb") as f:
        while chunk := f.read(CHUNK_BYTES):
            dst.write(unpadder.update(decryptor.update(chunk)))
    dst.write(unpadder.update(decryptor.finalize()) + unpadder.finalize())
