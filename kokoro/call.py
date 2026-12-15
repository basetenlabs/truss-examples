import base64
import os
from pathlib import Path

import httpx

response = httpx.post(
    os.environ["BASETEN_PREDICT_URL"],
    headers={"Authorization": f"Api-Key {os.environ['BASETEN_API_KEY']}"},
    json={"text": "Hello world", "voice": "af_heart", "speed": 1.0},
    timeout=90,
)
response.raise_for_status()

audio = base64.b64decode(response.json()["base64"])
Path("output.wav").write_bytes(audio)
print("Audio saved to output.wav")
