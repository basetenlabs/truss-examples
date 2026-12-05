"""Environment knobs for the MOSS-Transcribe-Diarize long-form proxy.

Every knob is an environment variable so /batch-bench can sweep it with
`truss_overrides.environment_variables`. Defaults are the plain single-pass proxy: every
request is forwarded to SGLang Omni unchanged (same prompt, same output budget), only timed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


def _env_float(name: str, default: float | None) -> float | None:
    raw = os.environ.get(name, "").strip()
    if raw == "":
        return default
    return float(raw)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return default if raw == "" else int(raw)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if raw == "":
        return default
    return raw in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    # Where the proxy listens and where SGLang Omni listens.
    listen_host: str = "0.0.0.0"
    listen_port: int = 8000
    upstream: str = "http://127.0.0.1:8001"
    # Checkpoint dir; its tokenizer.json counts completion tokens for the timing log.
    model_path: str = "/app/checkpoint/model"
    # Lever 1: server-side chunking. 0 = single pass (default).
    chunk_s: float = 0.0
    chunk_trigger_s: float | None = None  # default: chunk_s * 1.1
    cut_search_s: float = 20.0  # look this far either side of a boundary for the quietest frame
    max_inflight_chunks: int = 64  # bound on chunk sub-requests in flight across all requests
    max_audio_s: float = 7200.0  # longer chunked requests get 413 (2 h; 1 h is the longest measured)
    # Decoded PCM (32 KB per audio second) is held for a chunked request's whole generation
    # phase. A chunked request reserves max_audio_s from this process-wide budget before decoding
    # (waiting up to buffer_wait_s, then 503) and shrinks it to the decoded length.
    # 16 h is ~1.8 GB of PCM, 2x the 30-minute x 16-concurrent benchmark cell.
    max_buffered_audio_s: float = 57600.0
    buffer_wait_s: float = 300.0
    # Request bodies all transcription requests may buffer at once; each reserves twice its
    # Content-Length (the body plus the parsed file) before reading, or 200 MB without one,
    # waiting up to buffer_wait_s, then 503. 4 GiB fits 16 concurrent 100 MB uploads plus headroom.
    max_buffered_body_mb: int = 4096
    # Bounds reading one request body while it holds its body-budget reservation; a stalled
    # upload gets 408 and frees the reservation. 300 s fits 100 MB at ~2.7 Mbit/s.
    body_read_timeout_s: float = 300.0
    max_concurrent_decodes: int = 2  # whole-file PCM decodes running at once across requests
    # Audio preparation for chunked requests (blocking work runs on prep_threads threads).
    # prep_parallel decodes long audio as prep_threads integer-second ffmpeg segments in
    # parallel; a seam whose overlap differs from the next segment's head falls back to the
    # sequential decode (prep_seam_fallback=False keeps the parallel samples instead).
    prep_threads: int = 4
    prep_parallel: bool = False
    prep_seam_fallback: bool = True
    prep_min_seg_s: float = 120.0
    # Cross-chunk speaker linking (only when a request is chunked). "embed" = WeSpeaker
    # ResNet34-LM embeddings + constrained agglomerative clustering (linking.py); "none" =
    # chunk-local labels S<chunk><local>.
    speaker_link: str = "embed"
    link_threshold: float = 0.30  # cosine similarity at which clusters stop merging
    link_max_s: float = 30.0  # seconds of a speaker's own speech embedded per chunk
    link_min_s: float = 2.0  # below this, an item joins its nearest cluster instead of seeding one
    # Clustering is O(n^3) in (chunk, speaker) items (~0.4 s at 200, ~22 s at 800); above this a
    # request keeps chunk-local labels, as with "none". 512 is ~6 h at 300 s chunks x 7 speakers.
    link_max_items: int = 512
    link_model_path: str = "/models/wespeaker-resnet34-lm"
    link_device: str = "auto"  # auto | cuda | cpu
    link_gpu_mem_fraction: float = 0.02  # torch allocator cap in the proxy process
    link_cpu_threads: int = 2
    # Lever 2: max_new_tokens rule (per request or chunk). Unset = send none, so SGLang Omni
    # applies its own default, max(5120, 10 x audio seconds); a client's max_new_tokens is kept,
    # capped at max_tokens_cap.
    max_tokens_per_s: float | None = None
    max_tokens_base: int = 256
    max_tokens_cap: int = 65536
    # Logging.
    log_timing: bool = True

    @property
    def link_embed(self) -> bool:
        """Whether the proxy loads the speaker-embedding model (chunking on and MOSS_LINK=embed)."""
        return self.chunk_s > 0 and self.speaker_link == "embed"

    @property
    def effective_chunk_trigger_s(self) -> float:
        if self.chunk_trigger_s is not None:
            return self.chunk_trigger_s
        return self.chunk_s * 1.1


def load() -> Settings:
    link = (os.environ.get("MOSS_LINK", "").strip() or "embed").lower()
    if link not in ("embed", "none"):
        raise ValueError(f"MOSS_LINK must be embed or none, got {link!r}")
    settings = Settings(
        listen_host=os.environ.get("MOSS_PROXY_HOST", "0.0.0.0"),
        listen_port=_env_int("MOSS_PROXY_PORT", 8000),
        upstream=os.environ.get("MOSS_UPSTREAM", "http://127.0.0.1:8001").rstrip("/"),
        model_path=os.environ.get("MOSS_MODEL_PATH", "/app/checkpoint/model"),
        chunk_s=_env_float("MOSS_CHUNK_S", 0.0) or 0.0,
        chunk_trigger_s=_env_float("MOSS_CHUNK_TRIGGER_S", None),
        cut_search_s=_env_float("MOSS_CUT_SEARCH_S", 20.0) or 0.0,
        max_inflight_chunks=_env_int("MOSS_MAX_INFLIGHT_CHUNKS", 64),
        max_audio_s=_env_float("MOSS_MAX_AUDIO_S", 7200.0),
        max_buffered_audio_s=_env_float("MOSS_MAX_BUFFERED_AUDIO_S", 57600.0),
        buffer_wait_s=_env_float("MOSS_BUFFER_WAIT_S", 300.0),
        max_buffered_body_mb=_env_int("MOSS_MAX_BUFFERED_BODY_MB", 4096),
        body_read_timeout_s=_env_float("MOSS_BODY_READ_TIMEOUT_S", 300.0),
        max_concurrent_decodes=max(1, _env_int("MOSS_MAX_CONCURRENT_DECODES", 2)),
        prep_threads=max(1, _env_int("MOSS_PREP_THREADS", 4)),
        prep_parallel=_env_bool("MOSS_PREP_PARALLEL", False),
        prep_seam_fallback=_env_bool("MOSS_PREP_SEAM_FALLBACK", True),
        prep_min_seg_s=_env_float("MOSS_PREP_MIN_SEG_S", 120.0),
        speaker_link=link,
        link_threshold=_env_float("MOSS_LINK_THRESHOLD", 0.30),
        link_max_s=_env_float("MOSS_LINK_MAX_S", 30.0),
        link_min_s=_env_float("MOSS_LINK_MIN_S", 2.0),
        link_max_items=_env_int("MOSS_LINK_MAX_ITEMS", 512),
        link_model_path=os.environ.get("MOSS_LINK_MODEL_PATH", "/models/wespeaker-resnet34-lm"),
        link_device=os.environ.get("MOSS_LINK_DEVICE", "auto").strip() or "auto",
        link_gpu_mem_fraction=_env_float("MOSS_LINK_GPU_MEM_FRACTION", 0.02),
        link_cpu_threads=_env_int("MOSS_LINK_CPU_THREADS", 2),
        max_tokens_per_s=_env_float("MOSS_MAX_TOKENS_PER_S", None),
        max_tokens_base=_env_int("MOSS_MAX_TOKENS_BASE", 256),
        max_tokens_cap=_env_int("MOSS_MAX_TOKENS_CAP", 65536),
        log_timing=_env_bool("MOSS_LOG_TIMING", True),
    )
    if settings.max_buffered_audio_s < settings.max_audio_s:
        raise ValueError(f"MOSS_MAX_BUFFERED_AUDIO_S ({settings.max_buffered_audio_s}) must be at least "
                         f"MOSS_MAX_AUDIO_S ({settings.max_audio_s}), or a request at the limit never runs")
    if settings.max_buffered_body_mb < 200:
        raise ValueError(f"MOSS_MAX_BUFFERED_BODY_MB ({settings.max_buffered_body_mb}) must be at least 200 "
                         "(twice the 100 MB body limit), or a request at the limit never runs")
    return settings
