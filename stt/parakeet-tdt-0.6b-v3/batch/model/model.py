"""Custom Python Truss model for nvidia/parakeet-tdt-0.6b-v3 (STT).

FastConformer-TDT transducer served through NVIDIA NeMo — no vLLM/SGLang
implementation exists for this architecture, so this follows the registry's
custom `model/model.py` path (b10-bench protocol: `baseten_predict`).

A device health probe after any CUDA error, fail-fast when it fails, and a log of the
last few batches when one fails (see FATAL_EXIT_DELAY_SECONDS and _is_cuda_error);
ported from stt/fluid-speech-pro/batch-bf16.

Contract:
- in:  {"audio_url": "https://..."} or {"audio_b64": "..."}
       optional: {"timestamps": true}
- out: {"transcript": "...", "text": "...", ["timestamps": {"word": [...], "segment": [...]}]}
"""

import base64
import collections
import contextlib
import copy
import difflib
import gc
import io
import logging
import math
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time

from prometheus_client import Counter, Gauge, Histogram

LOGGER = logging.getLogger(__name__)


def _audio_fetch_error(exc: Exception) -> ValueError:
    """An audio_url fetch failure without the URL. httpx puts the full URL, signed query
    included, in its error text, and that text reaches the logs via LOGGER.exception (ZDR)."""
    import httpx

    if isinstance(exc, httpx.HTTPStatusError):
        return ValueError(f"audio fetch failed: HTTP {exc.response.status_code}")
    return ValueError(f"audio fetch failed: {type(exc).__name__}")


# Request audio that ffmpeg reads from disk lives in a per-process directory. A process that
# dies mid-request (os._exit on a fatal CUDA error, an OOM kill) skips every `with` cleanup,
# so load() also removes directories left by processes that are gone: no customer audio
# outlives its request (ZDR).
AUDIO_TMP_PREFIX = "parakeet-audio-"


def _audio_tmp_dir() -> str:
    path = os.path.join(tempfile.gettempdir(), f"{AUDIO_TMP_PREFIX}{os.getpid()}")
    os.makedirs(path, exist_ok=True)
    return path


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _remove_stale_audio_tmp_dirs() -> None:
    root = tempfile.gettempdir()
    for name in os.listdir(root):
        pid = name[len(AUDIO_TMP_PREFIX):]
        if not name.startswith(AUDIO_TMP_PREFIX) or not pid.isdigit():
            continue
        if int(pid) != os.getpid() and _pid_alive(int(pid)):
            continue
        shutil.rmtree(os.path.join(root, name), ignore_errors=True)


# --- caller-audio safety ------------------------------------------------------------------------
# An upload (or a fetched file) that is really a playlist (HLS #EXTM3U, ffconcat) makes ffmpeg and
# libav open every URL inside it from inside the replica. Every decode of caller bytes pins the
# demuxer list and allows only local protocols; the magic-byte check is defense in depth on top.
# Rule: stt/.claude/baseten-voice-onboarding-ci-first/references/config-and-pr.md, "Decode caller
# audio with a pinned format and local-only protocols".
_AUDIO_FORMAT_WHITELIST = "wav,mp3,flac,ogg,mov,matroska,aac,amr,aiff,caf"
_PLAYLIST_MARKERS = (b"#extm3u", b"#ext-x-", b"ffconcat")


def _ffmpeg_input_args(protocol: str = "file") -> list:
    """ffmpeg/ffprobe options that go before ``-i``: local reads and audio demuxers only."""
    return ["-protocol_whitelist", protocol, "-format_whitelist", _AUDIO_FORMAT_WHITELIST]


def _id3_tag_end(header: bytes, pos: int = 0) -> int:
    """Offset just past the ID3v2 tag whose 10-byte header starts at ``pos``."""
    if len(header) < 10 or any(b & 0x80 for b in header[6:10]):
        raise ValueError("unsupported audio container")
    end = pos + 10 + ((header[6] << 21) | (header[7] << 14) | (header[8] << 7) | header[9])
    return end + 10 if header[5] & 0x10 else end  # footer present


def _check_audio_magic(data: bytes) -> None:
    """Raise ValueError unless ``data`` starts like a supported audio container.

    Playlist markers anywhere in the first 64 KB are refused. ffmpeg skips a leading ID3v2 tag
    before it probes, so after one only MPEG/ADTS frame sync or FLAC is accepted. The message
    names the reason, never the content (ZDR).
    """
    lowered = bytes(data[:65536]).lower()
    if any(marker in lowered for marker in _PLAYLIST_MARKERS):
        raise ValueError("playlist input is not accepted")
    head = bytes(data[:16])
    if head[:3] == b"ID3":
        # ffmpeg skips leading ID3v2 tags (stacked ones too) and zero padding before the audio,
        # so what follows them must be MPEG/ADTS frame sync or FLAC.
        pos = 0
        while bytes(data[pos : pos + 3]) == b"ID3":
            pos = _id3_tag_end(bytes(data[pos : pos + 10]), pos)
        pad = bytes(data[pos : pos + (1 << 20)])
        pos += len(pad) - len(pad.lstrip(b"\x00"))
        after = bytes(data[pos : pos + 4])
        if not ((len(after) > 1 and after[0] == 0xFF and after[1] & 0xE0 == 0xE0) or after == b"fLaC"):
            raise ValueError("unsupported audio container")
        return
    known = (
        (head[:4] in (b"RIFF", b"RF64") and head[8:12] == b"WAVE")
        or (len(head) > 1 and head[0] == 0xFF and head[1] & 0xE0 == 0xE0)  # MPEG audio / ADTS
        or head[:4] in (b"fLaC", b"OggS", b"\x1aE\xdf\xa3", b"caff")  # FLAC, Ogg, Matroska/WebM, CAF
        or head[4:8] == b"ftyp"  # MP4 / M4A / MOV
        or (head[:4] == b"FORM" and head[8:12] in (b"AIFF", b"AIFC"))
        or head[:5] == b"#!AMR"
    )
    if not known:
        raise ValueError("unsupported audio container")


# --- caller audio URLs ----------------------------------------------------------------------------
# A caller's audio URL is fetched from inside the cluster, so only http(s) URLs whose host resolves
# to public addresses are fetched, and redirects are not followed (rule:
# config-and-pr.md, "Fetch caller audio URLs from public addresses only"). Errors name the
# reason, never the URL (ZDR).


def _is_public_ip(addr: str) -> bool:
    import ipaddress

    ip = ipaddress.ip_address(addr.split("%", 1)[0])
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_global and not ip.is_multicast


def _check_public_audio_url(url: str) -> str:
    """Raise ValueError unless ``url`` is http(s) and its host resolves only to public addresses
    (loopback, private, link-local and metadata addresses are refused); return the first one."""
    import socket
    from urllib.parse import urlsplit

    try:
        parts = urlsplit(url)
        host, port = parts.hostname, parts.port
    except ValueError:
        raise ValueError("the audio URL is not a valid http(s) URL") from None
    if parts.scheme not in ("http", "https") or not host:
        raise ValueError("the audio URL (or a redirect) is not an http(s) URL")
    try:
        infos = socket.getaddrinfo(host, port or (443 if parts.scheme == "https" else 80), proto=socket.IPPROTO_TCP)
    except (OSError, UnicodeError):
        raise ValueError("the audio URL's host does not resolve") from None
    if not infos or not all(_is_public_ip(info[4][0]) for info in infos):
        raise ValueError("the audio URL's host is not a public address")
    return infos[0][4][0]


def _resolve_public(host: str, port: int) -> str:
    """Resolve ``host`` once; return its first address if every address is public, else raise."""
    import socket

    try:
        infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    except (OSError, UnicodeError):
        raise ValueError("the audio URL's host does not resolve") from None
    if not infos or not all(_is_public_ip(info[4][0]) for info in infos):
        raise ValueError("the audio URL's host is not a public address")
    return infos[0][4][0]


def _check_audio_url_hop(url: str) -> None:
    """Refuse a non-http(s) URL or redirect hop, or a literal non-public IP. A hostname is checked
    by the public-only transport when it connects."""
    import ipaddress
    from urllib.parse import urlsplit

    try:
        parts = urlsplit(url)
        host = parts.hostname
        parts.port  # noqa: B018 - raises ValueError on a bad port
    except ValueError:
        raise ValueError("the audio URL is not a valid http(s) URL") from None
    if parts.scheme not in ("http", "https") or not host:
        raise ValueError("the audio URL (or a redirect) is not an http(s) URL")
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return
    if not _is_public_ip(host):
        raise ValueError("the audio URL's host is not a public address")


def _refuse_cookies(client):
    """Never store (so never send) cookies from caller audio hosts on a client shared by requests."""
    import http.cookiejar

    client.cookies.jar.set_policy(http.cookiejar.DefaultCookiePolicy(allowed_domains=[]))
    return client


def _public_only_transport(**kwargs):
    """An httpx transport for caller audio URLs. It resolves each host once when it connects,
    refuses it unless every address is public, and connects to that checked address. The request
    keeps its URL, so the Host header, TLS SNI and certificate check, connection pooling and
    cookies stay per hostname, and a later DNS answer (rebinding) is never used."""
    import httpcore
    import httpx

    transport = httpx.HTTPTransport(**kwargs)
    inner = transport._pool._network_backend  # httpx has no public hook for the network backend

    class _PublicOnlyBackend(httpcore.NetworkBackend):
        def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
            ip = _resolve_public(host, port)
            return inner.connect_tcp(ip, port, timeout, local_address, socket_options)

        def connect_unix_socket(self, *args, **kwargs):
            raise ValueError("the audio URL is not an http(s) URL")

        def sleep(self, seconds):
            return inner.sleep(seconds)

    transport._pool._network_backend = _PublicOnlyBackend()
    return transport


MODEL_DIR = os.environ.get("MODEL_DIR", "/models/parakeet-tdt-0.6b-v3")
NEMO_CHECKPOINT = os.environ.get(
    "NEMO_CHECKPOINT", os.path.join(MODEL_DIR, "parakeet-tdt-0.6b-v3.nemo")
)
AUDIO_SAMPLE_RATE_HZ = 16_000
FFMPEG_ERROR_CONTEXT_CHARS = 2_000
MAX_BATCH_SIZE = int(os.environ.get("MAX_BATCH_SIZE", "1"))
BATCH_WINDOW_SECONDS = float(os.environ.get("BATCH_WINDOW_MS", "2")) / 1000.0
PREDICT_TIMEOUT_SECONDS = float(os.environ.get("PREDICT_TIMEOUT_SECONDS", "300"))


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_float_list(name: str, default: str = "") -> tuple[float, ...]:
    value = os.environ.get(name, default).strip()
    if not value:
        return ()
    values = tuple(sorted({float(item.strip()) for item in value.split(",")}))
    if any(item <= 0 for item in values):
        raise ValueError(f"{name} values must be positive: {value}")
    return values


if MAX_BATCH_SIZE < 1:
    raise ValueError("MAX_BATCH_SIZE must be at least 1")
if BATCH_WINDOW_SECONDS < 0:
    raise ValueError("BATCH_WINDOW_MS must be non-negative")
if PREDICT_TIMEOUT_SECONDS <= 0:
    raise ValueError("PREDICT_TIMEOUT_SECONDS must be positive")

BATCH_BUCKET_SECONDS = _env_float_list("BATCH_BUCKET_SECONDS", "2,4,8")
DIRECT_FORWARD = _env_flag("PARAKEET_DIRECT_FORWARD")
# Run the timestamps path once at startup and fail if NeMo leaves the model in
# training mode (see _restore_eval_after_transcribe).
STARTUP_MODE_CHECK = _env_flag("STARTUP_MODE_CHECK", True)
_TRANSCRIBE_MODE_LOGGED = []
REQUIRE_FULL_CUDA_GRAPH = _env_flag("REQUIRE_FULL_CUDA_GRAPH")
WARMUP_AUDIO_SECONDS = _env_float_list("WARMUP_AUDIO_SECONDS")
WARMUP_BATCH_SIZE = int(os.environ.get("WARMUP_BATCH_SIZE", "1"))
FREEZE_GC_AFTER_WARMUP = _env_flag("FREEZE_GC_AFTER_WARMUP")

if WARMUP_BATCH_SIZE < 1:
    raise ValueError("WARMUP_BATCH_SIZE must be at least 1")

# cuDNN for every GPU pass (encoder convolutions and the LSTM prediction network),
# off by default since Model Scout round 2 (#865, run 39667523725: c64 throughput
# 49.9 req/s with cuDNN off vs 16.1 with it on). "false" sets
# torch.backends.cudnn.enabled=False once at load, before warmup and CUDA-graph
# capture, so every later pass on the single GPU worker thread runs without it.
# Mirrors stt/orukeet/batch's SHORT_PATH_CUDNN: on RTX PRO 6000 (sm_120) with torch
# 2.8 / cuDNN 9.10, cuDNN spent 0.4-0.7 s in the encoder the first time it saw each
# new input length, while PyTorch's own kernels were as fast or faster once warm.
ENCODER_CUDNN = _env_flag("ENCODER_CUDNN", False)

# Length bucketing, off by default (the coarse BATCH_BUCKET_SECONDS batcher above is
# unchanged). When on, the batcher holds up to BATCH_BUCKET_LOOKAHEAD pending clips
# (default 4 x MAX_BATCH_SIZE) and builds each batch from the oldest clip plus the
# clips closest to it in length, so the coarse buckets no longer gate batching and
# batches fill more often. Timestamp requests still batch separately.
BATCH_LENGTH_BUCKETING = _env_flag("BATCH_LENGTH_BUCKETING", False)
BATCH_BUCKET_LOOKAHEAD = int(
    os.environ.get("BATCH_BUCKET_LOOKAHEAD", str(4 * MAX_BATCH_SIZE))
)
# Padding cap for length bucketing, off at 0. A clip joins a length-bucketed batch
# only if the batch's padding efficiency (summed clip length / (clips x longest
# clip)) stays at or above this value; the oldest clip always runs.
BATCH_MIN_PADDING_EFFICIENCY = float(
    os.environ.get("BATCH_MIN_PADDING_EFFICIENCY", "0")
)
# Batch window early exit, off by default (every batcher waits out BATCH_WINDOW_MS
# for more clips as before). When on, the worker stops waiting as soon as the job
# queue is empty and no predict() call is still decoding audio it will enqueue:
# nothing already inside the pod can join the batch, so the rest of the window is
# idle GPU time. #865 round 6 timing logs (woo59pn) showed that wait as a ~5.5 ms
# gap before every 2-8 clip batch and a 5.1 ms mean "batching" phase at c=1 (a
# quarter of the 21 ms pod time). Requests still in flight upstream of predict()
# are not seen, so batches can be smaller than with the full window.
BATCH_WINDOW_EARLY_EXIT = _env_flag("BATCH_WINDOW_EARLY_EXIT", False)
if BATCH_BUCKET_LOOKAHEAD < 1:
    raise ValueError("BATCH_BUCKET_LOOKAHEAD must be at least 1")
if not 0 <= BATCH_MIN_PADDING_EFFICIENCY <= 1:
    raise ValueError("BATCH_MIN_PADDING_EFFICIENCY must be between 0 and 1")

# How the model runs in reduced precision. The default is `full` bfloat16 since Model
# Scout round 2 (#865, run 39667523725): same throughput and WER as fp16 autocast,
# lower encoder time (17.8 vs 22.6 ms at c1), and no per-call autocast casts.
# `autocast` (the round-1 behavior): weights stay in the checkpoint's float32
# and every GPU pass runs under torch.autocast(INFERENCE_DTYPE), which casts weights
# and activations per op on every call. float32 means no autocast.
# `full`: load() casts the encoder, the prediction network (decoder) and the joint to
# INFERENCE_DTYPE once, before warmup captures the TDT decoder's CUDA graph, and no
# pass uses autocast. The mel preprocessor still computes in float32 from the float32
# waveform (NeMo's AudioPreprocessor casts its input to float32); only its output is
# cast to INFERENCE_DTYPE, via its dtype sentinel buffer, so the filterbank and
# window keep float32 values.
INFERENCE_DTYPE = os.environ.get("INFERENCE_DTYPE", "bfloat16").strip().lower()
if INFERENCE_DTYPE not in {"float16", "bfloat16", "float32"}:
    raise ValueError("INFERENCE_DTYPE must be float16, bfloat16 or float32")
PRECISION_MODE = os.environ.get("PRECISION_MODE", "full").strip().lower()
if PRECISION_MODE not in {"autocast", "full"}:
    raise ValueError("PRECISION_MODE must be autocast or full")

# Encoder CUDA graphs, off by default so one deployment can A/B them. Ported from
# stt/orukeet/batch-short (#604). When on, load() captures the preprocessor + encoder
# (model.forward) as one CUDA graph per (batch size, padded length): batch sizes from
# ENCODER_GRAPH_BATCH_SIZES up to the first one >= MAX_BATCH_SIZE, lengths in
# ENCODER_GRAPH_STEP_SECONDS steps up to ENCODER_GRAPH_MAX_SECONDS. A direct-path batch
# is zero-padded to the next captured batch size and length step and replayed; eager
# batching already pads every clip to the batch's longest and NeMo masks the padding.
# Any batch outside the captured range runs eagerly as before -- there is no maximum
# input length. Capture happens after the PRECISION_MODE cast and the cuDNN setting,
# in the serving dtype and never under autocast, and before NeMo captures the TDT
# decoder's own full graph. A capture failure fails load(); there is no silent eager
# fallback. Timestamp requests (NeMo transcribe()) never use the encoder graphs.
ENCODER_CUDA_GRAPHS = _env_flag("ENCODER_CUDA_GRAPHS", False)
ENCODER_GRAPH_BATCH_SIZES = tuple(
    sorted(
        {
            int(item)
            for item in os.environ.get("ENCODER_GRAPH_BATCH_SIZES", "1,2,4,8,16").split(",")
            if item.strip()
        }
    )
)
ENCODER_GRAPH_MAX_SECONDS = float(os.environ.get("ENCODER_GRAPH_MAX_SECONDS", "30"))
ENCODER_GRAPH_STEP_SECONDS = float(os.environ.get("ENCODER_GRAPH_STEP_SECONDS", "1"))
# NeMo rebuilds the encoder's relative positional table (a new tensor) whenever an
# input is longer than any seen so far, and a captured graph would keep reading the
# old, freed table. With graphs on, load() pre-builds the table for this much audio
# (default 24 min, the model's full-attention limit; about 0.6 GB in bfloat16). An
# even longer input still runs (eagerly), but rebuilds the table, and every later
# batch then runs eagerly too: each replay checks the table has not moved.
ENCODER_POS_TABLE_SECONDS = float(os.environ.get("ENCODER_POS_TABLE_SECONDS", "1440"))

# Long audio, off at 0. A batch whose longest clip is longer than this many seconds
# (direct path or timestamps; see _infer_long_timestamps) runs through a second copy
# of the encoder that uses local attention (NeMo rel_pos_local_attn,
# LONG_AUDIO_ATTENTION_CONTEXT frames each side), the
# model card's setting for audio past full attention's ~24 min. The copy is built
# once at load (about 1.2 GB in bfloat16) so the serving encoder, and the CUDA
# graphs captured from it, never change.
LONG_AUDIO_LOCAL_ATTENTION_SECONDS = float(
    os.environ.get("LONG_AUDIO_LOCAL_ATTENTION_SECONDS", "0")
)
LONG_AUDIO_ATTENTION_CONTEXT = int(os.environ.get("LONG_AUDIO_ATTENTION_CONTEXT", "128"))
# Long-clip batch cap, off at 0. With length bucketing, a batch whose longest clip
# is over 60 s holds at most max(1, LONG_AUDIO_BATCH_SECONDS // longest) clips.
# NeMo 3.0.0's subsampling splits a batch above 2**31 / 256 * 4 input elements
# (about 2,621 s of audio in one batch) by batch, and when that is impossible falls
# back to a split by channel that only handles one row: a batch of several 30-min
# clips fails with "expected input[1, 7, ...] to have 1 channels".
LONG_AUDIO_BATCH_SECONDS = float(os.environ.get("LONG_AUDIO_BATCH_SECONDS", "0"))
# Debug knobs for the long-audio fault, both default to the shipped behavior.
# DECODER_CUDA_GRAPHS=false decodes with NeMo's eager label-looping loop instead of
# its CUDA graph (set REQUIRE_FULL_CUDA_GRAPH=false with it). ENCODER_OUTPUT_CHECK
# logs, for each direct-path batch whose longest clip is over 60 s, the encoder
# output's non-finite count and largest magnitude (one device sync per such batch).
DECODER_CUDA_GRAPHS = _env_flag("DECODER_CUDA_GRAPHS", True)
# Long-audio decoder, off at 0. A batch whose longest clip is longer than this many
# seconds (direct path or timestamps) is decoded by NeMo's eager label-looping loop
# instead of its full CUDA graph. The graph decoder hit an illegal memory access on 30-min
# clips (#1456 exec 1); the eager loop decoded the same clips cleanly (exec 3).
# The graph and its state stay as they are, so the next short batch replays it.
LONG_AUDIO_EAGER_DECODER_SECONDS = float(os.environ.get("LONG_AUDIO_EAGER_DECODER_SECONDS", "0"))
if LONG_AUDIO_EAGER_DECODER_SECONDS < 0:
    raise ValueError("LONG_AUDIO_EAGER_DECODER_SECONDS must be >= 0")
ENCODER_OUTPUT_CHECK = _env_flag("ENCODER_OUTPUT_CHECK", False)
# Bench-only debug switch, off by default: handle every request as if it set
# "timestamps": true. b10-bench's baseten_predict client always sends
# "timestamps": false, so this is how a bench exercises the timestamps path.
FORCE_TIMESTAMPS = _env_flag("FORCE_TIMESTAMPS", False)
if LONG_AUDIO_LOCAL_ATTENTION_SECONDS < 0 or LONG_AUDIO_ATTENTION_CONTEXT < 1:
    raise ValueError(
        "LONG_AUDIO_LOCAL_ATTENTION_SECONDS must be >= 0 and "
        "LONG_AUDIO_ATTENTION_CONTEXT >= 1"
    )
if LONG_AUDIO_BATCH_SECONDS < 0:
    raise ValueError("LONG_AUDIO_BATCH_SECONDS must be >= 0")
# Debug, off at 0: for the first GRAPH_PARITY_BATCHES graphed batches, also run the
# unpadded batch eagerly and log how many transcripts differ. Doubles that GPU work.
GRAPH_PARITY_BATCHES = int(os.environ.get("GRAPH_PARITY_BATCHES", "0"))
if not ENCODER_GRAPH_BATCH_SIZES or ENCODER_GRAPH_BATCH_SIZES[0] < 1:
    raise ValueError("ENCODER_GRAPH_BATCH_SIZES must be positive integers")
if ENCODER_GRAPH_MAX_SECONDS <= 0 or ENCODER_GRAPH_STEP_SECONDS <= 0:
    raise ValueError("ENCODER_GRAPH_MAX_SECONDS and ENCODER_GRAPH_STEP_SECONDS must be positive")
if ENCODER_POS_TABLE_SECONDS < 0:
    raise ValueError("ENCODER_POS_TABLE_SECONDS must be non-negative")
if GRAPH_PARITY_BATCHES < 0:
    raise ValueError("GRAPH_PARITY_BATCHES must be non-negative")
if ENCODER_CUDA_GRAPHS and not DIRECT_FORWARD:
    raise ValueError("ENCODER_CUDA_GRAPHS requires PARAKEET_DIRECT_FORWARD=true")
if ENCODER_CUDA_GRAPHS and PRECISION_MODE == "autocast" and INFERENCE_DTYPE != "float32":
    # Graphs are captured in the serving dtype only; autocast is not supported.
    raise ValueError(
        "ENCODER_CUDA_GRAPHS requires PRECISION_MODE=full (or INFERENCE_DTYPE=float32)"
    )

# Encoder/decoder overlap (experiment), off by default. When on, the batch worker
# replays batch N+1's encoder graph on one CUDA stream while a second thread decodes
# batch N on another; a CUDA event hands each encoded batch over through a queue of
# depth 1, and only one decode runs at a time (NeMo's decoding object owns a single
# set of decoder state tensors). Timestamps batches, decoding rebuilds, batches
# outside the captured encoder graphs and GRAPH_PARITY_BATCHES batches first wait
# for the pipeline to drain, then run serially as before. Requires
# ENCODER_CUDA_GRAPHS: warmup sizes NeMo's decoder graph for every graphed shape, so
# an overlapped batch never makes NeMo re-capture that graph mid-pipeline.
_PIPELINE_OVERLAP_VALUE = os.environ.get("PIPELINE_OVERLAP", "false").strip().lower()
if _PIPELINE_OVERLAP_VALUE not in {"1", "true", "yes", "on", "0", "false", "no", "off"}:
    raise ValueError(f"PIPELINE_OVERLAP must be true or false, got {_PIPELINE_OVERLAP_VALUE!r}")
PIPELINE_OVERLAP = _PIPELINE_OVERLAP_VALUE in {"1", "true", "yes", "on"}
if PIPELINE_OVERLAP and not ENCODER_CUDA_GRAPHS:
    raise ValueError("PIPELINE_OVERLAP requires ENCODER_CUDA_GRAPHS=true")

# At load, transcribe one public LibriSpeech clip in the serving dtype and fail the
# deploy if the encoder output is non-finite or the WER against the known reference
# is above STARTUP_CHECK_MAX_WER, so a broken precision or decode setup fails in
# seconds instead of passing a perf bench with wrong text. A clip that cannot be
# fetched also fails startup: the check never silently skips.
STARTUP_TRANSCRIPT_CHECK = _env_flag("STARTUP_TRANSCRIPT_CHECK", True)
STARTUP_CHECK_AUDIO_URL = os.environ.get(
    "STARTUP_CHECK_AUDIO_URL",
    "https://dldata-public.s3.us-east-2.amazonaws.com/2086-149220-0033.wav",
)
STARTUP_CHECK_REFERENCE = (
    "well i don't wish to see it any more observed phoebe turning away her eyes "
    "it is certainly very like the old portrait"
)
STARTUP_CHECK_MAX_WER = float(os.environ.get("STARTUP_CHECK_MAX_WER", "0.25"))

# Debug, off at 0: log batch size, padding and encoder/decoder milliseconds for the
# first TIMING_LOG_BATCHES direct-path batches served after load. Each logged batch
# synchronizes the GPU between encoder and decoder, so keep it off for perf runs.
# With PIPELINE_OVERLAP, overlapped batches are timed with CUDA events on each
# stream instead (no device sync) and also log each stage's start on a shared GPU
# timeline, so overlap between batches can be measured.
TIMING_LOG_BATCHES = int(os.environ.get("TIMING_LOG_BATCHES", "0"))
if TIMING_LOG_BATCHES < 0:
    raise ValueError("TIMING_LOG_BATCHES must be non-negative")
_TIMING_STATE = {"serving": False, "batches": 0}


# A sticky CUDA error (illegal memory access, device-side assert, launch failure,
# misaligned address) poisons the process's CUDA context, so every later batch fails
# too. This preset did that after a device-side assert in Canary 1B V2 Track B
# (2026-11-13) and again in Model Scout E2 on #1377 (2026-11-19: one assert during
# fleurs-uk_ua, then five datasets at 100% failure on the same replica). Other CUDA
# errors (e.g. "invalid argument", Model Scout E1 on #1377) can leave the context
# usable: the old rule exited on every CUDA error and that cost 62 requests in E1.
# So after any CUDA error, only that batch fails, and a health probe (synchronize,
# then one kernel read back; same as stt/orukeet/batch) decides: if the probe errors,
# is_healthy() turns false and the process exits this many seconds later, after the
# failed batch's requests got their errors, so the replica restarts instead of
# answering 500s until someone notices. Ported from stt/fluid-speech-pro/batch-bf16
# (#1377).
FATAL_EXIT_DELAY_SECONDS = float(os.environ.get("FATAL_EXIT_DELAY_SECONDS", "2"))
FATAL_EXIT_CODE = 3
if FATAL_EXIT_DELAY_SECONDS < 0:
    raise ValueError("FATAL_EXIT_DELAY_SECONDS must be non-negative")


# How many recent batches the failed-batch log lists (oldest first).
RECENT_BATCH_LOG_SIZE = 4


def _is_cuda_error(exc) -> bool:
    """True when a CUDA runtime error is anywhere in exc's cause chain:
    torch.AcceleratorError (which torch >= 2.8 raises for CUDA runtime errors) or a
    RuntimeError carrying the runtime's "CUDA error" prefix. False for everything
    else, including "CUDA out of memory", which the caching allocator raises without
    a "CUDA error" prefix and which leaves the context usable.
    """
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if type(exc).__name__ == "AcceleratorError" or (
            isinstance(exc, RuntimeError) and "CUDA error" in str(exc)
        ):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


class ParakeetMetrics:
    """Prometheus metrics using the standard b10 model identity labels."""

    def __init__(self):
        identity_label_names = ("model_id", "model_version_id")
        self._identity_labels = {
            "model_id": os.environ.get("BT_MODEL_ID", ""),
            "model_version_id": os.environ.get("BT_MODEL_DEPLOYMENT_ID", ""),
        }
        # Match power-of-two seconds buckets used by b10 runtime metrics, with
        # enough range for long-form audio outliers.
        latency_buckets_seconds = tuple(0.001 * (2**index) for index in range(17))
        request_latency_seconds = Histogram(
            "parakeet_request_latency_seconds",
            "Parakeet request critical-path latency in seconds by phase",
            (*identity_label_names, "phase"),
            buckets=latency_buckets_seconds,
        )
        self._request_latency_by_phase = {
            phase: request_latency_seconds.labels(**self._identity_labels, phase=phase)
            for phase in (
                "preprocessing",
                "queueing",
                "batching",
                "inference",
                "postprocessing",
                "total",
            )
        }
        self.queue_depth = Gauge(
            "parakeet_queue_depth",
            "Requests waiting to be assigned to a Parakeet inference batch",
            identity_label_names,
        ).labels(**self._identity_labels)
        self.batch_size = Histogram(
            "parakeet_batch_size",
            "Number of requests in each Parakeet inference batch",
            identity_label_names,
            buckets=(1, 2, 4, 8, 16),
        ).labels(**self._identity_labels)
        # Direct-path batches by how the encoder ran: "graph" (ENCODER_CUDA_GRAPHS
        # replay) or "eager". Timestamp requests (transcribe()) are not counted.
        encoder_batches = Counter(
            "parakeet_encoder_batches",
            "Direct-path Parakeet batches by encoder execution path",
            (*identity_label_names, "path"),
        )
        self.encoder_batches = {
            path: encoder_batches.labels(**self._identity_labels, path=path)
            for path in ("graph", "eager", "local")
        }

    def observe_latency(self, phase: str, duration_seconds: float):
        self._request_latency_by_phase[phase].observe(duration_seconds)


# Prometheus uses a process-global registry, so construct each metric once.
PARAKEET_METRICS = ParakeetMetrics()


def _autocast():
    """The precision context for every GPU pass.

    Under PRECISION_MODE=full the weights were cast once at load, so this is a
    no-op; under autocast, float32 means no autocast.
    """
    if PRECISION_MODE == "full" or INFERENCE_DTYPE == "float32":
        return contextlib.nullcontext()
    import torch

    return torch.autocast(device_type="cuda", dtype=getattr(torch, INFERENCE_DTYPE))


def _normalized_words(text) -> list:
    if not isinstance(text, str):
        text = str(text)
    kept = "".join(c if c.isalnum() or c in " '" else " " for c in text.lower())
    return kept.split()


def _word_error_rate(reference: str, hypothesis) -> float:
    ref, hyp = _normalized_words(reference), _normalized_words(hypothesis)
    previous = list(range(len(hyp) + 1))
    for i, ref_word in enumerate(ref, 1):
        current = [i]
        for j, hyp_word in enumerate(hyp, 1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (ref_word != hyp_word),
                )
            )
        previous = current
    return previous[-1] / max(1, len(ref))


def _hypothesis_text(hypothesis):
    return hypothesis if isinstance(hypothesis, str) else hypothesis.text


def _modules_in_training_mode(model) -> list:
    return [name or "<root>" for name, module in model.named_modules() if module.training]


def _closest_length_batch(lengths, max_batch_size_for, min_padding_efficiency=0.0) -> list:
    """Choose one length-bucketed batch from pending clips (BATCH_LENGTH_BUCKETING).

    `lengths` are the pending clips' durations in arrival order. lengths[0], the
    oldest, is always chosen, so a clip waits at most len(lengths) batches once it
    is pending. The others are added closest in length to it first (ties in arrival
    order) while the batch stays within max_batch_size_for(its longest clip) and its
    padding efficiency, sum(lengths) / (clips x longest), stays at or above
    min_padding_efficiency (BATCH_MIN_PADDING_EFFICIENCY; 0 turns the check off).
    A clip that fails either check is skipped and farther clips are still tried.
    Returns the chosen indices in arrival order.
    """
    chosen = [0]
    longest = lengths[0]
    total = lengths[0]
    ranked = sorted(
        range(1, len(lengths)),
        key=lambda index: (abs(lengths[index] - lengths[0]), index),
    )
    for index in ranked:
        # The cap only shrinks as the longest clip grows, so a full batch stays full.
        if len(chosen) >= max_batch_size_for(longest):
            break
        candidate_longest = max(longest, lengths[index])
        if len(chosen) >= max_batch_size_for(candidate_longest):
            continue
        candidate_total = total + lengths[index]
        if (
            min_padding_efficiency > 0
            and candidate_longest > 0
            and candidate_total
            < min_padding_efficiency * (len(chosen) + 1) * candidate_longest
        ):
            continue
        chosen.append(index)
        longest = candidate_longest
        total = candidate_total
    return sorted(chosen)


def _long_audio_batch_cap(longest_seconds: float) -> int:
    """Most clips one length-bucketed batch may hold when its longest clip is
    longest_seconds: MAX_BATCH_SIZE, or with LONG_AUDIO_BATCH_SECONDS set and a
    longest clip over 60 s, LONG_AUDIO_BATCH_SECONDS // longest (at least 1)."""
    if LONG_AUDIO_BATCH_SECONDS <= 0 or longest_seconds <= 60:
        return MAX_BATCH_SIZE
    return max(1, min(MAX_BATCH_SIZE, int(LONG_AUDIO_BATCH_SECONDS // longest_seconds)))


def _graph_batch_sizes(batch_sizes, max_batch_size: int) -> tuple:
    """Batch sizes to capture: those below MAX_BATCH_SIZE plus the first one that
    covers it. Sizes above that would never be used. When none covers it, batches
    larger than the largest size run eagerly."""
    sizes = sorted(set(batch_sizes))
    kept = [size for size in sizes if size < max_batch_size]
    covering = [size for size in sizes if size >= max_batch_size]
    return tuple(kept + covering[:1])


def _round_up_samples(samples: int, step: int) -> int:
    """Pad a length up to the next whole step (at least one step)."""
    return max(1, math.ceil(samples / step)) * step


def _graph_shapes(batch_sizes, step: int, max_padded: int) -> list:
    """Every (batch, padded samples) shape to capture, largest first, so the shared
    memory pool reaches its peak on the first capture."""
    return [
        (batch, padded)
        for batch in sorted(batch_sizes, reverse=True)
        for padded in range(max_padded, 0, -step)
    ]


def _graph_key(batch: int, samples: int, batch_sizes, step: int, max_padded: int):
    """The captured shape for `batch` clips whose longest has `samples` samples, or
    None when the batch is outside the captured range (it then runs eagerly)."""
    if batch < 1 or samples < 1:
        return None
    padded_batch = next((size for size in sorted(batch_sizes) if size >= batch), None)
    padded = _round_up_samples(samples, step)
    if padded_batch is None or padded > max_padded:
        return None
    return padded_batch, padded


def _stack_waveforms(waveforms, length: int, rows=None):
    """Zero-pad waveforms into a (rows, length) float32 array plus int64 lengths.

    Rows past len(waveforms) (graph batch padding) are all-zero clips given the
    full length: a valid input whose output is dropped. A zero length would feed
    an empty clip to NeMo's per-feature normalization.
    """
    import numpy as np

    rows = len(waveforms) if rows is None else rows
    signals = np.empty((rows, length), dtype=np.float32)
    lengths = np.empty(rows, dtype=np.int64)
    _fill_waveforms(signals, lengths, waveforms)
    return signals, lengths


def _fill_waveforms(signals, lengths, waveforms):
    """_stack_waveforms into preallocated (rows, length) and (rows,) arrays."""
    rows, length = signals.shape
    if rows < len(waveforms):
        raise ValueError(f"{len(waveforms)} waveforms do not fit {rows} rows")
    signals.fill(0)
    lengths.fill(length)
    for index, waveform in enumerate(waveforms):
        if waveform.shape[0] > length:
            raise ValueError(f"waveform of {waveform.shape[0]} samples exceeds {length}")
        signals[index, : waveform.shape[0]] = waveform
        lengths[index] = waveform.shape[0]


def _batch_timing_fields(waveforms, path: str, encoder_frames: int) -> str:
    """The shape fields of a "Parakeet batch timing" log line."""
    lengths = [waveform.shape[0] for waveform in waveforms]
    max_length = max(lengths)
    return (
        f"batch={len(waveforms)}, "
        f"max_audio_s={max_length / AUDIO_SAMPLE_RATE_HZ:.2f}, "
        f"audio_s={sum(lengths) / AUDIO_SAMPLE_RATE_HZ:.3f}, "
        # Share of the padded batch that is real audio (1.0 = no padding).
        f"padding_efficiency={sum(lengths) / (len(waveforms) * max_length):.3f}, "
        f"encoder_path={path}, "
        f"encoder_frames={encoder_frames}"
    )


def _word_edits(a: str, b: str) -> int:
    matcher = difflib.SequenceMatcher(a=a.split(), b=b.split(), autojunk=False)
    return sum(
        max(i2 - i1, j2 - j1)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes()
        if tag != "equal"
    )


class EncoderGraphs:
    """CUDA graphs of model.forward() (preprocessor + encoder), keyed by (batch, samples).

    Ported from stt/orukeet/batch-short (#604). All graphs share one memory pool (a
    pool of their own, not the TDT decoder's), one static input buffer and one static
    output buffer, each graph using a view of the first batch x length elements. That
    is safe because one thread replays one graph at a time and run() clones the
    outputs before returning.
    """

    def __init__(self, model, batch_sizes, step_samples: int, max_samples: int):
        self.model = model
        self.batch_sizes = tuple(sorted(batch_sizes))
        self.step = int(step_samples)
        self.max_padded = _round_up_samples(int(max_samples), self.step)
        self.graphs = {}
        self.disabled_reason = None
        self.replays = 0
        self.pos_table_seconds = 0.0
        self.capture_seconds = 0.0
        self._pe_ptr = None
        self._signal = self._lengths = self._out = self._out_len = None
        self._pool = None

    def key(self, batch: int, samples: int):
        return _graph_key(batch, samples, self.batch_sizes, self.step, self.max_padded)

    def capture_all(self, pos_table_samples: int = 0):
        """Capture every shape. Any failure raises: the caller fails load()."""
        import torch

        encoder = self.model.encoder
        hop = int(self.model.preprocessor.featurizer.hop_length)
        # Fix the positional table before any capture. NeMo compares the feature
        # length with encoder.max_audio_length on every forward and replaces
        # pos_enc.pe with a new tensor when it is longer; a graph captured before
        # that would keep reading the old, freed table. Built in the encoder's
        # current (serving) dtype, as NeMo would.
        started_at = time.monotonic()
        max_frames = max(self.max_padded, int(pos_table_samples)) // hop + 1
        encoder.set_max_audio_length(max(encoder.max_audio_length, max_frames))
        self._pe_ptr = encoder.pos_enc.pe.data_ptr()
        torch.cuda.synchronize()
        self.pos_table_seconds = time.monotonic() - started_at

        started_at = time.monotonic()
        max_batch = self.batch_sizes[-1]
        with torch.inference_mode():
            self._signal = torch.zeros(
                max_batch * self.max_padded, dtype=torch.float32, device="cuda"
            )
            self._lengths = torch.zeros(max_batch, dtype=torch.int64, device="cuda")
        self._pool = torch.cuda.graph_pool_handle()
        torch.cuda.reset_peak_memory_stats()
        for batch, padded in _graph_shapes(self.batch_sizes, self.step, self.max_padded):
            self._capture(batch, padded)
        if self.model.encoder.pos_enc.pe.data_ptr() != self._pe_ptr:
            raise RuntimeError("encoder positional table was reallocated during capture")
        torch.cuda.synchronize()
        self.capture_seconds = time.monotonic() - started_at
        LOGGER.info(
            "Parakeet encoder graphs captured: "
            f"graphs={len(self.graphs)}, batch_sizes={self.batch_sizes}, "
            f"step_s={self.step / AUDIO_SAMPLE_RATE_HZ:g}, "
            f"max_padded_s={self.max_padded / AUDIO_SAMPLE_RATE_HZ:g}, "
            f"pos_enc_rows={encoder.pos_enc.pe.size(1)}, "
            f"pos_enc_dtype={encoder.pos_enc.pe.dtype}, "
            f"output_dtype={self._out.dtype}, "
            f"peak_allocated_gib={torch.cuda.max_memory_allocated() / 2**30:.2f}, "
            f"pos_table_s={self.pos_table_seconds:.2f}, "
            f"capture_s={self.capture_seconds:.1f}"
        )

    def _views(self, batch: int, padded: int):
        return self._signal[: batch * padded].view(batch, padded), self._lengths[:batch]

    def _capture(self, batch: int, padded: int):
        import torch

        signal, lengths = self._views(batch, padded)
        # The serving precision context: a no-op under PRECISION_MODE=full or float32,
        # the only modes allowed with graphs, so nothing is captured under autocast.
        with torch.inference_mode(), _autocast():
            signal.zero_()
            lengths.fill_(padded)
            # Eager dry run: output shape, and kernel/workspace warmup for capture.
            encoded, _ = self.model.forward(input_signal=signal, input_signal_length=lengths)
            shape, dtype = tuple(encoded.shape), encoded.dtype
            del encoded
            if self._out is None:
                # Sized by the first (largest) shape, outside the graph pool.
                self._out = torch.empty(math.prod(shape), dtype=dtype, device="cuda")
                self._out_len = torch.empty(self.batch_sizes[-1], dtype=torch.int64, device="cuda")
            if dtype != self._out.dtype or math.prod(shape) > self._out.numel():
                raise RuntimeError(
                    f"encoder output {shape} {dtype} does not fit the shared output buffer"
                )
            out = self._out[: math.prod(shape)].view(shape)
            out_len = self._out_len[:batch]
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self._pool):
                encoded, encoded_len = self.model.forward(
                    input_signal=signal, input_signal_length=lengths
                )
                out.copy_(encoded)
                out_len.copy_(encoded_len)
                del encoded, encoded_len
        self.graphs[(batch, padded)] = (graph, out, out_len)

    def replay_key(self, waveforms):
        """The captured shape this batch would replay, or None if it runs eagerly."""
        if self.disabled_reason is not None:
            return None
        key = self.key(len(waveforms), max(w.shape[0] for w in waveforms))
        if key is None or key not in self.graphs:
            return None
        if self.model.encoder.pos_enc.pe.data_ptr() != self._pe_ptr:
            self.disable(
                "encoder positional table was reallocated after capture (an input "
                "longer than ENCODER_POS_TABLE_SECONDS ran eagerly)"
            )
            return None
        return key

    def run(self, waveforms, staging=None):
        """Return (encoded, encoded_len) for the batch, or None to run it eagerly.

        With a PinnedStaging the input is copied from pinned memory without blocking
        the host; without one, from pageable memory as before.
        """
        key = self.replay_key(waveforms)
        if key is None:
            return None
        import torch

        batch, padded = key
        graph, out, out_len = self.graphs[key]
        signal, lengths = self._views(batch, padded)
        if staging is None:
            host_signal, host_lengths = _stack_waveforms(waveforms, padded, rows=batch)
            signal.copy_(torch.from_numpy(host_signal))
            lengths.copy_(torch.from_numpy(host_lengths))
        else:
            slot, host_signal, host_lengths = staging.stage(waveforms, batch, padded)
            signal.copy_(host_signal, non_blocking=True)
            lengths.copy_(host_lengths, non_blocking=True)
            staging.copied(slot)
        graph.replay()
        self.replays += 1
        count = len(waveforms)
        return out[:count].clone(), out_len[:count].clone()

    def disable(self, reason: str):
        if self.disabled_reason is None:
            self.disabled_reason = reason
            LOGGER.error(f"Parakeet encoder graphs disabled, running eager: {reason}")


class PinnedStaging:
    """Double-buffered pinned host input for PIPELINE_OVERLAP encoder replays.

    A copy from pageable memory holds the batch worker until it lands; from pinned
    memory it is asynchronous, so the worker can go back to forming the next batch.
    A slot is rewritten only after the copy that read it has finished (its event), so
    one batch can be staged while the previous batch's copy is still in flight.
    """

    def __init__(self, rows: int, samples: int, slots: int = 2):
        import torch

        self._signals = [
            torch.empty(rows * samples, dtype=torch.float32, pin_memory=True)
            for _ in range(slots)
        ]
        self._lengths = [
            torch.empty(rows, dtype=torch.int64, pin_memory=True) for _ in range(slots)
        ]
        self._copied = [None] * slots
        self._next = 0

    def stage(self, waveforms, rows: int, length: int):
        """Fill the next slot; returns (slot, (rows, length) signal, (rows,) lengths)."""
        slot = self._next
        self._next = (slot + 1) % len(self._signals)
        if self._copied[slot] is not None:
            event, self._copied[slot] = self._copied[slot], None
            # Cleared first: if this sync raises, the next batch staged in the slot
            # does not re-sync the same event (and fail again) after a recovered error.
            event.synchronize()
        if rows * length > self._signals[slot].numel() or rows > self._lengths[slot].numel():
            raise ValueError(f"batch {rows} x {length} does not fit the pinned staging buffer")
        signal = self._signals[slot][: rows * length].view(rows, length)
        lengths = self._lengths[slot][:rows]
        _fill_waveforms(signal.numpy(), lengths.numpy(), waveforms)
        return slot, signal, lengths

    def copied(self, slot: int):
        """Mark the slot's device copies as enqueued on the current stream."""
        import torch

        event = torch.cuda.Event()
        event.record()
        self._copied[slot] = event


class OverlapPipeline:
    """The decode stage of PIPELINE_OVERLAP: one thread, one decode at a time.

    submit() hands over one encoded batch and blocks while another is already waiting
    (queue depth 1), so the encoder runs at most one batch ahead of the decode in
    flight. Every batch submit() accepts gets exactly one on_done(result) call, with
    decode_fn's outputs or the exception that batch hit; a batch submit() refuses
    raises there and is never called back. drain() waits until every accepted batch
    has been delivered, then runs sync_fn (a device synchronize), so serial GPU work
    after it sees an idle GPU. exclusive() wraps such serial work.
    """

    _STOP = object()
    _POLL_SECONDS = 0.05

    def __init__(self, decode_fn, sync_fn, timeout_seconds: float):
        self._decode_fn = decode_fn
        self._sync_fn = sync_fn
        self._timeout_seconds = timeout_seconds
        self._queue = queue.Queue(maxsize=1)
        self._state = threading.Condition()
        self._pending = 0
        self._closed = False
        self._fatal = None
        self.delivered = 0
        self.drains = 0
        self._thread = threading.Thread(
            target=self._decode_loop, name="parakeet-decode", daemon=True
        )
        self._thread.start()

    def _refuse_if_unusable(self):
        if self._closed:
            raise RuntimeError("Parakeet decode pipeline is shut down")
        if self._fatal is not None:
            raise RuntimeError("Parakeet decode pipeline failed") from self._fatal

    def submit(self, handoff, on_done):
        with self._state:
            self._refuse_if_unusable()
            self._pending += 1
        deadline = time.monotonic() + self._timeout_seconds
        while True:
            try:
                self._queue.put((handoff, on_done), timeout=self._POLL_SECONDS)
                return
            except queue.Full:
                pass
            with self._state:
                expired = time.monotonic() > deadline
                if self._closed or self._fatal is not None or expired:
                    self._pending -= 1
                    self._state.notify_all()
                    self._refuse_if_unusable()
                    raise TimeoutError(
                        "Parakeet decode stage did not take the next batch within "
                        f"{self._timeout_seconds:g} seconds"
                    )

    def _decode_loop(self):
        while True:
            item = self._queue.get()
            if item is self._STOP:
                return
            self._deliver(*item)

    def _deliver(self, handoff, on_done, result=None):
        try:
            if result is None:
                try:
                    if self._fatal is not None:
                        raise RuntimeError("Parakeet decode pipeline failed") from self._fatal
                    result = self._decode_fn(handoff)
                except BaseException as exc:
                    result = exc
            on_done(result)
        except BaseException as exc:
            # on_done is the batch's own delivery; if it fails, stop accepting work.
            LOGGER.exception("Parakeet decode pipeline delivery failed")
            with self._state:
                self._fatal = exc
        finally:
            with self._state:
                self._pending -= 1
                self.delivered += 1
                self._state.notify_all()

    def drain(self):
        deadline = time.monotonic() + self._timeout_seconds
        with self._state:
            while self._pending:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"Parakeet decode pipeline still has {self._pending} batches "
                        f"after {self._timeout_seconds:g} seconds"
                    )
                self._state.wait(remaining)
            self.drains += 1
        self._sync_fn()

    @contextlib.contextmanager
    def exclusive(self):
        """Serial GPU work on the default stream: drain before it, and sync after it.

        PyTorch creates side streams non-blocking with respect to the default stream,
        so without the second sync the encode and decode streams could run ahead of
        what the serial work wrote, such as a rebuilt decoder's state tensors or the
        encoder graphs' static input.
        """
        self.drain()
        try:
            yield
        finally:
            self._sync_fn()

    def close(self):
        """Decode what was already handed over, stop the thread, fail anything left."""
        with self._state:
            if self._closed:
                return
            self._closed = True
        started_at = time.monotonic()
        LOGGER.info("Parakeet decode pipeline shutdown started")
        deadline = started_at + self._timeout_seconds
        while self._thread.is_alive() and time.monotonic() < deadline:
            try:
                self._queue.put(self._STOP, timeout=self._POLL_SECONDS)
                break
            except queue.Full:
                pass
        self._thread.join(timeout=max(0.0, deadline - time.monotonic()))
        stopped = not self._thread.is_alive()
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if item is not self._STOP:
                self._deliver(*item, result=RuntimeError("Parakeet decode pipeline is shut down"))
        if not stopped:
            LOGGER.error("Parakeet decode thread did not stop; a decode may still be running")
        LOGGER.info(
            "Parakeet decode pipeline shutdown finished: "
            f"stopped={stopped}, delivered={self.delivered}, "
            f"elapsed_s={time.monotonic() - started_at:.3f}"
        )


def _to_jsonable(obj):
    """Recursively convert numpy scalars/arrays in NeMo timestamp dicts."""
    import numpy as np

    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def _restore_eval_after_transcribe(model):
    """Put the model back in inference state after NeMo's transcribe().

    NeMo's ASR transcribe() (2.7.3 and 3.0.0) ends with encoder/decoder/joint
    .unfreeze(partial=True), and unfreeze() calls module.train(), so those modules
    stay in training mode, dropout on, for every later pass. transcribe() also
    restores the checkpoint's featurizer dither and pad_to. The direct path depends on
    eval mode and on the dither=0 / pad_to=0 that load() set, so restore all three.
    Returns the modules transcribe() had left in training mode.
    """
    left_training = [
        name
        for name in ("encoder", "decoder", "joint")
        if getattr(getattr(model, name, None), "training", False)
    ]
    model.eval()
    if DIRECT_FORWARD:
        featurizer = getattr(getattr(model, "preprocessor", None), "featurizer", None)
        if featurizer is not None:
            if hasattr(featurizer, "dither"):
                featurizer.dither = 0.0
            if hasattr(featurizer, "pad_to"):
                featurizer.pad_to = 0
    if left_training and not _TRANSCRIBE_MODE_LOGGED:
        _TRANSCRIBE_MODE_LOGGED.append(True)
        LOGGER.info(
            f"NeMo transcribe() left these modules in training mode: {left_training}; "
            "restored eval mode"
        )
    return left_training


class Model:
    def __init__(self, **kwargs):
        self._model = None
        self._jobs = queue.Queue()
        self._deferred_jobs = collections.deque()
        # predict() calls between entry and enqueue (BATCH_WINDOW_EARLY_EXIT).
        self._admitting = 0
        self._admitting_lock = threading.Lock()
        self._http = None
        self._graphs = None
        self._long_encoder = None
        # Load-time cfg.decoding and the decoding object the direct path serves with
        # (see _ensure_serving_decoding); None until load() snapshots them.
        self._decoding_cfg = None
        self._serving_decoding = None
        self._parity = {"batches": 0, "clips": 0, "identical": 0, "word_edits": 0, "words": 0}
        # PIPELINE_OVERLAP state, set by _start_pipeline() at the end of load().
        self._pipeline = None
        self._encode_stream = self._decode_stream = None
        self._staging = None
        self._timing_origin = None
        self._worker = None
        self._fatal_error = None
        # The last RECENT_BATCH_LOG_SIZE batches run, logged when a batch fails with a
        # CUDA error. Appended by the batch worker, read (as a copy) by either thread.
        self._recent_batches = collections.deque(maxlen=RECENT_BATCH_LOG_SIZE)
        self._batch_seq = 0
        self.recovered_cuda_errors = 0

    def is_healthy(self) -> bool:
        """Truss health hook: false after a fatal CUDA error (the process then exits
        so the replica restarts) or if the GPU batch worker thread died."""
        if self._fatal_error is not None:
            LOGGER.error(f"Parakeet health check failed: fatal CUDA error: {self._fatal_error}")
            return False
        if self._worker is not None and not self._worker.is_alive():
            LOGGER.error("Parakeet health check failed: GPU batch worker exited")
            return False
        return True

    def _exit_process(self):  # replaced in tests
        os._exit(FATAL_EXIT_CODE)

    def _on_fatal(self, exc):
        """Turn unhealthy once and schedule the process exit (the replica restarts)."""
        if self._fatal_error is not None:
            return
        self._fatal_error = exc
        first_line = str(exc).splitlines()[0] if str(exc) else ""
        LOGGER.critical(
            "Parakeet fatal CUDA error, unhealthy; exiting in "
            f"{FATAL_EXIT_DELAY_SECONDS:g} s so the replica restarts: "
            f"{type(exc).__name__}: {first_line}"
        )
        timer = threading.Timer(FATAL_EXIT_DELAY_SECONDS, self._exit_process)
        timer.daemon = True
        timer.start()

    def _cuda_health_probe(self):
        """Synchronize the device, then launch one kernel and read its result back
        (the same check as stt/orukeet/batch's _cuda_context_usable), which also
        catches a context that can synchronize but cannot launch. Return the
        exception it raises, or None."""
        try:
            import torch

            torch.cuda.synchronize()
            probe = torch.ones(1, device="cuda")
            value = float((probe + 1).item())
        except Exception as exc:  # noqa: BLE001 -- any failure means the probe failed
            return exc
        if value != 2.0:
            return RuntimeError(f"CUDA health probe kernel returned {value}, expected 2.0")
        return None

    def _on_cuda_error(self, exc):
        """After any CUDA error, probe the device; fail fast only if the probe errors."""
        probe_error = self._cuda_health_probe()
        if probe_error is not None:
            LOGGER.error(
                "Parakeet CUDA health probe failed after a CUDA error: "
                f"{type(probe_error).__name__}: {probe_error}"
            )
            self._on_fatal(probe_error)
            return
        self.recovered_cuda_errors += 1
        first_line = str(exc).splitlines()[0] if str(exc) else ""
        LOGGER.warning(
            "Parakeet CUDA error failed one batch; CUDA health probe passed, replica "
            f"stays up (recovered errors so far: {self.recovered_cuda_errors}): "
            f"{type(exc).__name__}: {first_line}"
        )

    def _record_batch(self, jobs, waveforms, overlapped: bool):
        """Add a batch to the recent-batch ring buffer (batch worker thread).
        Diagnostics only: a failure here is logged and never fails the batch."""
        self._batch_seq += 1
        try:
            graph_key = None
            key_fn = getattr(self._graphs, "key", None)
            if key_fn is not None:
                graph_key = key_fn(len(waveforms), max(w.shape[0] for w in waveforms))
            record = {
                "seq": self._batch_seq,
                "rows": len(jobs),
                "audio_s": [
                    round(float(job.get("duration_seconds", w.shape[0] / AUDIO_SAMPLE_RATE_HZ)), 2)
                    for job, w in zip(jobs, waveforms)
                ],
                "path": "graph+overlap" if overlapped else "serial",
                "graph_key": graph_key,
                "timestamps": bool(jobs[0].get("timestamps")),
            }
            self._recent_batches.append(record)
        except Exception:  # noqa: BLE001
            LOGGER.exception("Parakeet recent-batch record failed")
        return self._batch_seq

    def load(self):
        _remove_stale_audio_tmp_dirs()
        import httpx
        import nemo
        import nemo.collections.asr as nemo_asr
        import torch

        load_started_at = time.monotonic()
        LOGGER.info(f"Restoring NeMo checkpoint: {NEMO_CHECKPOINT}")
        self._model = nemo_asr.models.ASRModel.restore_from(
            NEMO_CHECKPOINT, map_location=torch.device("cuda")
        )
        self._model.eval()
        if PRECISION_MODE == "full":
            self._cast_full_precision(self._model)
        if not ENCODER_CUDNN:
            # Set once, before any GPU pass: all GPU work runs on one thread
            # (load(), then the batch worker), and warmup captures the decoder's
            # CUDA graph under the same setting that serves.
            torch.backends.cudnn.enabled = False
        LOGGER.info(
            f"NeMo checkpoint restore succeeded: checkpoint={NEMO_CHECKPOINT}, "
            f"nemo_version={getattr(nemo, '__version__', 'unknown')}, "
            f"torch_version={torch.__version__}, torch_cuda={torch.version.cuda}, "
            f"cudnn_version={torch.backends.cudnn.version()}, "
            f"model_class={type(self._model).__name__}, "
            f"encoder_class={type(getattr(self._model, 'encoder', None)).__name__}, "
            f"decoder_class={type(getattr(self._model, 'decoder', None)).__name__}"
        )
        if DIRECT_FORWARD:
            # Match TranscriptionMixin._transcribe_on_begin() once at startup.
            # The direct path intentionally bypasses that per-call setup.
            preprocessor = getattr(self._model, "preprocessor", None)
            featurizer = getattr(preprocessor, "featurizer", None)
            if featurizer is not None:
                if hasattr(featurizer, "dither"):
                    featurizer.dither = 0.0
                if hasattr(featurizer, "pad_to"):
                    featurizer.pad_to = 0
        self._http = _refuse_cookies(
            httpx.Client(timeout=60, follow_redirects=False, transport=_public_only_transport())
        )
        # ZDR: httpx logs every request URL (signed query included) at INFO.
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpcore").setLevel(logging.WARNING)

        LOGGER.info(
            f"Parakeet runtime config: direct_forward={DIRECT_FORWARD}, "
            f"max_batch_size={MAX_BATCH_SIZE}, "
            f"batch_window_ms={BATCH_WINDOW_SECONDS * 1000:g}, "
            f"batch_buckets_seconds={BATCH_BUCKET_SECONDS or 'disabled'}, "
            f"batch_length_bucketing={BATCH_LENGTH_BUCKETING}, "
            f"batch_bucket_lookahead={BATCH_BUCKET_LOOKAHEAD}, "
            f"batch_min_padding_efficiency={BATCH_MIN_PADDING_EFFICIENCY:g}, "
            f"batch_window_early_exit={BATCH_WINDOW_EARLY_EXIT}, "
            f"precision_mode={PRECISION_MODE}, inference_dtype={INFERENCE_DTYPE}, "
            f"encoder_cudnn={ENCODER_CUDNN} "
            f"(torch.backends.cudnn.enabled={torch.backends.cudnn.enabled}), "
            f"startup_transcript_check={STARTUP_TRANSCRIPT_CHECK}, "
            f"timing_log_batches={TIMING_LOG_BATCHES}, "
            f"encoder_cuda_graphs={ENCODER_CUDA_GRAPHS}, "
            f"encoder_graph_batch_sizes={ENCODER_GRAPH_BATCH_SIZES}, "
            f"encoder_graph_max_seconds={ENCODER_GRAPH_MAX_SECONDS:g}, "
            f"encoder_graph_step_seconds={ENCODER_GRAPH_STEP_SECONDS:g}, "
            f"encoder_pos_table_seconds={ENCODER_POS_TABLE_SECONDS:g}, "
            f"graph_parity_batches={GRAPH_PARITY_BATCHES}, "
            f"pipeline_overlap={PIPELINE_OVERLAP}"
        )
        self._log_decoder_graph_mode("load", enforce=False)
        self._check_eager_decoder_hook()
        if ENCODER_CUDA_GRAPHS:
            # After the PRECISION_MODE cast, the cuDNN setting and the featurizer's
            # dither/pad_to, so graphs record exactly the serving computation, and
            # before warmup captures the TDT decoder's full graph: on RTX PRO 6000 a
            # CUDA graph captured after NeMo's full-graph decoder has made that
            # decoder graph fault with "illegal memory access" (stt/orukeet/batch).
            # Any capture failure raises and fails the replica.
            self._capture_encoder_graphs()
        # NeMo's transcribe(timestamps=True), run by the startup mode check below and
        # by every timestamps request, flips cfg.decoding.compute_timestamps and
        # rebuilds the decoding object, dropping the decoder CUDA graph warmup
        # captured. Snapshot the decoding setup so _restore_decoding() can rebuild
        # it and warm it again.
        if LONG_AUDIO_LOCAL_ATTENTION_SECONDS > 0:
            self._build_long_encoder()
        if not DECODER_CUDA_GRAPHS:
            from omegaconf import open_dict

            decoding_cfg = copy.deepcopy(self._model.cfg.decoding)
            with open_dict(decoding_cfg):
                decoding_cfg.greedy.use_cuda_graph_decoder = False
            self._model.change_decoding_strategy(decoding_cfg, verbose=False)
            LOGGER.info("Parakeet TDT decoder CUDA graphs off (DECODER_CUDA_GRAPHS=false)")
        self._decoding_cfg = copy.deepcopy(self._model.cfg.decoding)
        self._serving_decoding = self._model.decoding
        self._warmup()
        self._log_decoder_graph_mode("warmup", enforce=REQUIRE_FULL_CUDA_GRAPH)
        if STARTUP_MODE_CHECK:
            self._check_transcribe_mode(self._model)
            self._log_decoder_graph_mode("after_transcribe", enforce=False)
        if self._model.decoding is not self._serving_decoding:
            self._restore_decoding("rewarm_after_transcribe")
        check_waveform = None
        if STARTUP_TRANSCRIPT_CHECK or PIPELINE_OVERLAP:
            check_waveform = self._decode_waveform(
                self._decode_audio_input({"audio_url": STARTUP_CHECK_AUDIO_URL})
            )
        if STARTUP_TRANSCRIPT_CHECK:
            self._check_startup_transcript(check_waveform)
        if PIPELINE_OVERLAP:
            self._start_pipeline()
        try:
            if PIPELINE_OVERLAP:
                self._check_pipeline_parity(check_waveform)
            self._assert_eval_mode("startup")
        except BaseException:
            self.shutdown()
            raise
        if FREEZE_GC_AFTER_WARMUP:
            gc.collect()
            gc.freeze()
            LOGGER.info("Python GC startup state frozen")

        free_bytes, total_bytes = torch.cuda.mem_get_info()
        graphs = self._graphs
        LOGGER.info(
            "Parakeet startup complete: "
            f"total_s={time.monotonic() - load_started_at:.1f}, "
            f"pipeline_overlap={PIPELINE_OVERLAP}, "
            f"encoder_graphs={len(graphs.graphs) if graphs else 0}, "
            f"encoder_graph_capture_s={graphs.capture_seconds if graphs else 0:.1f}, "
            f"positional_table_s={graphs.pos_table_seconds if graphs else 0:.2f}, "
            f"torch_reserved_gib={torch.cuda.memory_reserved() / 2**30:.2f}, "
            f"gpu_used_gib={(total_bytes - free_bytes) / 2**30:.2f} of {total_bytes / 2**30:.2f}"
        )
        _TIMING_STATE["serving"] = True
        self._worker = threading.Thread(target=self._batch_worker, daemon=True)
        self._worker.start()

    def _capture_encoder_graphs(self):
        sizes = _graph_batch_sizes(ENCODER_GRAPH_BATCH_SIZES, MAX_BATCH_SIZE)
        if MAX_BATCH_SIZE > sizes[-1]:
            LOGGER.warning(
                f"MAX_BATCH_SIZE={MAX_BATCH_SIZE} exceeds the largest encoder graph "
                f"({sizes[-1]}); larger batches run eagerly"
            )
        self._graphs = EncoderGraphs(
            self._model,
            sizes,
            round(ENCODER_GRAPH_STEP_SECONDS * AUDIO_SAMPLE_RATE_HZ),
            round(ENCODER_GRAPH_MAX_SECONDS * AUDIO_SAMPLE_RATE_HZ),
        )
        self._graphs.capture_all(round(ENCODER_POS_TABLE_SECONDS * AUDIO_SAMPLE_RATE_HZ))

    @staticmethod
    def _cast_full_precision(model):
        """Cast encoder, decoder and joint to INFERENCE_DTYPE once (PRECISION_MODE=full).

        The preprocessor has no parameters; its float32 filterbank and window stay
        float32 and it still computes from the float32 waveform. Only its output
        dtype changes: NeMo's AudioPreprocessor casts its output to the dtype of
        `dtype_sentinel_tensor`, which is what model.to(dtype) would change too.
        Any failure here fails load(); there is no fallback to autocast.
        """
        import torch

        if INFERENCE_DTYPE == "float32":
            LOGGER.info("Parakeet full precision: float32, nothing to cast")
            return
        dtype = getattr(torch, INFERENCE_DTYPE)
        preprocessor = model.preprocessor
        sentinel = getattr(preprocessor, "dtype_sentinel_tensor", None)
        if sentinel is None:
            raise RuntimeError(
                "PRECISION_MODE=full: preprocessor has no dtype_sentinel_tensor; "
                "cannot set its output dtype"
            )
        for module_name in ("encoder", "decoder", "joint"):
            module = getattr(model, module_name, None)
            if module is None:
                raise RuntimeError(f"PRECISION_MODE=full: model has no {module_name}")
            module.to(dtype)
        preprocessor.dtype_sentinel_tensor = torch.tensor(
            (), dtype=dtype, device=sentinel.device
        )
        by_dtype = collections.Counter()
        for module_name in ("preprocessor", "encoder", "decoder", "joint"):
            module = getattr(model, module_name)
            for tensor in list(module.parameters()) + list(module.buffers()):
                if tensor.is_floating_point():
                    dtype_name = str(tensor.dtype).replace("torch.", "")
                    by_dtype[f"{module_name}:{dtype_name}"] += tensor.numel()
        stray = [
            key
            for key in by_dtype
            if not key.startswith("preprocessor:") and not key.endswith(INFERENCE_DTYPE)
        ]
        if stray:
            raise RuntimeError(
                f"PRECISION_MODE=full: tensors left outside {INFERENCE_DTYPE}: {stray}"
            )
        LOGGER.info(
            f"Parakeet full precision ready: dtype={INFERENCE_DTYPE}, autocast=off, "
            "preprocessor computes float32 and outputs "
            f"{preprocessor.dtype_sentinel_tensor.dtype}, "
            "float_elements_by_module_dtype="
            + ", ".join(f"{key}={value}" for key, value in sorted(by_dtype.items()))
        )

    def _assert_eval_mode(self, phase: str):
        training = _modules_in_training_mode(self._model)
        if training:
            raise RuntimeError(
                f"Parakeet {phase} check: {len(training)} modules in training mode, "
                f"e.g. {training[:5]}"
            )
        LOGGER.info(f"Parakeet {phase} check passed: no module in training mode")

    def _restore_decoding(self, phase: str, *, decoder_only: bool = False):
        """Rebuild the load-time decoding setup after transcribe() replaced it.

        The rebuilt object decodes with the load-time config (compute_timestamps as
        in the checkpoint), and warmup runs again so its decoder CUDA graph is
        captured, and REQUIRE_FULL_CUDA_GRAPH checked, before it serves. Rebuilt
        rather than putting the old object back: on T4 / NeMo 2.7.3 the old
        object's CUDA-graph TDT decoder hit an illegal memory access on the next
        batch (#873 CI, deployment qe9jg55).
        """
        started_at = time.monotonic()
        LOGGER.info(f"Parakeet decoding restore started: phase={phase}")
        self._model.change_decoding_strategy(
            copy.deepcopy(self._decoding_cfg), verbose=False
        )
        # Set before warmup, whose direct-path passes must not restore again.
        self._serving_decoding = self._model.decoding
        try:
            self._warmup(decoder_only=decoder_only)
            self._log_decoder_graph_mode(phase, enforce=REQUIRE_FULL_CUDA_GRAPH)
        except Exception:
            # Unverified: the next direct-path batch rebuilds and checks again.
            self._serving_decoding = None
            raise
        LOGGER.info(
            f"Parakeet decoding restore finished: phase={phase}, compute_timestamps="
            f"{self._model.cfg.decoding.get('compute_timestamps')}, "
            f"elapsed_s={time.monotonic() - started_at:.3f}"
        )

    def _ensure_serving_decoding(self):
        """Restore the warmed load-time decoding before a direct-path batch.

        A timestamps batch (NeMo transcribe(timestamps=True)) leaves a fresh
        compute_timestamps=True decoding object on the model. Restoring here, on the
        batch worker thread that runs all GPU work, rather than after every
        timestamps batch, means a run of timestamps batches rebuilds nothing, and
        no direct-path batch can run on a half-restored model.
        """
        if (
            self._decoding_cfg is not None
            and self._model.decoding is not self._serving_decoding
        ):
            self._restore_decoding("rewarm_after_timestamps", decoder_only=True)

    def predict(self, request: dict) -> dict:
        # Wrap predict so tracebacks reach the deployment logs.
        try:
            return self._predict_impl(request)
        except Exception:
            LOGGER.exception("Parakeet prediction failed")
            raise

    def _predict_impl(self, request: dict) -> dict:
        if self._fatal_error is not None:
            raise RuntimeError(
                "Parakeet replica hit a fatal CUDA error and is restarting"
            ) from self._fatal_error
        request_started_at = time.monotonic()
        preprocessing_started_at = request_started_at
        with self._admitting_lock:
            self._admitting += 1
        admitting = True
        try:
            try:
                audio_bytes = self._decode_audio_input(request)
                with_timestamps = FORCE_TIMESTAMPS or bool(request.get("timestamps", False))
                waveform = self._decode_waveform(audio_bytes)
                duration_seconds = waveform.shape[0] / AUDIO_SAMPLE_RATE_HZ
                job = {
                    "waveform": waveform,
                    "duration_seconds": duration_seconds,
                    "bucket": self._duration_bucket(duration_seconds),
                    "timestamps": with_timestamps,
                    "done": threading.Event(),
                }
            finally:
                PARAKEET_METRICS.observe_latency(
                    "preprocessing", time.monotonic() - preprocessing_started_at
                )

            job["enqueued_at"] = time.monotonic()
            PARAKEET_METRICS.queue_depth.inc()
            self._jobs.put(job)
            # After put(): see _nothing_incoming for why the order matters.
            self._leave_admission()
            admitting = False
            if not job["done"].wait(timeout=PREDICT_TIMEOUT_SECONDS):
                raise TimeoutError(
                    "Parakeet batch worker did not finish within "
                    f"{PREDICT_TIMEOUT_SECONDS:g} seconds"
                )

            postprocessing_started_at = job["inference_finished_at"]
            try:
                if "error" in job:
                    raise job["error"]

                hypothesis = job["output"]
                result = {"transcript": hypothesis.text, "text": hypothesis.text}
                if with_timestamps:
                    stamps = hypothesis.timestamp or {}
                    result["timestamps"] = _to_jsonable(
                        {
                            "word": stamps.get("word", []),
                            "segment": stamps.get("segment", []),
                        }
                    )
                return result
            finally:
                # Includes the worker-to-handler handoff as well as response shaping.
                PARAKEET_METRICS.observe_latency(
                    "postprocessing", time.monotonic() - postprocessing_started_at
                )
        finally:
            if admitting:
                self._leave_admission()
            PARAKEET_METRICS.observe_latency(
                "total", time.monotonic() - request_started_at
            )

    def _leave_admission(self):
        with self._admitting_lock:
            if self._admitting < 1:
                raise RuntimeError("Parakeet admission count went negative")
            self._admitting -= 1

    def _nothing_incoming(self) -> bool:
        """BATCH_WINDOW_EARLY_EXIT: True when no clip already in the pod can join
        the batch being formed. Reads the admission count before the queue: a
        predict() call enqueues before it leaves admission, so a zero count read
        first means every admitted clip is already visible in the queue."""
        if not BATCH_WINDOW_EARLY_EXIT:
            return False
        with self._admitting_lock:
            admitting = self._admitting
        return admitting == 0 and self._jobs.empty()

    def _batch_worker(self):
        """Run all GPU work on one thread and opportunistically microbatch."""
        while True:
            first = self._next_job()
            if BATCH_LENGTH_BUCKETING:
                jobs = self._length_bucketed_batch(first)
            else:
                jobs = self._arrival_order_batch(first)
            self._run_jobs(jobs)

    def _arrival_order_batch(self, first):
        """Fill a batch in arrival order with clips from the first clip's bucket."""
        jobs = [first]
        deadline = time.monotonic() + BATCH_WINDOW_SECONDS

        # First scan jobs deferred by earlier, incompatible batches. This
        # keeps the queue work-conserving without mixing very different
        # audio lengths (which would pad every item to the longest clip).
        for _ in range(len(self._deferred_jobs)):
            if len(jobs) >= MAX_BATCH_SIZE:
                break
            candidate = self._deferred_jobs.popleft()
            if self._jobs_compatible(first, candidate):
                jobs.append(self._select_job(candidate))
            else:
                self._deferred_jobs.append(candidate)

        while len(jobs) < MAX_BATCH_SIZE:
            timeout = deadline - time.monotonic()
            if timeout <= 0 or self._nothing_incoming():
                break
            try:
                candidate = self._jobs.get(timeout=timeout)
            except queue.Empty:
                break
            if self._jobs_compatible(first, candidate):
                jobs.append(self._select_job(candidate))
            else:
                self._deferred_jobs.append(candidate)
        return jobs

    def _length_bucketed_batch(self, first):
        """Build a batch from the oldest clip and the pending clips closest in length.

        Runs on the worker thread, which alone touches _deferred_jobs; here that
        deque is the pending pool, in arrival order. Within the batch window it pulls
        queued clips into the pool until the pool could fill a batch or holds
        BATCH_BUCKET_LOOKAHEAD clips, then takes whatever is already queued, up to
        the lookahead, without waiting. Clips not chosen stay pending, in order.
        With BATCH_WINDOW_EARLY_EXIT it also stops waiting once nothing is incoming.
        """
        deadline = time.monotonic() + BATCH_WINDOW_SECONDS
        pending = self._deferred_jobs
        compatible = sum(self._length_compatible(first, job) for job in pending)
        while len(pending) + 1 < BATCH_BUCKET_LOOKAHEAD:
            timeout = deadline - time.monotonic()
            try:
                if (
                    compatible + 1 < MAX_BATCH_SIZE
                    and timeout > 0
                    and not self._nothing_incoming()
                ):
                    candidate = self._jobs.get(timeout=timeout)
                else:
                    candidate = self._jobs.get_nowait()
            except queue.Empty:
                break
            pending.append(candidate)
            compatible += self._length_compatible(first, candidate)

        candidates = [job for job in pending if self._length_compatible(first, job)]
        chosen = [
            candidates[index - 1]
            for index in _closest_length_batch(
                [first["duration_seconds"]]
                + [job["duration_seconds"] for job in candidates],
                self._length_batch_cap,
                BATCH_MIN_PADDING_EFFICIENCY,
            )[1:]
        ]
        chosen_ids = {id(job) for job in chosen}
        self._deferred_jobs = collections.deque(
            job for job in pending if id(job) not in chosen_ids
        )
        return [first] + [self._select_job(job) for job in chosen]

    def _run_jobs(self, jobs):
        """Run one formed batch and wake every request in it, whatever happens.

        With PIPELINE_OVERLAP an eligible batch is encoded here and handed to the
        decode thread, which wakes its requests; any other batch drains the pipeline
        and runs serially on this thread.
        """
        first = jobs[0]
        inference_started_at = time.monotonic()
        for job in jobs:
            PARAKEET_METRICS.observe_latency(
                "batching", inference_started_at - job["selected_at"]
            )
        PARAKEET_METRICS.batch_size.observe(len(jobs))
        waveforms = [job["waveform"] for job in jobs]
        overlapped = self._pipeline is not None and self._overlap_eligible(first, waveforms)
        seq = self._record_batch(jobs, waveforms, overlapped)
        for job in jobs:
            job["batch_seq"] = seq
        if overlapped:
            self._submit_overlapped(jobs, waveforms, inference_started_at)
            return
        result = RuntimeError("Parakeet batch was interrupted")
        try:
            # Timestamps transcribe(), decoding rebuilds, eager encoder batches and
            # graph parity reruns run on the default stream, alone.
            serial = (
                self._pipeline.exclusive()
                if self._pipeline is not None
                else contextlib.nullcontext()
            )
            with serial:
                result = self._infer_waveforms(
                    waveforms, with_timestamps=first["timestamps"]
                )
        except Exception as exc:
            result = exc
        finally:
            self._finish_jobs(jobs, inference_started_at, result)

    def _finish_jobs(self, jobs, inference_started_at, result):
        """Give each request its output, or the batch's exception, and wake it.
        A CUDA error logs the recent batches, then fails fast if the device health
        probe fails (see _on_cuda_error)."""
        try:
            if isinstance(result, BaseException):
                error = result
                if _is_cuda_error(result):
                    LOGGER.error(
                        "Parakeet failed batch (CUDA error): seq=%s, rows=%d, "
                        "row_audio_s=%s; recent batches, oldest first: %s",
                        jobs[0].get("batch_seq") if jobs else None,
                        len(jobs),
                        [round(float(job["duration_seconds"]), 2) for job in jobs],
                        list(self._recent_batches),
                        exc_info=result,
                    )
                    self._on_cuda_error(result)
            elif not isinstance(result, (list, tuple)) or len(result) != len(jobs):
                count = len(result) if isinstance(result, (list, tuple)) else type(result).__name__
                error = RuntimeError(f"NeMo returned {count} outputs for {len(jobs)} inputs")
            else:
                error = None
                for job, output in zip(jobs, result):
                    job["output"] = output
            if error is not None:
                for job in jobs:
                    job["error"] = error
        finally:
            inference_finished_at = time.monotonic()
            inference_latency = inference_finished_at - inference_started_at
            for job in jobs:
                job["inference_finished_at"] = inference_finished_at
                PARAKEET_METRICS.observe_latency("inference", inference_latency)
                job["done"].set()

    def _graph_parity_due(self) -> bool:
        return _TIMING_STATE["serving"] and self._parity["batches"] < GRAPH_PARITY_BATCHES

    def _overlap_eligible(self, first, waveforms) -> bool:
        """PIPELINE_OVERLAP: True when the batch can be encoded while the previous
        batch decodes: a direct-path batch on the warmed serving decoding whose
        encoder graph is captured, and no parity rerun due."""
        return (
            not first["timestamps"]
            and self._model.decoding is self._serving_decoding
            and not self._graph_parity_due()
            and self._graphs.replay_key(waveforms) is not None
        )

    def _submit_overlapped(self, jobs, waveforms, inference_started_at):
        try:
            handoff = self._overlap_encode(waveforms)
            self._pipeline.submit(
                handoff,
                lambda result: self._finish_jobs(jobs, inference_started_at, result),
            )
        except Exception as exc:
            # Encode failed or submit refused the batch: it will not be called back.
            self._finish_jobs(jobs, inference_started_at, exc)

    def _overlap_encode(self, waveforms):
        """Encode stage, on the batch worker: stage the input in pinned memory and
        replay the encoder graph on the encode stream, then record the event the
        decode stream waits for. Returns the handoff for _overlap_decode."""
        import torch

        timed = _TIMING_STATE["serving"] and _TIMING_STATE["batches"] < TIMING_LOG_BATCHES
        if timed:
            _TIMING_STATE["batches"] += 1
        stream = self._encode_stream
        with torch.inference_mode(), _autocast(), torch.cuda.stream(stream):
            encode_started = None
            if timed:
                encode_started = torch.cuda.Event(enable_timing=True)
                encode_started.record(stream)
            graphed = self._graphs.run(waveforms, staging=self._staging)
            if graphed is None:
                raise RuntimeError("encoder graph for an overlapped batch did not replay")
            encoded, encoded_length = graphed
            ready = torch.cuda.Event(enable_timing=timed)
            ready.record(stream)
        if _TIMING_STATE["serving"]:
            PARAKEET_METRICS.encoder_batches["graph"].inc()
        return {
            "waveforms": waveforms,
            "encoded": encoded,
            "encoded_length": encoded_length,
            "ready": ready,
            "encode_started": encode_started,
            "submitted_at": time.monotonic(),
        }

    def _overlap_decode(self, handoff):
        """Decode stage, on the decode thread: wait for the batch's encoder event on
        the decode stream, then run the same TDT decode as the serial path."""
        import torch

        stream = self._decode_stream
        timed = handoff["encode_started"] is not None
        with torch.inference_mode(), _autocast(), torch.cuda.stream(stream):
            stream.wait_event(handoff["ready"])
            encoded, encoded_length = handoff["encoded"], handoff["encoded_length"]
            # Allocated on the encode stream and released after this decode: without
            # this, the allocator could hand the memory back to the encode stream
            # while this stream's kernels are still reading it.
            encoded.record_stream(stream)
            encoded_length.record_stream(stream)
            handoff_wait_ms = (time.monotonic() - handoff["submitted_at"]) * 1000
            if timed:
                decode_started = torch.cuda.Event(enable_timing=True)
                decode_started.record(stream)
            hypotheses = self._model.decoding.rnnt_decoder_predictions_tensor(
                encoder_output=encoded,
                encoded_lengths=encoded_length,
                return_hypotheses=True,
            )
            if timed:
                decode_finished = torch.cuda.Event(enable_timing=True)
                decode_finished.record(stream)
                decode_finished.synchronize()
                origin = self._timing_origin
                LOGGER.info(
                    "Parakeet batch timing: "
                    + _batch_timing_fields(handoff["waveforms"], "graph", encoded.shape[-1])
                    + ", "
                    f"encoder_ms={handoff['encode_started'].elapsed_time(handoff['ready']):.1f}, "
                    f"decoder_ms={decode_started.elapsed_time(decode_finished):.1f}, "
                    "pipeline=overlap, "
                    # Stage starts on one GPU timeline (ms since the pipeline started).
                    f"encoder_start_ms={origin.elapsed_time(handoff['encode_started']):.1f}, "
                    f"decoder_start_ms={origin.elapsed_time(decode_started):.1f}, "
                    f"handoff_wait_ms={handoff_wait_ms:.1f}"
                )
        return hypotheses

    def _start_pipeline(self):
        """PIPELINE_OVERLAP: create the encode and decode streams, the pinned input
        staging and the decode thread. Runs after every serial startup pass."""
        import torch

        started_at = time.monotonic()
        LOGGER.info("Parakeet decode pipeline start")
        if self._graphs is None:
            raise RuntimeError("PIPELINE_OVERLAP needs captured encoder graphs")
        torch.cuda.synchronize()
        self._encode_stream = torch.cuda.Stream()
        self._decode_stream = torch.cuda.Stream()
        self._staging = PinnedStaging(self._graphs.batch_sizes[-1], self._graphs.max_padded)
        self._timing_origin = torch.cuda.Event(enable_timing=True)
        self._timing_origin.record()
        self._pipeline = OverlapPipeline(
            self._overlap_decode, torch.cuda.synchronize, PREDICT_TIMEOUT_SECONDS
        )
        LOGGER.info(
            "Parakeet decode pipeline started: "
            f"staging_rows={self._graphs.batch_sizes[-1]}, "
            f"staging_s={self._graphs.max_padded / AUDIO_SAMPLE_RATE_HZ:g}, "
            f"elapsed_s={time.monotonic() - started_at:.3f}"
        )

    def _check_pipeline_parity(self, waveform):
        """PIPELINE_OVERLAP startup check: decode one multi-clip batch serially and
        twice through the pipeline, back to back so the second encode overlaps the
        first decode, and fail startup unless every transcript is identical."""
        started_at = time.monotonic()
        LOGGER.info("Parakeet pipeline parity check start")
        samples = waveform.shape[0]
        batch = [
            waveform,
            waveform[: samples * 2 // 3],
            waveform[samples // 3 :],
            waveform[: samples // 2],
        ]
        if self._graphs.replay_key(batch) is None:
            raise RuntimeError(
                "pipeline parity check: the check batch has no captured encoder graph "
                f"({self._graphs.disabled_reason or 'shape outside the captured range'})"
            )
        with self._pipeline.exclusive():
            serial = [
                _hypothesis_text(h)
                for h in self._infer_waveforms(batch, with_timestamps=False)
            ]
        results = [None, None]

        def deliver(index):
            def on_done(result):
                results[index] = result

            return on_done

        for index in range(len(results)):
            self._pipeline.submit(self._overlap_encode(batch), deliver(index))
        self._pipeline.drain()
        for index, result in enumerate(results):
            if isinstance(result, BaseException):
                raise RuntimeError(
                    f"pipeline parity check: overlapped pass {index} failed"
                ) from result
            overlapped = [_hypothesis_text(h) for h in result]
            if overlapped != serial:
                differing = sum(a != b for a, b in zip(serial, overlapped))
                raise RuntimeError(
                    f"pipeline parity check failed: overlapped pass {index} changed "
                    f"{differing} of {len(serial)} transcripts; serial={serial!r}, "
                    f"overlapped={overlapped!r}"
                )
        LOGGER.info(
            "Parakeet pipeline parity check passed: "
            f"clips={len(batch)}, overlapped_passes={len(results)}, identical=True, "
            f"elapsed_s={time.monotonic() - started_at:.2f}"
        )

    def shutdown(self):
        """Stop the PIPELINE_OVERLAP decode thread. Batches already handed over are
        decoded; later overlapped batches fail instead of running."""
        if self._pipeline is not None:
            self._pipeline.close()

    def _next_job(self):
        if self._deferred_jobs:
            return self._select_job(self._deferred_jobs.popleft())
        return self._select_job(self._jobs.get())

    @staticmethod
    def _select_job(job):
        job["selected_at"] = time.monotonic()
        PARAKEET_METRICS.queue_depth.dec()
        PARAKEET_METRICS.observe_latency(
            "queueing", job["selected_at"] - job["enqueued_at"]
        )
        return job

    @staticmethod
    def _length_batch_cap(longest_seconds: float) -> int:
        # Short clips may fill MAX_BATCH_SIZE, as in the coarse-bucket batcher;
        # long ones are capped by LONG_AUDIO_BATCH_SECONDS when it is set.
        return _long_audio_batch_cap(longest_seconds)

    @staticmethod
    def _length_compatible(first, candidate) -> bool:
        # Length bucketing ignores the coarse buckets but keeps timestamp requests
        # (NeMo transcribe()) out of direct-path batches and vice versa.
        return first["timestamps"] is candidate["timestamps"]

    @staticmethod
    def _jobs_compatible(first, candidate) -> bool:
        return (
            first["timestamps"] is candidate["timestamps"]
            and first["bucket"] == candidate["bucket"]
        )

    @staticmethod
    def _duration_bucket(duration_seconds: float):
        for boundary in BATCH_BUCKET_SECONDS:
            if duration_seconds <= boundary:
                return boundary
        if not BATCH_BUCKET_SECONDS:
            return float("inf")

        # Continue geometrically beyond the configured short-audio buckets so
        # an occasional long recording is not paired with every other outlier.
        boundary = BATCH_BUCKET_SECONDS[-1]
        while duration_seconds > boundary:
            boundary *= 2
        return boundary

    def _infer_waveforms(self, waveforms, *, with_timestamps: bool):
        import torch

        direct = DIRECT_FORWARD and not with_timestamps
        if direct:
            self._ensure_serving_decoding()
        with torch.inference_mode(), _autocast():
            if direct:
                return self._infer_direct(waveforms)
            if with_timestamps and self._is_long_audio(waveforms):
                return self._infer_long_timestamps(waveforms)
            try:
                return self._model.transcribe(
                    waveforms,
                    batch_size=len(waveforms),
                    timestamps=with_timestamps,
                    verbose=False,
                    num_workers=0,
                )
            finally:
                _restore_eval_after_transcribe(self._model)

    def _infer_direct(self, waveforms):
        """Run NeMo's encoder and batched TDT decoder without a temporary DataLoader."""
        import torch

        timing = (
            _TIMING_STATE["serving"] and _TIMING_STATE["batches"] < TIMING_LOG_BATCHES
        )
        if timing:
            torch.cuda.synchronize()
            started_at = time.perf_counter()
        encoded, encoded_length, path = self._encode(waveforms)
        if _TIMING_STATE["serving"]:
            PARAKEET_METRICS.encoder_batches[path].inc()
        if ENCODER_OUTPUT_CHECK and max(w.shape[0] for w in waveforms) > 60 * AUDIO_SAMPLE_RATE_HZ:
            finite = torch.isfinite(encoded)
            LOGGER.info(
                "Parakeet encoder output check: "
                f"path={path}, rows={len(waveforms)}, frames={encoded.shape[-1]}, "
                f"max_audio_s={max(w.shape[0] for w in waveforms) / AUDIO_SAMPLE_RATE_HZ:.2f}, "
                f"nonfinite={int((~finite).sum().item())}, "
                f"max_abs={float(torch.nan_to_num(encoded.float().abs(), nan=0.0, posinf=0.0, neginf=0.0).max().item()):.4g}"
            )
        if timing:
            torch.cuda.synchronize()
            encoded_at = time.perf_counter()
        with self._eager_decoder_if_long(waveforms):
            hypotheses = self._model.decoding.rnnt_decoder_predictions_tensor(
                encoder_output=encoded,
                encoded_lengths=encoded_length,
                return_hypotheses=True,
            )
        if ENCODER_OUTPUT_CHECK and max(w.shape[0] for w in waveforms) > 60 * AUDIO_SAMPLE_RATE_HZ:
            LOGGER.info(
                "Parakeet decoder output check: "
                f"path={path}, frames={encoded.shape[-1]}, tokens="
                f"{[0 if getattr(h, 'y_sequence', None) is None else len(h.y_sequence) for h in hypotheses]}"
            )
        if timing:
            torch.cuda.synchronize()
            _TIMING_STATE["batches"] += 1
            LOGGER.info(
                "Parakeet batch timing: "
                + _batch_timing_fields(waveforms, path, encoded.shape[-1])
                + ", "
                f"encoder_ms={(encoded_at - started_at) * 1000:.1f}, "
                f"decoder_ms={(time.perf_counter() - encoded_at) * 1000:.1f}"
            )
        if path == "graph" and self._graph_parity_due():
            self._log_graph_parity(waveforms, hypotheses)
        return hypotheses

    def _encode(self, waveforms):
        """Preprocessor + encoder for one batch: the captured graph when one fits,
        else eager on the batch padded to its longest clip. Returns
        (encoded, encoded_length, path) with path "graph" or "eager"."""
        if self._long_encoder is not None and (
            max(w.shape[0] for w in waveforms)
            > LONG_AUDIO_LOCAL_ATTENTION_SECONDS * AUDIO_SAMPLE_RATE_HZ
        ):
            encoded, encoded_length = self._local_attention_encode(waveforms)
            return encoded, encoded_length, "local"
        if self._graphs is not None:
            graphed = self._graphs.run(waveforms)
            if graphed is not None:
                return (*graphed, "graph")
        encoded, encoded_length = self._eager_encode(waveforms)
        return encoded, encoded_length, "eager"

    def _is_long_audio(self, waveforms) -> bool:
        """Whether the batch's longest clip passes an enabled long-audio threshold:
        LONG_AUDIO_LOCAL_ATTENTION_SECONDS (when the local-attention encoder was
        built) or LONG_AUDIO_EAGER_DECODER_SECONDS."""
        thresholds = []
        if self._long_encoder is not None:
            thresholds.append(LONG_AUDIO_LOCAL_ATTENTION_SECONDS)
        if LONG_AUDIO_EAGER_DECODER_SECONDS > 0:
            thresholds.append(LONG_AUDIO_EAGER_DECODER_SECONDS)
        if not thresholds:
            return False
        longest = max(w.shape[0] for w in waveforms)
        return longest > min(thresholds) * AUDIO_SAMPLE_RATE_HZ

    def _infer_long_timestamps(self, waveforms):
        """A timestamps batch past a long-audio threshold, without NeMo's transcribe().

        transcribe() always runs the full-attention encoder and the decoder's CUDA
        graph, the two things that fault (30 min) or run out of memory (1 h) on long
        audio. This runs the direct path's long-audio encode and decoder choice
        instead, with what transcribe(timestamps=True) adds around them: the
        compute_timestamps=True decoding (the same object transcribe() would build
        and leave on the model; the next direct-path batch restores the serving
        one), dither and pad_to at 0, and NeMo's frame-to-seconds conversion, so the
        response's "word" / "segment" entries keep transcribe()'s format.
        """
        from nemo.collections.asr.parts.utils.timestamp_utils import (
            process_timestamp_outputs,
        )

        self._use_timestamps_decoding()
        started_at = time.monotonic()
        with self._featurizer_for_inference():
            if self._long_encoder is not None and (
                max(w.shape[0] for w in waveforms)
                > LONG_AUDIO_LOCAL_ATTENTION_SECONDS * AUDIO_SAMPLE_RATE_HZ
            ):
                encoded, encoded_length = self._local_attention_encode(waveforms)
                path = "local"
            else:
                encoded, encoded_length = self._eager_encode(waveforms)
                path = "eager"
        with self._eager_decoder_if_long(waveforms):
            hypotheses = self._model.decoding.rnnt_decoder_predictions_tensor(
                encoder_output=encoded,
                encoded_lengths=encoded_length,
                return_hypotheses=True,
            )
        del encoded, encoded_length
        hypotheses = process_timestamp_outputs(
            hypotheses,
            self._model.encoder.subsampling_factor,
            self._model.cfg["preprocessor"]["window_stride"],
        )
        words = [(h.timestamp or {}).get("word") or [] for h in hypotheses]
        LOGGER.info(
            "Parakeet long-audio timestamps batch: "
            f"encoder={path}, rows={len(waveforms)}, "
            f"max_audio_s={max(w.shape[0] for w in waveforms) / AUDIO_SAMPLE_RATE_HZ:.2f}, "
            f"words={[len(w) for w in words]}, "
            f"last_word_end_s={[round(float(w[-1]['end']), 2) if w else None for w in words]}, "
            f"elapsed_s={time.monotonic() - started_at:.2f}"
        )
        return hypotheses

    def _use_timestamps_decoding(self):
        """Put a compute_timestamps=True decoding on the model, as NeMo's
        transcribe(timestamps=True) does: rebuilt only when the current config
        does not already compute timestamps."""
        from omegaconf import open_dict

        decoding_cfg = self._model.cfg.decoding
        if decoding_cfg.get("compute_timestamps", None) is not True:
            with open_dict(decoding_cfg):
                decoding_cfg.compute_timestamps = True
            self._model.change_decoding_strategy(decoding_cfg, verbose=False)

    @contextlib.contextmanager
    def _featurizer_for_inference(self):
        """dither 0 and pad_to 0 for one pass, as transcribe() sets them; restored
        after. A no-op with PARAKEET_DIRECT_FORWARD, which sets both at load."""
        featurizer = getattr(getattr(self._model, "preprocessor", None), "featurizer", None)
        saved = {
            name: getattr(featurizer, name)
            for name in ("dither", "pad_to")
            if featurizer is not None and hasattr(featurizer, name)
        }
        for name in saved:
            setattr(featurizer, name, 0.0 if name == "dither" else 0)
        try:
            yield
        finally:
            for name, value in saved.items():
                setattr(featurizer, name, value)

    @contextlib.contextmanager
    def _eager_decoder_if_long(self, waveforms):
        """LONG_AUDIO_EAGER_DECODER_SECONDS: decode a long batch with NeMo's eager
        label-looping loop. The label-looping computer picks its CUDA-graph path only
        while cuda_graphs_mode is set, so clearing it for this one call, and putting
        it back after, leaves the captured graph and its state untouched."""
        computer = getattr(getattr(self._model.decoding, "decoding", None), "decoding_computer", None)
        if (
            LONG_AUDIO_EAGER_DECODER_SECONDS <= 0
            or computer is None
            or getattr(computer, "cuda_graphs_mode", None) is None
            or max(w.shape[0] for w in waveforms)
            <= LONG_AUDIO_EAGER_DECODER_SECONDS * AUDIO_SAMPLE_RATE_HZ
        ):
            yield
            return
        mode = computer.cuda_graphs_mode
        computer.cuda_graphs_mode = None
        try:
            yield
        finally:
            computer.cuda_graphs_mode = mode

    def _local_attention_encode(self, waveforms):
        """Preprocessor + the local-attention encoder copy (LONG_AUDIO_LOCAL_ATTENTION_SECONDS),
        mirroring EncDecRNNTModel.forward() in eval mode."""
        import torch

        signals, lengths = _stack_waveforms(
            waveforms, max(waveform.shape[0] for waveform in waveforms)
        )
        features, feature_lengths = self._model.preprocessor(
            input_signal=torch.from_numpy(signals).to(device="cuda"),
            length=torch.from_numpy(lengths).to(device="cuda"),
        )
        return self._long_encoder(audio_signal=features, length=feature_lengths)

    def _build_long_encoder(self):
        """The local-attention encoder copy for LONG_AUDIO_LOCAL_ATTENTION_SECONDS."""
        import torch

        started_at = time.monotonic()
        encoder = copy.deepcopy(self._model.encoder)
        dtype = next(encoder.parameters()).dtype
        context_frames = LONG_AUDIO_ATTENTION_CONTEXT
        encoder.change_attention_model(
            self_attention_model="rel_pos_local_attn",
            att_context_size=[context_frames, context_frames],
            update_config=False,
            device=torch.device("cuda"),
        )
        # change_attention_model builds the new attention layers in float32; cast
        # them to the serving dtype and rebuild the positional table in it.
        encoder.to(dtype=dtype)
        encoder.set_max_audio_length(encoder.max_audio_length)
        encoder.eval()
        self._long_encoder = encoder
        LOGGER.info(
            "Parakeet long-audio encoder ready: attention=rel_pos_local_attn, "
            f"context_frames={context_frames}, threshold_s={LONG_AUDIO_LOCAL_ATTENTION_SECONDS:g}, "
            f"dtype={dtype}, elapsed_s={time.monotonic() - started_at:.1f}"
        )

    def _eager_encode(self, waveforms):
        import torch

        signals, lengths = _stack_waveforms(
            waveforms, max(waveform.shape[0] for waveform in waveforms)
        )
        return self._model.forward(
            input_signal=torch.from_numpy(signals).to(device="cuda"),
            input_signal_length=torch.from_numpy(lengths).to(device="cuda"),
        )

    def _log_graph_parity(self, waveforms, graph_hypotheses):
        """GRAPH_PARITY_BATCHES debug aid: rerun the unpadded batch eagerly and log
        how many transcripts differ from the graphed ones. Logs counts, not text."""
        encoded, encoded_length = self._eager_encode(waveforms)
        eager_hypotheses = self._model.decoding.rnnt_decoder_predictions_tensor(
            encoder_output=encoded,
            encoded_lengths=encoded_length,
            return_hypotheses=True,
        )
        parity = self._parity
        parity["batches"] += 1
        for graphed, eager in zip(graph_hypotheses, eager_hypotheses):
            graphed_text, eager_text = _hypothesis_text(graphed), _hypothesis_text(eager)
            parity["clips"] += 1
            parity["identical"] += graphed_text == eager_text
            parity["word_edits"] += _word_edits(eager_text, graphed_text)
            parity["words"] += len(eager_text.split())
        LOGGER.info(
            "Parakeet encoder graph parity: "
            f"batch={len(waveforms)}, "
            f"max_audio_s={max(w.shape[0] for w in waveforms) / AUDIO_SAMPLE_RATE_HZ:.2f}, "
            + ", ".join(f"{key}={value}" for key, value in parity.items())
        )

    def _check_transcribe_mode(self, model):
        """Run the timestamps path (NeMo transcribe()) once and fail if it leaves the
        model in training mode. STARTUP_MODE_CHECK=false skips it."""
        import numpy as np

        rng = np.random.default_rng(0)
        waveform = (0.05 * rng.standard_normal(2 * AUDIO_SAMPLE_RATE_HZ)).astype(np.float32)
        self._infer_waveforms([waveform], with_timestamps=True)
        modes = {
            name: bool(getattr(getattr(model, name), "training", False))
            for name in ("encoder", "decoder", "joint")
            if getattr(model, name, None) is not None
        }
        LOGGER.info(f"Parakeet startup mode check after transcribe(timestamps): training={modes}")
        if any(modes.values()):
            raise RuntimeError(f"model left in training mode after transcribe(): {modes}")

    def _check_startup_transcript(self, waveform):
        """Transcribe the check clip in the serving dtype; fail on a broken decode.

        Runs the preprocessor and encoder under the serving precision, requires a
        finite encoder output, then decodes with the same
        decoding.rnnt_decoder_predictions_tensor() the direct path uses (after
        warmup, so through the captured decoder CUDA graph) and fails startup if
        the WER against the known reference is above STARTUP_CHECK_MAX_WER.
        """
        import torch

        with torch.inference_mode(), _autocast():
            # The serving encode path: with ENCODER_CUDA_GRAPHS, a graph replay.
            encoded, encoded_length, encoder_path = self._encode([waveform])
            encoder_finite = bool(torch.isfinite(encoded).all())
            encoder_dtype = encoded.dtype
            encoder_absmax = float(encoded.float().abs().max())
            hypothesis = self._model.decoding.rnnt_decoder_predictions_tensor(
                encoder_output=encoded,
                encoded_lengths=encoded_length,
                return_hypotheses=True,
            )[0]
            del encoded, encoded_length
        text = _hypothesis_text(hypothesis)
        wer = _word_error_rate(STARTUP_CHECK_REFERENCE, text)
        LOGGER.info(
            "Parakeet startup transcript: path=rnnt_decoder_predictions_tensor, "
            f"dtype={INFERENCE_DTYPE}, precision_mode={PRECISION_MODE}, "
            f"encoder_cudnn={ENCODER_CUDNN}, encoder_path={encoder_path}, "
            f"encoder_dtype={encoder_dtype}, "
            f"encoder_finite={encoder_finite}, encoder_absmax={encoder_absmax:.1f}, "
            f"wer={wer:.3f}, text={str(text)[:300]!r}"
        )
        if ENCODER_CUDA_GRAPHS and encoder_path != "graph":
            raise RuntimeError(
                "startup transcript check failed: ENCODER_CUDA_GRAPHS is on but the "
                f"check clip ran {encoder_path} "
                f"({self._graphs.disabled_reason if self._graphs else 'no graphs'})"
            )
        if not encoder_finite:
            raise RuntimeError(
                "startup transcript check failed: non-finite encoder output with "
                f"INFERENCE_DTYPE={INFERENCE_DTYPE}, PRECISION_MODE={PRECISION_MODE}"
            )
        if wer > STARTUP_CHECK_MAX_WER:
            raise RuntimeError(
                f"startup transcript check failed: WER {wer:.3f} > "
                f"{STARTUP_CHECK_MAX_WER:g} with INFERENCE_DTYPE={INFERENCE_DTYPE}, "
                f"PRECISION_MODE={PRECISION_MODE}"
            )

    def _warmup(self, *, decoder_only: bool = False):
        """Warm the serving path. decoder_only, after a decoding rebuild, runs only
        the passes that size the rebuilt decoder's CUDA graph (the encoder-graph
        sizing pass and the longest warmup clip): the encoder is already warm."""
        import numpy as np

        if self._graphs is not None:
            # Size NeMo's full-graph TDT decoder once for the largest batch and the
            # longest graphed length, so it does not re-capture under traffic for
            # any graphed batch (it re-captures when a batch or encoder length is
            # larger than any it has seen). As in stt/orukeet/batch-short.
            started_at = time.monotonic()
            batch = min(MAX_BATCH_SIZE, self._graphs.batch_sizes[-1])
            waveform = np.zeros(self._graphs.max_padded, dtype=np.float32)
            self._infer_waveforms([waveform] * batch, with_timestamps=False)
            LOGGER.info(
                f"Parakeet decoder sized for encoder graphs: batch={batch}, "
                f"audio_s={self._graphs.max_padded / AUDIO_SAMPLE_RATE_HZ:g}, "
                f"elapsed_s={time.monotonic() - started_at:.1f}"
            )
        if not WARMUP_AUDIO_SECONDS:
            return

        durations = (
            (max(WARMUP_AUDIO_SECONDS),) if decoder_only else WARMUP_AUDIO_SECONDS
        )
        for duration_seconds in durations:
            waveform = np.zeros(
                round(duration_seconds * AUDIO_SAMPLE_RATE_HZ), dtype=np.float32
            )
            self._infer_waveforms(
                [waveform for _ in range(WARMUP_BATCH_SIZE)],
                with_timestamps=False,
            )
        LOGGER.info(
            f"Parakeet warmup complete: durations={durations}, "
            f"batch_size={WARMUP_BATCH_SIZE}"
        )

    def _check_eager_decoder_hook(self):
        """_eager_decoder_if_long relies on NeMo's decoding computer exposing
        cuda_graphs_mode. If a NeMo upgrade renames or drops it, long batches would
        silently stay on the graph decoder, so say so once at load."""
        if LONG_AUDIO_EAGER_DECODER_SECONDS <= 0:
            return
        decoder = getattr(getattr(self._model, "decoding", None), "decoding", None)
        computer = getattr(decoder, "decoding_computer", None)
        if computer is None or not hasattr(computer, "cuda_graphs_mode"):
            LOGGER.warning(
                "LONG_AUDIO_EAGER_DECODER_SECONDS is set, but NeMo's decoding computer "
                f"({type(computer).__name__}) has no cuda_graphs_mode attribute: long "
                "batches will NOT switch to the eager decoder"
            )

    def _log_decoder_graph_mode(self, phase: str, *, enforce: bool):
        decoder = getattr(getattr(self._model, "decoding", None), "decoding", None)
        computer = getattr(decoder, "decoding_computer", None)
        mode = getattr(computer, "cuda_graphs_mode", None)
        mode_value = getattr(mode, "value", mode)
        observed_mode = mode_value or "unavailable"
        required_mode = "full_graph" if enforce else "any"
        if enforce and mode_value != "full_graph":
            LOGGER.error(
                "Parakeet TDT decoder CUDA graph check failed: "
                f"phase={phase}, observed={observed_mode}, required={required_mode}"
            )
            raise RuntimeError(
                "REQUIRE_FULL_CUDA_GRAPH is enabled, but NeMo selected "
                f"decoder CUDA graph mode {mode_value!r}"
            )
        LOGGER.info(
            "Parakeet TDT decoder CUDA graph check passed: "
            f"phase={phase}, observed={observed_mode}, required={required_mode}"
        )

    @staticmethod
    def _decode_waveform(audio_bytes: bytes):
        """Decode common 16 kHz formats in-process; pipe unusual inputs to ffmpeg."""
        import numpy as np
        import soundfile as sf

        _check_audio_magic(audio_bytes)
        try:
            waveform, sample_rate = sf.read(
                io.BytesIO(audio_bytes), dtype="float32", always_2d=True
            )
            waveform = waveform.mean(axis=1)
            if sample_rate == AUDIO_SAMPLE_RATE_HZ:
                if waveform.size == 0:
                    # A zero-frame WAV; same rejection as the ffmpeg path below.
                    raise ValueError("decoded audio has no samples: input has 0 frames")
                return np.ascontiguousarray(waveform, dtype=np.float32)
        except (RuntimeError, sf.LibsndfileError):
            pass

        return Model._decode_with_ffmpeg(audio_bytes)

    @staticmethod
    def _decode_with_ffmpeg(audio_bytes: bytes):
        """Decode or resample formats unsupported by the in-process fast path."""
        import numpy as np

        # Decode from a seekable temp file, not stdin. MP4/M4A files written
        # with the moov atom after the media data (the default for most
        # encoders, including every podcast-* bench clip) cannot be demuxed
        # from a pipe once they outgrow ffmpeg's probe buffer: ffmpeg logs
        # "partial file", exits 0, and emits no samples.
        with tempfile.NamedTemporaryFile(suffix=".audio", dir=_audio_tmp_dir()) as input_file:
            input_file.write(audio_bytes)
            input_file.flush()
            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    *_ffmpeg_input_args("file"),
                    "-i",
                    input_file.name,
                    "-ac",
                    "1",
                    "-ar",
                    str(AUDIO_SAMPLE_RATE_HZ),
                    "-f",
                    "f32le",
                    "pipe:1",
                ],
                capture_output=True,
            )
        stderr = proc.stderr.decode("utf-8", errors="replace")
        if proc.returncode != 0:
            raise ValueError(
                f"could not decode audio: {stderr[-FFMPEG_ERROR_CONTEXT_CHARS:]}"
            )
        if not proc.stdout:
            # Fail this request alone with the decoder's message instead of
            # sending a zero-length waveform into a shared batch.
            raise ValueError(
                "decoded audio has no samples: "
                f"{stderr[-FFMPEG_ERROR_CONTEXT_CHARS:] or 'ffmpeg produced no output'}"
            )

        # f32le is already the model's desired waveform representation.
        # frombuffer avoids another decoder pass; copy detaches the array from
        # the temporary subprocess output bytes before they leave this scope.
        return np.frombuffer(proc.stdout, dtype=np.float32).copy()

    def _decode_audio_input(self, request: dict) -> bytes:
        if "audio_b64" in request:
            return base64.b64decode(request["audio_b64"], validate=True)
        if "audio_url" in request:
            import httpx  # loaded in load(); imported here for the except clause

            try:
                # self._http uses _public_only_transport: the host is resolved once when it
                # connects, and only a public address is connected to.
                _check_audio_url_hop(request["audio_url"])
                resp = self._http.get(request["audio_url"])
                resp.raise_for_status()
            except httpx.HTTPError as exc:
                raise _audio_fetch_error(exc) from None
            return resp.content
        raise ValueError("provide audio_url or audio_b64")
