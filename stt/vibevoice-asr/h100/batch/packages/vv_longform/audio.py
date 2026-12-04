"""Audio helpers: ffmpeg decode to 24 kHz mono PCM, WAV encode, duration probe.

``decode`` is the single-process decode every route used before. ``decode_long`` is the
chunked-request path: the same decode on a thread pool, or with VV_PREP_PARALLEL=1 for long
audio, integer-second segments in parallel ffmpeg processes (``-ss`` with a pre-roll that is
decoded and dropped), checking that adjacent segments agree on an overlap past every seam and
falling back to the sequential decode when any seam disagrees. See the README's audio
preparation lever.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import os
import struct
import subprocess
import tempfile
import wave
from concurrent.futures import Executor
from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = 24_000  # VibeVoice's native rate (plugin resamples to this anyway)


class AudioError(ValueError):
    """The audio could not be decoded (maps to HTTP 400)."""


class FetchError(Exception):
    """A remote audio URL could not be reached (maps to HTTP 502)."""


# --- caller-audio safety ------------------------------------------------------------------------
# An upload (or a fetched file) that is really a playlist (HLS #EXTM3U, ffconcat) makes ffmpeg and
# libav open every URL inside it from inside the replica. Every decode of caller bytes pins the
# demuxer list and allows only local protocols; the magic-byte check is defense in depth on top.
# Rule: stt/.claude/baseten-voice-onboarding-ci-first/references/config-and-pr.md, "Decode caller
# audio with a pinned format and local-only protocols".
AUDIO_FORMAT_WHITELIST = "wav,mp3,flac,ogg,mov,matroska,aac,amr,aiff,caf"
_PLAYLIST_MARKERS = (b"#extm3u", b"#ext-x-", b"ffconcat")


def ffmpeg_input_args(protocol: str = "file") -> list:
    """ffmpeg/ffprobe options that go before ``-i``: local reads and audio demuxers only."""
    return ["-protocol_whitelist", protocol, "-format_whitelist", AUDIO_FORMAT_WHITELIST]


def _id3_tag_end(header: bytes, pos: int = 0) -> int:
    """Offset just past the ID3v2 tag whose 10-byte header starts at ``pos``."""
    if len(header) < 10 or any(b & 0x80 for b in header[6:10]):
        raise ValueError("unsupported audio container")
    end = pos + 10 + ((header[6] << 21) | (header[7] << 14) | (header[8] << 7) | header[9])
    return end + 10 if header[5] & 0x10 else end  # footer present


def check_audio_magic(data: bytes) -> None:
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


def wav_duration_s(data: bytes) -> float | None:
    """Duration of a RIFF/WAVE PCM file from its header, or None if not a parsable WAV."""
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return None
    try:
        with wave.open(io.BytesIO(data)) as w:
            rate = w.getframerate()
            return w.getnframes() / rate if rate else None
    except (wave.Error, EOFError, struct.error):
        return None


def is_flac(data: bytes) -> bool:
    return data[:4] == b"fLaC"


async def decode(data: bytes, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Decode any ffmpeg-readable audio to mono int16 at ``sample_rate``.

    The input is written to a temp file first so containers whose index sits at
    the end (AAC .m4a with a trailing moov atom) can be seeked.
    """
    if not data:
        raise AudioError("empty audio")
    _check_magic(data)
    fd, path = tempfile.mkstemp(prefix="vv_in_")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        proc = await asyncio.create_subprocess_exec(
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
            *ffmpeg_input_args("file"), "-i", path, "-ac", "1", "-ar", str(sample_rate), "-f", "s16le", "-",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )  # fmt: skip
        out, err = await proc.communicate()
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    if proc.returncode != 0:
        raise AudioError(f"ffmpeg decode failed: {err.decode(errors='replace')[:300]}")
    pcm = np.frombuffer(out, dtype=np.int16)
    if pcm.size == 0:
        raise AudioError("audio decoded to zero samples")
    return pcm


def _check_magic(data: bytes) -> None:
    try:
        check_audio_magic(data)
    except ValueError as exc:
        raise AudioError(str(exc)) from None


def to_wav(pcm: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(np.ascontiguousarray(pcm, dtype=np.int16).tobytes())
    return buf.getvalue()


def wav_header(n_samples: int, sample_rate: int = SAMPLE_RATE) -> bytes:
    """The 44-byte RIFF header ``wave`` writes for mono 16-bit PCM (``to_wav`` byte for byte)."""
    data = 2 * n_samples
    return struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + data, b"WAVE", b"fmt ", 16, 1, 1,
                       sample_rate, 2 * sample_rate, 2, 16, b"data", data)  # fmt: skip


WAV_URI_PREFIX = b"data:audio/wav;base64,"


def wav_b64(pcm: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    """base64 of ``to_wav(pcm)`` as ASCII bytes, without the ``wave`` module's copies."""
    pcm = np.ascontiguousarray(pcm, dtype=np.int16)
    return base64.b64encode(wav_header(pcm.shape[0], sample_rate) + pcm.tobytes())


def wav_data_uri(pcm: np.ndarray, sample_rate: int = SAMPLE_RATE) -> str:
    return "data:audio/wav;base64," + base64.b64encode(to_wav(pcm, sample_rate)).decode("ascii")


def split_data_uri(uri: str) -> tuple[str, bytes]:
    """(mime, bytes) of a base64 data URI."""
    head, _, payload = uri.partition(",")
    if not head.startswith("data:") or ";base64" not in head:
        raise AudioError("only base64 data URIs are supported")
    mime = head[5:].split(";")[0]
    try:
        return mime, base64.b64decode(payload, validate=False)
    except (ValueError, TypeError) as exc:
        raise AudioError(f"bad base64 audio: {exc}") from exc


# --- chunked-request decode (VV_PREP_PARALLEL) -------------------------------------------------

_FF = ("ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error")


@dataclass
class DecodeInfo:
    mode: str = "seq"  # seq | parallel | fallback (seam mismatch -> sequential) | loose (mismatch kept)
    n_segments: int = 1
    probe_ms: float = 0.0
    decode_ms: float = 0.0
    seam_mismatch: int = 0


def _write_tmp(data: bytes) -> str:
    fd, path = tempfile.mkstemp(prefix="vv_in_")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
    except BaseException:
        # Customer audio must not outlive the request (ZDR): drop a partial file.
        with contextlib.suppress(OSError):
            os.unlink(path)
        raise
    return path


def _unlink_written(fut: asyncio.Future) -> None:
    """Done-callback for a ``_write_tmp`` whose caller was cancelled: remove the file it wrote."""
    if not fut.cancelled() and fut.exception() is None:
        with contextlib.suppress(OSError):
            os.unlink(fut.result())


def probe_duration_s(path: str) -> float | None:
    """Container duration from ffprobe (reads the header/moov only), or None."""
    try:
        out = subprocess.run(["ffprobe", "-v", "error", *ffmpeg_input_args("file"), "-show_entries", "format=duration",
                              "-of", "csv=p=0", path], capture_output=True, timeout=30)  # fmt: skip
        return float(out.stdout.strip()) if out.returncode == 0 else None
    except (ValueError, OSError, subprocess.TimeoutExpired):
        return None


class _Cancel:
    """Lets the event loop kill a blocking ``_decode_file`` running in a pool thread."""

    def __init__(self):
        self.cancelled = False
        self.proc: subprocess.Popen | None = None

    def cancel(self) -> None:
        self.cancelled = True
        if self.proc is not None:
            with contextlib.suppress(OSError):
                self.proc.kill()


def _decode_file(path: str, sample_rate: int, ss: float = 0.0, t: float | None = None,
                 cancel: _Cancel | None = None) -> np.ndarray:
    """Blocking ffmpeg decode of ``path`` (optionally ``-ss ss -t t``) to mono int16."""
    cmd = [*_FF, *ffmpeg_input_args("file")]
    if ss > 0:  # no -ss at 0: a seek to 0 skips the encoder priming differently from a plain decode
        cmd += ["-ss", f"{ss:.6f}"]
    cmd += ["-i", path]
    if t is not None:
        cmd += ["-t", f"{t:.6f}"]
    cmd += ["-ac", "1", "-ar", str(sample_rate), "-f", "s16le", "-"]
    if cancel is not None and cancel.cancelled:
        raise AudioError("decode cancelled")
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as p:
        if cancel is not None:
            cancel.proc = p
            if cancel.cancelled:
                p.kill()
        out, err = p.communicate()
    if p.returncode != 0:
        raise AudioError(f"ffmpeg decode failed: {err.decode(errors='replace')[:300]}")
    return np.frombuffer(out, dtype=np.int16)


def plan_segments(dur: float, n: int, min_seg_s: float) -> list[int]:
    """Integer-second segment starts (0 first). Integer seconds keep every segment on the same
    resampler phase as a whole-file decode for any integer input rate."""
    n = max(1, min(n, int(dur // max(1.0, min_seg_s))))
    seg = int(dur // n)
    return [i * seg for i in range(n)] if seg >= 1 else [0]


async def decode_long(data: bytes, pool: Executor, *, sample_rate: int = SAMPLE_RATE,
                      parallel: bool = True, min_parallel_s: float = 0.0, workers: int = 4,
                      min_seg_s: float = 120.0, preroll_s: float = 2.0, verify_s: float = 30.0,
                      fallback: bool = True) -> tuple[np.ndarray, DecodeInfo]:
    """Decode for a request that may be chunked; all blocking work runs on ``pool``.

    Sequential (identical to ``decode``) unless ``parallel`` and the probed duration exceeds
    ``min_parallel_s`` and ``2 * min_seg_s``. Segment ``k`` decodes from ``start_k - preroll_s``
    to ``start_{k+1} + verify_s``; the pre-roll is dropped and the ``verify_s`` overlap must equal
    the head of segment ``k+1`` sample for sample. Any mismatch (an inexact seek, or decoder state
    such as AAC PNS noise that a seek resets) makes the result sequential again when ``fallback``:
    the sequential decode then runs alongside the segments from the start (one more process; the
    pool needs ``workers + 1`` threads) and is killed as soon as every seam matches, so a fallback
    costs about what the sequential decode alone would.
    """
    if not data:
        raise AudioError("empty audio")
    _check_magic(data)
    loop = asyncio.get_running_loop()
    info = DecodeInfo()
    write = loop.run_in_executor(pool, _write_tmp, data)
    try:
        path = await asyncio.shield(write)
    except asyncio.CancelledError:
        # The write still finishes on the pool; delete its file then instead of leaking it.
        write.add_done_callback(_unlink_written)
        raise
    try:
        starts = [0]
        if parallel:
            t0 = loop.time()
            dur = await loop.run_in_executor(pool, probe_duration_s, path)
            info.probe_ms = (loop.time() - t0) * 1000
            if dur is not None and dur > min_parallel_s and dur >= 2 * min_seg_s:
                starts = plan_segments(dur, workers, min_seg_s)
        t0 = loop.time()
        if len(starts) == 1:
            pcm = await loop.run_in_executor(pool, _decode_file, path, sample_rate)
        else:
            info.n_segments = len(starts)
            cancel, seq = _Cancel(), None
            if fallback:
                seq = loop.run_in_executor(pool, _decode_file, path, sample_rate, 0.0, None, cancel)
            try:
                pcm, info.seam_mismatch = await _decode_segments(loop, pool, path, starts, sample_rate,
                                                                 preroll_s, verify_s)  # fmt: skip
            except BaseException:
                cancel.cancel()
                raise
            if not info.seam_mismatch:
                info.mode = "parallel"
                if seq is not None:
                    cancel.cancel()
                    with contextlib.suppress(AudioError):
                        await seq
            elif seq is not None:
                info.mode = "fallback"
                pcm = await seq
            else:
                info.mode = "loose"
        info.decode_ms = (loop.time() - t0) * 1000
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    if pcm.size == 0:
        raise AudioError("audio decoded to zero samples")
    return pcm, info


async def _decode_segments(loop, pool, path, starts, rate, preroll_s, verify_s) -> tuple[np.ndarray, int]:
    """(concatenated segments, number of seams whose overlap disagrees)."""
    jobs = []
    for k, s in enumerate(starts):
        ss = max(0.0, s - preroll_s)
        t = None if k == len(starts) - 1 else (starts[k + 1] - ss) + verify_s
        jobs.append(loop.run_in_executor(pool, _decode_file, path, rate, ss, t))
    outs = await asyncio.gather(*jobs)
    parts, mismatch = [], 0
    heads = [raw[int(round((s - max(0.0, s - preroll_s)) * rate)):] for s, raw in zip(starts, outs)]
    for k, x in enumerate(heads):
        if k < len(starts) - 1:
            keep = (starts[k + 1] - starts[k]) * rate
            tail, nxt = x[keep:], heads[k + 1]
            n = min(tail.shape[0], nxt.shape[0])
            if (x.shape[0] < keep or n < min(int(verify_s * rate), nxt.shape[0])
                    or not np.array_equal(tail[:n], nxt[:n])):  # fmt: skip
                mismatch += 1
            x = x[:keep]
        parts.append(x)
    return np.concatenate(parts), mismatch
