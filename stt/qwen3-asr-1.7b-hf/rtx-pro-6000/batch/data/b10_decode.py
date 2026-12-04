"""Audio decode for the transcriptions route: torchcodec in one native call.

Installed as ``vllm/b10_decode.py`` by ``patch.py``; the patched
``vllm.multimodal.media.audio.load_audio`` routes every upload here instead of the
soundfile -> PyAV chain. ``torchcodec.decoders.AudioDecoder`` (FFmpeg inside libtorchcodec)
decodes, downmixes and resamples in one call, so the per-frame Python loop of
``load_audio_pyav`` never runs. With ``B10_DECODE_SEGMENTS=N>1``, files longer than
``N x B10_DECODE_SEGMENT_TARGET_S`` are decoded as up to N parallel time ranges spliced on
the sample grid.

Every upload passes ``check_caller_audio`` first (magic bytes, then an FFmpeg open limited to
audio demuxers and local reads), so a playlist (HLS, ffconcat) never reaches a decoder that could open
the URLs inside it. ``patch.py`` runs the same check on the chat route and pins PyAV there.

The duration and byte bounds mirror the vLLM originals so the same inputs are rejected
with the same error class (``ValueError``).
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import logging

import numpy as np

logger = logging.getLogger(__name__)


def _read_bytes(path: BytesIO | Path | str) -> bytes:
    if isinstance(path, BytesIO):
        return path.getvalue()
    with open(path, "rb") as f:
        return f.read()


def _check_bounds(
    num_samples: int,
    num_channels: int,
    sr: float,
    max_duration_s: float | None,
    max_decode_bytes: int | None,
) -> None:
    duration_s = num_samples / sr
    if max_duration_s is not None and duration_s > max_duration_s:
        raise ValueError(
            f"Audio exceeds maximum allowed duration of {max_duration_s}s "
            f"(decoded {duration_s:.1f}s). Set VLLM_MAX_AUDIO_DECODE_DURATION_S to "
            "increase this limit."
        )
    if max_decode_bytes is not None:
        pcm_bytes = num_samples * num_channels * np.dtype(np.float32).itemsize
        if pcm_bytes > max_decode_bytes:
            raise ValueError(
                f"Audio would allocate {pcm_bytes / 2**20:.0f} MiB of PCM, exceeding the "
                f"{max_decode_bytes / 2**20:.0f} MiB limit. Set VLLM_MAX_AUDIO_DECODE_BYTES "
                "to increase this limit."
            )


# --- caller-audio safety ------------------------------------------------------------------------
# An upload (or a fetched file) that is really a playlist (HLS #EXTM3U, ffconcat) makes ffmpeg and
# libav open every URL inside it from inside the replica. Every decode of caller bytes pins the
# demuxer list and allows only local protocols; the magic-byte check is defense in depth on top.
# Rule: stt/.claude/baseten-voice-onboarding-ci-first/references/config-and-pr.md, "Decode caller
# audio with a pinned format and local-only protocols".
_AUDIO_FORMAT_WHITELIST = "wav,mp3,flac,ogg,mov,matroska,aac,amr,aiff,caf"
_PLAYLIST_MARKERS = (b"#extm3u", b"#ext-x-", b"ffconcat")


#: ``av.open(..., options=_PYAV_OPTIONS)``: audio demuxers and local reads only.
_PYAV_OPTIONS = {"protocol_whitelist": "file,pipe", "format_whitelist": _AUDIO_FORMAT_WHITELIST}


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


#: The restricted open only needs the container's stream list, not codec parameters measured from
#: packets: a 32-byte ``probesize`` stops ``avformat_find_stream_info`` right after the header.
#: The demuxer is still chosen from _AUDIO_FORMAT_WHITELIST (that probe is bounded by
#: ``formatprobesize``, not ``probesize``). Without it a WAV upload costs ~3 ms instead of ~0.2 ms.
_PROBE_OPTIONS = {**_PYAV_OPTIONS, "probesize": "32"}

# Uploads up to 4 MiB (~2 min of 16 kHz WAV) are copied into the memfd without releasing the GIL
# (~0.3 ms per MiB); larger ones release it for the copy (one extra GIL hand-off, small next to
# their decode).
_PROBE_INLINE_WRITE_MAX = 4 << 20
_AVMEDIA_TYPE_AUDIO = 1
_MFD_CLOEXEC = 1


class _AvformatProbe:
    """The restricted open as direct libavformat calls that keep the GIL.

    ``check_caller_audio`` runs on vLLM's stt-preprocess pool: 2 threads per API server, which
    share the GIL with the server's busy asyncio loop. PyAV releases the GIL around every libav
    call and takes it back for every read of a Python file object, about ten hand-offs per open,
    and each one waits up to the 5 ms switch interval while the loop runs Python. Under load that
    stretched a 3 ms check to ~70 ms and starved the 2-thread pool. Called through
    ``ctypes.PyDLL`` the same libavformat that PyAV bundles never releases the GIL: the open costs
    ~0.2 ms of held GIL and no hand-offs. It reads the bytes from a memfd through the ``file``
    protocol, so no Python callback runs either. Same options, same whitelist, same verdict.
    """

    def __init__(self) -> None:
        import ctypes
        import glob

        import av

        # PyAV's own bundled libavformat/libavutil (already loaded by ``import av``); a PyAV built
        # against system FFmpeg has no av.libs and keeps the PyAV path.
        libs = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(av.__file__))), "av.libs")
        fmt_paths = glob.glob(os.path.join(libs, "libavformat*.so*"))
        util_paths = glob.glob(os.path.join(libs, "libavutil*.so*"))
        if len(fmt_paths) != 1 or len(util_paths) != 1:
            raise OSError(f"no single bundled libavformat/libavutil in {libs}")
        vp, c_int = ctypes.c_void_p, ctypes.c_int
        fmt, util, libc = ctypes.PyDLL(fmt_paths[0]), ctypes.PyDLL(util_paths[0]), ctypes.PyDLL(None)
        fmt.avformat_open_input.argtypes = [ctypes.POINTER(vp), ctypes.c_char_p, vp, ctypes.POINTER(vp)]
        fmt.avformat_find_stream_info.argtypes = [vp, vp]
        fmt.av_find_best_stream.argtypes = [vp, c_int, c_int, c_int, vp, c_int]
        fmt.avformat_close_input.argtypes = [ctypes.POINTER(vp)]
        fmt.avformat_close_input.restype = None
        util.av_dict_set.argtypes = [ctypes.POINTER(vp), ctypes.c_char_p, ctypes.c_char_p, c_int]
        util.av_dict_free.argtypes = [ctypes.POINTER(vp)]
        util.av_dict_free.restype = None
        libc.memfd_create.argtypes = [ctypes.c_char_p, ctypes.c_uint]
        libc.write.argtypes = [c_int, ctypes.c_char_p, ctypes.c_size_t]
        libc.write.restype = ctypes.c_ssize_t
        libc.close.argtypes = [c_int]
        self._ctypes, self._fmt, self._util, self._libc = ctypes, fmt, util, libc
        self._options = [(k.encode(), v.encode()) for k, v in _PROBE_OPTIONS.items()]

    def _write_all(self, fd: int, data: bytes) -> None:
        if len(data) > _PROBE_INLINE_WRITE_MAX:
            view = memoryview(data)
            while view:
                view = view[os.write(fd, view) :]
            return
        done = 0
        while done < len(data):
            n = self._libc.write(fd, data[done:] if done else data, len(data) - done)
            if n <= 0:
                raise OSError("memfd write failed")
            done += n

    def refusal(self, data: bytes) -> str | None:
        """None if the restricted open succeeds and finds an audio stream, else the reason."""
        ctypes = self._ctypes
        fd = self._libc.memfd_create(b"b10-caller-audio", _MFD_CLOEXEC)
        if fd < 0:
            raise OSError("memfd_create failed")
        try:
            self._write_all(fd, data)
            opts, ctx = ctypes.c_void_p(), ctypes.c_void_p()
            try:
                for key, value in self._options:
                    if self._util.av_dict_set(ctypes.byref(opts), key, value, 0) < 0:
                        raise MemoryError("av_dict_set")
                url = f"/proc/self/fd/{fd}".encode()
                if self._fmt.avformat_open_input(ctypes.byref(ctx), url, None, ctypes.byref(opts)) < 0:
                    return "unsupported audio container"
                try:
                    if self._fmt.avformat_find_stream_info(ctx, None) < 0:
                        return "unsupported audio container"
                    if self._fmt.av_find_best_stream(ctx, _AVMEDIA_TYPE_AUDIO, -1, -1, None, 0) < 0:
                        return "No audio stream found."
                    return None
                finally:
                    self._fmt.avformat_close_input(ctypes.byref(ctx))
            finally:
                self._util.av_dict_free(ctypes.byref(opts))
        finally:
            self._libc.close(fd)


_probe: _AvformatProbe | None = None
_probe_failed = False


def _avformat_probe() -> _AvformatProbe | None:
    """The ctypes probe, or None (PyAV fallback) when it cannot load here; logged once."""
    global _probe, _probe_failed
    if _probe is None and not _probe_failed:
        try:
            _probe = _AvformatProbe()
            logger.info("[b10_decode] restricted open: bundled libavformat via ctypes (GIL held)")
        except Exception as exc:  # noqa: BLE001 - any load problem: keep the PyAV open, same gate
            _probe_failed = True
            logger.warning("[b10_decode] restricted open: PyAV fallback (%s: %s)", type(exc).__name__, exc)
    return _probe


def _refusal_pyav(data: bytes) -> str | None:
    import av

    try:
        with av.open(BytesIO(data), options=_PROBE_OPTIONS) as container:
            return None if container.streams.audio else "No audio stream found."
    except av.error.FFmpegError:
        return "unsupported audio container"


def check_caller_audio(data: bytes) -> None:
    """Refuse caller bytes that are not a supported audio container, before any decoder runs.

    torchcodec takes no demuxer list or protocol whitelist, so it decodes only bytes that pass
    the magic-byte check and an FFmpeg open restricted to audio demuxers and local reads: their
    container is one of _AUDIO_FORMAT_WHITELIST, never a playlist or a network demuxer, and it
    has an audio stream. The open goes through ``_AvformatProbe`` (no GIL hand-offs) and falls
    back to PyAV with the same options. Frames are never decoded here.
    Raises ValueError (HTTP 400 in vLLM) naming the reason, never the content.
    """
    _check_audio_magic(data)
    data = bytes(data)
    probe = _avformat_probe()
    reason = probe.refusal(data) if probe is not None else _refusal_pyav(data)
    if reason is not None:
        raise ValueError(reason)


_SEGMENT_MAX = int(os.environ.get("B10_DECODE_SEGMENTS", "1"))
_SEGMENT_TARGET_S = float(os.environ.get("B10_DECODE_SEGMENT_TARGET_S", "120"))
_SEGMENT_MARGIN_S = 0.25          # overlap compared between neighbours
_SEGMENT_WARMUP_S = 0.25          # extra lead-in discarded: codecs (mp3 bit reservoir) need a few frames after a seek
# One pool per API process bounds the extra threads segmenting adds: under heavy load
# segments queue here and a long file degrades to a serial decode, never to N x load.
_segment_pool = (
    ThreadPoolExecutor(int(os.environ.get("B10_DECODE_SEGMENT_WORKERS", "8")), thread_name_prefix="b10-segdecode")
    if _SEGMENT_MAX > 1 else None
)




def _to_mono(samples) -> np.ndarray:
    y = samples.numpy()
    if y.shape[0] == 1:
        return np.ascontiguousarray(y[0], dtype=np.float32)
    return np.mean(y, axis=0, dtype=np.float32)


def _decode_budget_s(sr: int, max_duration_s: float | None, max_decode_bytes: int | None) -> float | None:
    """Seconds of audio the caller's duration/byte limits allow; ``None`` when unlimited.

    Decoding stops one second past this budget. That bounds memory the way vLLM's frame loop
    does; it is not a cutoff: a file that reaches the extra second is longer than the budget
    and ``_check_bounds`` rejects it whole.
    """
    limits_s = []
    if max_duration_s is not None:
        limits_s.append(max_duration_s)
    if max_decode_bytes is not None:
        limits_s.append(max_decode_bytes / (sr * np.dtype(np.float32).itemsize))  # mono float32
    return min(limits_s) if limits_s else None


class _SegmentSpliceError(RuntimeError):
    """Adjacent segment decodes disagree on their shared overlap: splicing them is not safe."""


def _decode_torchcodec_segmented(
    data: bytes, sr: int, mono: bool, n: int, header_s: float, begin_s: float, stop_s: float | None
) -> np.ndarray:
    """Decode ``n`` time ranges in parallel and splice them on the sample grid.

    Sample k of the full decode plays at ``begin_s + k / sr`` (the stream's start offset, e.g.
    AAC priming), so every boundary is mapped through ``begin_s``. Each range is requested with a
    margin on both sides and trimmed to its exact sample span using the pts torchcodec returns.
    The margins double as a consistency check: neighbours must reproduce each other's samples
    bit for bit across the shared overlap, otherwise the codec/resampler state after a seek does
    not match a from-the-start decode and the caller falls back to a full decode. Files whose
    header lies about duration surface as decode errors here and take the same fallback.
    """
    from torchcodec.decoders import AudioDecoder

    total = int(round(header_s * sr))
    idx = [round(i * total / n) for i in range(n + 1)]
    margin = int(round(_SEGMENT_MARGIN_S * sr))

    def one(i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        a, z = idx[i], idx[i + 1]
        start_s = max(begin_s + a / sr - _SEGMENT_MARGIN_S - _SEGMENT_WARMUP_S, 0.0)
        # The last range runs to the budget, not to EOF, so a header that understates the
        # duration cannot make it decode without bound.
        seg_stop_s = stop_s if i == n - 1 else begin_s + z / sr + _SEGMENT_MARGIN_S
        s = AudioDecoder(data, sample_rate=sr, num_channels=1 if mono else None)
        got = s.get_samples_played_in_range(start_s, seg_stop_s)
        first = int(round((begin_s + a / sr - float(got.pts_seconds)) * sr))
        if first < 0:
            raise _SegmentSpliceError(f"segment {i} started {-first} samples late")
        y = _to_mono(got.data)
        body = y[first:] if i == n - 1 else y[first : first + (z - a)]
        head = y[max(first - margin, 0) : first]            # samples before a, for the check with i-1
        tail = y[first + (z - a) : first + (z - a) + margin] # samples after z, for the check with i+1
        return head, body, tail

    parts = list(_segment_pool.map(one, range(n)))
    for i in range(n - 1):
        tail, next_head, next_body = parts[i][2], parts[i + 1][0], parts[i + 1][1]
        # tail of i must equal the start of i+1's body; head of i+1 must equal the end of i's body
        k = min(len(tail), len(next_body))
        j = min(len(next_head), len(parts[i][1]))
        if k == 0 or j == 0 or not np.array_equal(tail[:k], next_body[:k]) \
                or not np.array_equal(next_head[-j:], parts[i][1][-j:]):
            raise _SegmentSpliceError(f"segments {i} and {i + 1} disagree on their overlap")
    return np.concatenate([b for _, b, _ in parts])


def _decode_torchcodec(
    data: bytes, sr: int, mono: bool, max_duration_s: float | None, max_decode_bytes: int | None
) -> np.ndarray:
    from torchcodec.decoders import AudioDecoder

    decoder = AudioDecoder(data, sample_rate=sr, num_channels=1 if mono else None)
    # The header duration only sizes the parallel ranges; it is an estimate for some formats
    # (VBR MP3 without a length tag), so over-length files are judged on decoded samples
    # by _check_bounds, as vLLM's loader does, never on the header.
    header_s = decoder.metadata.duration_seconds_from_header
    begin_s = decoder.metadata.begin_stream_seconds_from_header
    budget_s = _decode_budget_s(sr, max_duration_s, max_decode_bytes)
    stop_s = None if budget_s is None else float(begin_s or 0.0) + budget_s + 1.0
    n = 1
    # Only a file that fits the budget is split: the ranges come from the header, so a header
    # longer than the budget would schedule decodes past it. Such a file takes the single
    # bounded decode below, which stops at the budget and rejects it.
    if _SEGMENT_MAX > 1 and header_s and begin_s is not None and (budget_s is None or header_s <= budget_s):
        n = max(1, min(_SEGMENT_MAX, int(header_s // _SEGMENT_TARGET_S)))
    if n > 1:
        try:
            y = _decode_torchcodec_segmented(data, sr, mono, n, header_s, float(begin_s), stop_s)
        except Exception as exc:  # noqa: BLE001 - any segment problem means: decode the normal way
            logger.warning("segmented decode fell back to a full decode (%s: %s)", type(exc).__name__, str(exc)[:120])
        else:
            _check_bounds(y.size, 1, sr, max_duration_s, max_decode_bytes)
            return y
    # (channels, num_samples), float32 in [-1, 1]; bounded by the budget, never by EOF alone
    samples = decoder.get_samples_played_in_range(0.0, stop_s).data
    _check_bounds(samples.shape[-1], samples.shape[0], sr, max_duration_s, max_decode_bytes)
    return _to_mono(samples)


def load_audio_b10(
    path: BytesIO | Path | str,
    *,
    sr: float | None = 22050,
    mono: bool = True,
    max_duration_s: float | None = None,
    max_decode_bytes: int | None = None,
) -> tuple[np.ndarray, int]:
    assert sr is not None, "the transcription path always passes the model sample rate"
    if not mono:
        raise ValueError("b10_decode returns mono only; the transcription path is mono")
    data = _read_bytes(path)
    check_caller_audio(data)
    y = _decode_torchcodec(data, int(sr), mono, max_duration_s, max_decode_bytes)
    return y, int(sr)
