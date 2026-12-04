"""Equivalence tests for the chunked-request audio preparation (MOSS_PREP_*).

Ported from moss_longform (PR #1337 head 216e0a1). The fast path must send SGLang Omni the same
samples and the same chunk boundaries as a plain sequential decode: ``_bounds_ref`` (chunking.bounds
as of vv_longform 30673c1) and ``audio.decode`` + ``audio.to_wav`` are the references.
"""

from __future__ import annotations

import asyncio
import base64
import os
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest
from aiohttp import ClientSession, FormData, web
from aiohttp.test_utils import TestServer

from moss_longform import audio, chunking
from moss_longform.config import Settings, load
from moss_longform.server import Proxy, parse_multipart

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg missing")


def _bounds_ref(pcm, sample_rate, chunk_s, search_s):
    """chunking.bounds as of 30673c1 (whole-file float32 copy)."""
    n = int(pcm.shape[0])
    step = int(chunk_s * sample_rate)
    if chunk_s <= 0 or n <= step:
        return [(0, n)]
    frame = max(1, int(chunking.FRAME_S * sample_rate))
    search = int(max(0.0, search_s) * sample_rate)
    x = pcm.astype(np.float32)
    cuts = [0]
    while n - cuts[-1] > step:
        target = cuts[-1] + step
        lo = max(cuts[-1] + frame, target - search)
        hi = min(n - frame, target + search)
        cut = target
        if hi > lo:
            starts = np.arange(lo, hi - frame + 1, frame // 2 or 1)
            if starts.size:
                energy = np.array([float(np.mean(x[s : s + frame] ** 2)) for s in starts])
                cut = int(starts[int(np.argmin(energy))] + frame // 2)
        cut = min(max(cut, cuts[-1] + 1), n)
        cuts.append(cut)
    if len(cuts) > 1 and n - cuts[-1] < step * 0.1:
        cuts.pop()
    cuts.append(n)
    return list(zip(cuts[:-1], cuts[1:]))


def _speechy(seconds: float, rate: int = 16000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * rate)) / rate
    env = (0.5 + 0.5 * np.sin(0.7 * t)) * ((t % 13) > 1.2)
    x = 0.3 * np.sin(2 * np.pi * (200 + 50 * np.sin(0.3 * t)) * t) * env + 0.05 * rng.standard_normal(t.size)
    return (np.clip(x, -1, 1) * 32767).astype(np.int16)


_NOISY = ("aevalsrc='0.3*sin(2*PI*(200+50*sin(0.3*t))*t)*(0.5+0.5*sin(0.7*t))*gt(mod(t\\,13)\\,1.2)"
          "+0.05*(random(0)-0.5)':s=44100:d={d}")


def _m4a(seconds: float, pns: bool) -> bytes:
    """AAC-LC m4a (moov at the end) of gated tones over low noise; ffmpeg's encoder codes some of
    the noise with PNS unless told not to."""
    fd, path = tempfile.mkstemp(suffix=".m4a")  # mp4 muxing needs a seekable output
    os.close(fd)
    try:
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "lavfi", "-i", _NOISY.format(d=seconds),
                        "-c:a", "aac", "-b:a", "96k", "-aac_pns", "1" if pns else "0", "-y", path],
                       check=True)  # fmt: skip
        with open(path, "rb") as f:
            return f.read()
    finally:
        os.unlink(path)


@pytest.fixture(scope="module")
def m4a_plain():
    return _m4a(260, pns=False)


@pytest.fixture(scope="module")
def m4a_pns():
    return _m4a(260, pns=True)


def _decode_long(data: bytes, **kw):
    async def go():
        with ThreadPoolExecutor(5) as pool:
            return await audio.decode_long(data, pool, **{"workers": 4, "min_seg_s": 60.0, **kw})

    return asyncio.run(go())


def test_wav_b64_matches_to_wav():
    rng = np.random.default_rng(1)
    for n in (0, 1, 2, 3, 4097, 24000 * 7 + 5):
        pcm = rng.integers(-32768, 32767, n, dtype=np.int16)
        assert audio.wav_b64(pcm) == base64.b64encode(audio.to_wav(pcm))
        assert audio.wav_header(n) == audio.to_wav(pcm)[:44]
    big = rng.integers(-32768, 32767, 24000 * 100, dtype=np.int16)
    a, b = 12345, 24000 * 61 + 7  # a non-contiguous-origin slice, as chunks are
    assert (audio.WAV_URI_PREFIX + audio.wav_b64(big[a:b])).decode() == audio.wav_data_uri(big[a:b])


def test_bounds_match_reference():
    rng = np.random.default_rng(2)
    cases = [(_speechy(1900, seed=3), 24000, 300, 20.0), (_speechy(700, seed=4), 24000, 60, 5.0),
             (rng.integers(-3000, 3000, 24000 * 400, dtype=np.int16), 24000, 120, 20.0),
             (_speechy(95, 16000), 16000, 30, 5.0), (_speechy(50, 16000), 16000, 30, 0.0)]  # fmt: skip
    for pcm, rate, chunk_s, search_s in cases:
        assert chunking.bounds(pcm, rate, chunk_s, search_s) == _bounds_ref(pcm, rate, chunk_s, search_s)


@needs_ffmpeg
def test_parallel_decode_is_sample_identical(m4a_plain):
    ref = asyncio.run(audio.decode(m4a_plain))
    pcm, info = _decode_long(m4a_plain)
    assert (info.mode, info.n_segments, info.seam_mismatch) == ("parallel", 4, 0)
    assert pcm.dtype == ref.dtype and np.array_equal(pcm, ref)


@needs_ffmpeg
def test_seam_mismatch_falls_back_to_sequential(m4a_plain):
    ref = asyncio.run(audio.decode(m4a_plain))
    # Without a pre-roll each segment's first AAC frame has no overlap-add partner: seams differ.
    pcm, info = _decode_long(m4a_plain, preroll_s=0.0)
    assert info.mode == "fallback" and info.seam_mismatch == 3
    assert np.array_equal(pcm, ref)
    loose, info = _decode_long(m4a_plain, preroll_s=0.0, fallback=False)
    assert info.mode == "loose" and loose.shape == ref.shape and not np.array_equal(loose, ref)


@needs_ffmpeg
def test_pns_aac_known_difference(m4a_pns):
    """Documented gap: ffmpeg's AAC decoder draws PNS noise from a generator whose state carries
    across the whole stream, so a segment decode fills noise-substituted bands with a different
    noise realization. The seam check sees this only where PNS is active inside the overlap, so
    MOSS_PREP_PARALLEL=1 can send slightly different samples for PNS-coded AAC (hence default off)."""
    ref = asyncio.run(audio.decode(m4a_pns))
    pcm, info = _decode_long(m4a_pns)
    assert pcm.shape == ref.shape
    if info.mode == "parallel":  # check passed; any difference is the PNS noise only
        diff = np.flatnonzero(pcm != ref)
        assert diff.size < 1e-3 * ref.size


@needs_ffmpeg
def test_short_or_disabled_decode_is_sequential(m4a_plain):
    ref = asyncio.run(audio.decode(m4a_plain))
    for kw in ({"min_parallel_s": 300.0}, {"parallel": False}, {"min_seg_s": 200.0}):
        pcm, info = _decode_long(m4a_plain, **kw)
        assert (info.mode, info.n_segments) == ("seq", 1) and np.array_equal(pcm, ref)


@pytest.mark.parametrize("fallback", [True, False])
def test_failed_segment_stops_and_awaits_siblings(monkeypatch, fallback):
    """A segment that fails ends every other decode job before decode_long raises (synthetic
    ffmpeg stand-in: the failing segment errors at once, the others run until cancelled)."""
    lock = threading.Lock()
    running = set()

    def fake_decode(path, sample_rate, ss=0.0, t=None, cancel=None):
        with lock:
            running.add(ss)
        try:
            if ss == 63.0:  # segment 1 of starts [0, 65, 130, 195] with the 2 s pre-roll
                raise audio.AudioError("ffmpeg decode failed: synthetic")
            deadline = time.monotonic() + 5.0
            while not (cancel is not None and cancel.cancelled) and time.monotonic() < deadline:
                time.sleep(0.01)
            raise audio.AudioError("decode cancelled")
        finally:
            with lock:
                running.discard(ss)

    monkeypatch.setattr(audio, "_decode_file", fake_decode)
    monkeypatch.setattr(audio, "probe_duration_s", lambda path: 260.0)
    t0 = time.monotonic()
    with pytest.raises(audio.AudioError, match="synthetic"):
        _decode_long(b"not audio", fallback=fallback)
    assert time.monotonic() - t0 < 4.0
    assert not running


def test_prep_knobs(monkeypatch):
    for k in ("MOSS_PREP_PARALLEL", "MOSS_PREP_THREADS", "MOSS_PREP_SEAM_FALLBACK", "MOSS_PREP_MIN_SEG_S"):
        monkeypatch.delenv(k, raising=False)
    s = load()
    assert not s.prep_parallel and s.prep_seam_fallback and s.prep_threads == 4 and s.prep_min_seg_s == 120.0
    monkeypatch.setenv("MOSS_PREP_PARALLEL", "1")
    assert load().prep_parallel


@needs_ffmpeg
@pytest.mark.parametrize("parallel", [True, False])
def test_chunked_requests_carry_reference_chunks(m4a_plain, parallel, capsys):
    """Each chunk request carries the reference decode's samples between the reference cut points
    as a 16 kHz WAV, with the client's fields kept and response_format=json."""
    files: list[bytes] = []
    fields: list[dict] = []

    async def transcriptions(request):
        up = parse_multipart(await request.read(), request.headers["Content-Type"])
        files.append(up.file)
        fields.append(up.fields)
        return web.json_response({"text": "[0.00][S01]x[1.00]"})

    async def go():
        app = web.Application(client_max_size=1 << 30)
        app.router.add_post("/v1/audio/transcriptions", transcriptions)
        up = TestServer(app)
        await up.start_server()
        u = str(up.make_url("")).rstrip("/")
        s = replace(Settings(), upstream=u, chunk_s=60.0, cut_search_s=5.0, speaker_link="none",
                    prep_min_seg_s=60.0, prep_parallel=parallel)  # fmt: skip
        px = TestServer(Proxy(s).app())
        await px.start_server()
        try:
            async with ClientSession() as c:
                form = FormData()
                form.add_field("model", "moss")
                form.add_field("language", "en")
                form.add_field("file", m4a_plain, filename="a.m4a", content_type="audio/mp4")
                async with c.post(str(px.make_url("/v1/audio/transcriptions")), data=form) as r:
                    assert r.status == 200, await r.text()
        finally:
            await px.close()
            await up.close()

    asyncio.run(go())
    ref = asyncio.run(audio.decode(m4a_plain))
    cuts = _bounds_ref(ref, audio.SAMPLE_RATE, 60.0, 5.0)
    assert len(files) == len(cuts) == 5
    assert set(files) == {audio.to_wav(ref[a:b]) for a, b in cuts}  # requests run concurrently
    assert all(f == {"model": "moss", "language": "en", "response_format": "json"} for f in fields)
    line = [x for x in capsys.readouterr().out.splitlines() if x.startswith("timing ")][0]
    assert f"prep_mode={'parallel' if parallel else 'seq'}" in line and "n_chunks=5" in line


@needs_ffmpeg
@pytest.mark.parametrize("parallel", [False, True])
def test_capped_decode_matches_uncapped_below_the_limit(m4a_plain, parallel):
    ref = asyncio.run(audio.decode(m4a_plain))
    pcm, _ = _decode_long(m4a_plain, parallel=parallel, max_s=300.0)
    assert np.array_equal(pcm, ref)


@needs_ffmpeg
@pytest.mark.parametrize("parallel", [False, True])
def test_decode_without_a_duration_stops_at_the_limit(m4a_plain, parallel, monkeypatch):
    """No probe duration (a header ffprobe cannot read): every ffmpeg process stops just past
    max_s, so the decode never holds more than the limit before the 413."""
    sizes = []
    real = audio._decode_file

    def spy(*a, **kw):
        out = real(*a, **kw)
        sizes.append(out.shape[0])
        return out

    monkeypatch.setattr(audio, "_decode_file", spy)
    monkeypatch.setattr(audio, "probe_duration_s", lambda path: None)
    with pytest.raises(audio.AudioTooLong) as exc:
        _decode_long(m4a_plain, parallel=parallel, max_s=100.0)
    assert not exc.value.exact and exc.value.duration_s <= 100.0 + audio.DECODE_MARGIN_S
    assert sizes and max(sizes) <= (100.0 + audio.DECODE_MARGIN_S) * audio.SAMPLE_RATE


@needs_ffmpeg
def test_probed_duration_over_the_limit_skips_the_decode(m4a_plain, monkeypatch):
    monkeypatch.setattr(audio, "_decode_file", lambda *a, **kw: pytest.fail("decoded"))
    with pytest.raises(audio.AudioTooLong) as exc:
        _decode_long(m4a_plain, parallel=True, max_s=100.0)
    assert exc.value.exact and exc.value.duration_s > 250
