"""CPU-only tests for the moss_longform proxy against a fake SGLang Omni upstream.

Run from the preset dir: ``PYTHONPATH=packages python3 -m pytest packages/moss_longform/tests -q``
(needs aiohttp, numpy, pytest and an ffmpeg binary).
"""

from __future__ import annotations

import asyncio
import io
import os
import re
import shutil
import subprocess
import tempfile
import time
import wave
from dataclasses import replace

import numpy as np
import pytest
from aiohttp import FormData, web
from aiohttp.test_utils import TestServer

from moss_longform import audio, server, transcript
from moss_longform.config import Settings, load
from moss_longform.server import (Budget, Proxy, Timing, Upload, UpstreamError, build_multipart,
                                  parse_multipart)

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg missing")

# b10-bench's diarized-transcription parser (python/b10-bench stt/diarization.py parse_segments):
# a segment without a ``speaker`` key whose text starts with [S<n>] is that speaker's.
_B10_SPEAKER_TAG = re.compile(r"^\s*\[S(\d+)\]\s*")


def tone(seconds: float, rate: int = 16000) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    x = 0.3 * np.sin(2 * np.pi * 220 * t)
    x[(t % 10) > 9] = 0.0  # one second of silence every 10 s
    return (x * 32767).astype(np.int16)


def flac(pcm: np.ndarray, rate: int = 16000) -> bytes:
    """FLAC written to a seekable file (as b10-bench's soundfile encode is), so the STREAMINFO
    header carries the sample count ffprobe reads."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "a.flac")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "s16le", "-ar", str(rate), "-ac", "1", "-i", "-",
                        "-y", path], input=pcm.tobytes(), check=True)  # fmt: skip
        with open(path, "rb") as f:
            return f.read()


class FakeOmni:
    """Records transcription requests and replies like MOSS on SGLang Omni: two segments per
    request in the raw ``[t][Sxx]text[t]`` format (json), or SGLang Omni's verbose_json."""

    def __init__(self, status: int = 200):
        self.bodies: list[bytes] = []
        self.uploads = []
        self.status = status

    def app(self) -> web.Application:
        app = web.Application(client_max_size=1 << 30)
        app.router.add_get("/v1/models", lambda r: web.json_response({"data": [{"id": "moss"}]}))
        app.router.add_get("/health", lambda r: web.json_response({"status": "ok"}))
        app.router.add_post("/v1/audio/transcriptions", self.transcriptions)
        app.router.add_post("/v1/echo", self.echo)
        return app

    async def echo(self, request):
        body = await request.read()
        self.bodies.append(body)
        return web.Response(body=body, content_type="application/octet-stream")

    async def transcriptions(self, request):
        body = await request.read()
        self.bodies.append(body)
        up = parse_multipart(body, request.headers["Content-Type"])
        self.uploads.append(up)
        if self.status != 200:
            return web.json_response({"detail": "boom"}, status=self.status)
        if up.file[:4] == b"RIFF":
            with wave.open(io.BytesIO(up.file)) as w:
                dur = w.getnframes() / w.getframerate()
        else:
            dur = audio.flac_duration_s(up.file) or audio.probe_bytes_duration_s(up.file) or 0.0
        half = round(dur / 2, 2)
        raw = f"[0.00][S01]hello[{half:.2f}][{half:.2f}][S02]world[{dur:.2f}]<|im_end|>"
        if up.fields.get("response_format") == "verbose_json":
            return web.json_response({"task": "transcribe", "text": raw, "segments": [
                {"id": 0, "start": 0.0, "end": half, "text": "[S01]hello"},
                {"id": 1, "start": half, "end": dur, "text": "[S02]world"}]})  # fmt: skip
        return web.json_response({"text": raw, "usage": None})


def run(coro):
    return asyncio.run(coro)


async def _with_servers(settings_kw, fn, fake: FakeOmni | None = None, tokenizer=None):
    fake = fake or FakeOmni()
    up = TestServer(fake.app())
    await up.start_server()
    s = replace(Settings(), upstream=str(up.make_url("")).rstrip("/"), **settings_kw)
    proxy = TestServer(Proxy(s, tokenizer=tokenizer).app())
    await proxy.start_server()
    import aiohttp

    try:
        async with aiohttp.ClientSession() as client:
            return await fn(client, str(proxy.make_url("")).rstrip("/"), fake)
    finally:
        await proxy.close()
        await up.close()


def form(data: bytes, fmt: str | None = None, **fields) -> FormData:
    f = FormData()
    f.add_field("model", "OpenMOSS-Team/MOSS-Transcribe-Diarize")
    if fmt:
        f.add_field("response_format", fmt)
    for k, v in fields.items():
        f.add_field(k, v)
    f.add_field("file", data, filename="audio.flac", content_type="audio/flac")
    return f


class WordTokenizer:
    """Stands in for the checkpoint tokenizer: one token per character."""

    class _Enc:
        def __init__(self, n):
            self.ids = list(range(n))

    def encode(self, text, add_special_tokens=False):
        return self._Enc(len(text))


def timing_line(capsys) -> str:
    return [x for x in capsys.readouterr().out.splitlines() if x.startswith("timing ")][0]


# --- config ----------------------------------------------------------------------------------


def test_defaults_are_single_pass(monkeypatch):
    for k in ("MOSS_CHUNK_S", "MOSS_MAX_TOKENS_PER_S", "MOSS_LINK", "MOSS_PREP_PARALLEL"):
        monkeypatch.delenv(k, raising=False)
    s = load()
    assert s.chunk_s == 0 and s.max_tokens_per_s is None and not s.link_embed and not s.prep_parallel
    assert s.upstream == "http://127.0.0.1:8001" and s.listen_port == 8000
    monkeypatch.setenv("MOSS_CHUNK_S", "300")
    assert load().effective_chunk_trigger_s == pytest.approx(330.0)


# --- multipart ---------------------------------------------------------------------------------


def test_multipart_roundtrip_keeps_binary_exact():
    blob = bytes(range(256)) * 50 + b"\r\n--\r\n\r\n"  # CRLFs and dashes inside the file
    body, ctype = build_multipart({"model": "m", "language": "en"}, blob, "a.wav", "audio/wav")
    up = parse_multipart(body, ctype)
    assert up.file == blob and up.fields == {"model": "m", "language": "en"}
    assert up.filename == "a.wav" and up.content_type == "audio/wav"


# --- passthrough -------------------------------------------------------------------------------


def test_models_and_health_passthrough():
    async def fn(client, base, fake):
        async with client.get(base + "/v1/models") as r:
            assert r.status == 200 and (await r.json())["data"][0]["id"] == "moss"
        async with client.get(base + "/health") as r:
            assert r.status == 200

    run(_with_servers({}, fn))


@needs_ffmpeg
@pytest.mark.parametrize("chunk_s", [0.0, 300.0])
def test_single_pass_forwards_body_unchanged(chunk_s, capsys):
    """Below the chunk trigger (or with chunking off) SGLang Omni gets the client's bytes."""
    data = flac(tone(25))
    sent = []

    async def fn(client, base, fake):
        f = form(data, "verbose_json")
        async with client.post(base + "/v1/audio/transcriptions", data=f) as r:
            assert r.status == 200
            out = await r.json()
        sent.append(out)
        return fake

    fake = run(_with_servers({"chunk_s": chunk_s, "speaker_link": "none"}, fn, tokenizer=WordTokenizer()))
    assert len(fake.uploads) == 1
    up = fake.uploads[0]
    assert up.file == data and "max_new_tokens" not in up.fields
    assert up.fields["response_format"] == "verbose_json"
    assert sent[0]["segments"][0]["text"] == "[S01]hello"  # upstream reply returned as is
    line = timing_line(capsys)
    assert "n_chunks=1" in line and "max_new_tokens=5120" in line and "max_new_tokens_src=server" in line
    assert "audio_s=25.0" in line and "n_cap=0" in line and "completion_tokens=na" not in line


@needs_ffmpeg
@pytest.mark.parametrize("chunk_s", [0.0, 300.0])
def test_single_pass_rule_adds_max_new_tokens_and_client_value_wins(chunk_s, capsys):
    """With chunking off the duration comes from the probe, which the rule must wait for."""
    data = flac(tone(25))

    async def fn(client, base, fake):
        async with client.post(base + "/v1/audio/transcriptions", data=form(data)) as r:
            assert r.status == 200
        async with client.post(base + "/v1/audio/transcriptions", data=form(data, max_new_tokens="777")) as r:
            assert r.status == 200
        return fake

    fake = run(_with_servers({"chunk_s": chunk_s, "max_tokens_per_s": 12.0, "max_tokens_base": 256,
                              "speaker_link": "none"}, fn))
    assert fake.uploads[0].fields["max_new_tokens"] == str(12 * 25 + 256)
    assert fake.uploads[0].file == data
    assert fake.bodies[1] != fake.bodies[0] and fake.uploads[1].fields["max_new_tokens"] == "777"


@needs_ffmpeg
@pytest.mark.parametrize("chunk_s", [0.0, 10.0])
def test_client_max_new_tokens_is_capped(chunk_s, capsys):
    data = flac(tone(25))

    async def fn(client, base, fake):
        for v in ("999999999", "1000"):
            async with client.post(base + "/v1/audio/transcriptions", data=form(data, max_new_tokens=v)) as r:
                assert r.status == 200
        return fake

    fake = run(_with_servers({"chunk_s": chunk_s, "cut_search_s": 0.0, "max_tokens_cap": 4096,
                              "speaker_link": "none"}, fn))  # fmt: skip
    sent = [u.fields["max_new_tokens"] for u in fake.uploads]
    n = len(sent) // 2
    assert sent == ["4096"] * n + ["1000"] * n


# --- chunked -----------------------------------------------------------------------------------


@needs_ffmpeg
def test_chunked_verbose_json_matches_b10_bench_parser(capsys):
    data = flac(tone(95))

    async def fn(client, base, fake):
        async with client.post(base + "/v1/audio/transcriptions",
                               data=form(data, "verbose_json", language="en", prompt="p")) as r:  # fmt: skip
            assert r.status == 200, await r.text()
            return fake, await r.json()

    fake, out = run(_with_servers({"chunk_s": 30.0, "cut_search_s": 5.0, "speaker_link": "none"}, fn,
                                  tokenizer=WordTokenizer()))  # fmt: skip
    assert len(fake.uploads) == 4  # cuts near 29, 59, 89 s; 6 s tail kept
    for up in fake.uploads:
        assert up.fields == {"model": "OpenMOSS-Team/MOSS-Transcribe-Diarize", "language": "en", "prompt": "p",
                             "response_format": "json"}  # fmt: skip
        assert up.file[:4] == b"RIFF"
        with wave.open(io.BytesIO(up.file)) as w:
            assert w.getframerate() == 16000 and w.getnchannels() == 1
    assert sum(len(up.file) - 44 for up in fake.uploads) == 2 * 95 * 16000
    segs = out["segments"]
    assert len(segs) == 8 and out["duration"] == pytest.approx(95, abs=0.05)
    assert segs[-1]["end"] == pytest.approx(95, abs=0.1)
    assert all(segs[i]["start"] <= segs[i + 1]["start"] for i in range(len(segs) - 1))
    assert all("speaker" not in s for s in segs)
    tags = [_B10_SPEAKER_TAG.match(s["text"]).group(1) for s in segs]
    assert tags[:2] == ["0101", "0102"] and tags[-1] == "0402"  # unlinked: chunk-local labels
    assert out["text"].startswith("[0.00][S0101]hello[")
    line = timing_line(capsys)
    assert "n_chunks=4" in line and "link=none" in line and "decode_ms=" in line
    # one budget per chunk at the server default (each chunk < 512 s -> 5120)
    assert "max_new_tokens=20480" in line and "n_cap=0" in line


@needs_ffmpeg
def test_chunked_json_raw_format_and_budget_rule(capsys):
    data = flac(tone(60))

    async def fn(client, base, fake):
        async with client.post(base + "/v1/audio/transcriptions", data=form(data)) as r:
            assert r.status == 200
            return fake, await r.json()

    kw = {"chunk_s": 30.0, "cut_search_s": 0.0, "speaker_link": "none", "max_tokens_per_s": 2.0,
          "max_tokens_base": 0}  # fmt: skip
    fake, out = run(_with_servers(kw, fn, tokenizer=WordTokenizer()))
    assert [int(u.fields["max_new_tokens"]) for u in fake.uploads] == [256, 256]  # floor at MIN_MAX_TOKENS
    assert set(out) == {"text", "usage"}
    segs = transcript.parse(out["text"])
    assert [s.speaker for s in segs] == ["S0101", "S0102", "S0201", "S0202"]
    assert segs[2].start == pytest.approx(30.0, abs=0.01)  # second chunk starts at 30 s
    line = timing_line(capsys)
    # completion ~41 chars per chunk vs 256-token budget: no cap hit
    assert "n_chunks=2" in line and "max_new_tokens=512" in line and "max_new_tokens_src=rule" in line


@needs_ffmpeg
def test_cap_hit_is_counted(capsys):
    data = flac(tone(60))

    async def fn(client, base, fake):
        async with client.post(base + "/v1/audio/transcriptions", data=form(data, max_new_tokens="5")) as r:
            assert r.status == 200

    run(_with_servers({"chunk_s": 30.0, "cut_search_s": 0.0, "speaker_link": "none"}, fn,
                      tokenizer=WordTokenizer()))  # fmt: skip
    line = timing_line(capsys)
    assert "n_cap=2" in line and "max_new_tokens_src=client" in line


@needs_ffmpeg
def test_upstream_error_is_returned():
    data = flac(tone(70))

    async def fn(client, base, fake):
        async with client.post(base + "/v1/audio/transcriptions", data=form(data)) as r:
            assert r.status == 500
            assert (await r.json())["detail"] == "boom"

    run(_with_servers({"chunk_s": 30.0, "speaker_link": "none"}, fn, fake=FakeOmni(status=500)))


def _chunk_proxy(**kw) -> Proxy:
    return Proxy(replace(Settings(), upstream="http://127.0.0.1:9", chunk_s=30.0, cut_search_s=0.0,
                         speaker_link="none", **kw))  # fmt: skip


def test_a_failed_chunk_cancels_its_siblings_before_the_error_returns():
    """Chunk 0 fails at once while chunks 1-2 are still in their upstream request: the error
    must not leave them running against the engine after the client has its 500."""
    pcm = tone(90)
    started, cancelled = [], []

    async def go():
        proxy = _chunk_proxy()

        async def post(data, content_type, t):
            i = len(started)
            started.append(i)
            if i == 0:
                await asyncio.sleep(0.05)
                return 500, b'{"detail": "boom"}', "application/json"
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                cancelled.append(i)
                raise
            return 200, b'{"text": ""}', "application/json"

        proxy._post_transcription = post
        t = Timing("transcriptions")
        with pytest.raises(UpstreamError):
            await asyncio.wait_for(proxy._run_chunks(Upload({}, b""), pcm, 90.0, t), 10)
        assert sorted(cancelled) == [1, 2]
        assert [x for x in asyncio.all_tasks() if x is not asyncio.current_task()] == []

    run(go())


def test_chunks_are_encoded_only_once_they_hold_an_inflight_slot(monkeypatch):
    """At most ``max_inflight_chunks`` chunk WAV bodies exist at once: a chunk encodes after it
    takes its slot, not while it waits for one."""
    pcm = tone(120)
    events = []
    real = audio.to_wav

    def to_wav(x, *a, **kw):
        events.append("encode")
        return real(x, *a, **kw)

    monkeypatch.setattr(audio, "to_wav", to_wav)

    async def go():
        proxy = _chunk_proxy(max_inflight_chunks=1)

        async def post(data, content_type, t):
            await asyncio.sleep(0.05)
            events.append("done")
            return 200, b'{"text": "[0.00][S01]hi[1.00]"}', "application/json"

        proxy._post_transcription = post
        return await proxy._run_chunks(Upload({}, b""), pcm, 120.0, Timing("transcriptions"))

    run(go())
    assert events == ["encode", "done"] * 4


def test_missing_file_is_400():
    async def fn(client, base, fake):
        f = FormData()
        f.add_field("model", "m")
        f.add_field("x", b"y", filename="x")  # force multipart
        async with client.post(base + "/v1/audio/transcriptions", data=f) as r:
            assert r.status == 400

    run(_with_servers({}, fn))


@needs_ffmpeg
@pytest.mark.parametrize("header_duration", [True, False])
def test_audio_over_max_audio_s_is_413(header_duration, monkeypatch, capsys):
    decodes = []
    real = audio.decode_long

    async def decode_long(*a, **kw):
        decodes.append(1)
        return await real(*a, **kw)

    monkeypatch.setattr(audio, "decode_long", decode_long)
    if not header_duration:
        monkeypatch.setattr(audio, "fast_duration_s", lambda data: None)
    data = flac(tone(70))

    async def fn(client, base, fake):
        async with client.post(base + "/v1/audio/transcriptions", data=form(data)) as r:
            assert r.status == 413
            assert "MOSS_MAX_AUDIO_S" in (await r.json())["error"]["message"]
        assert fake.bodies == []

    run(_with_servers({"chunk_s": 30.0, "speaker_link": "none", "max_audio_s": 60.0}, fn))
    assert decodes == ([1] if not header_duration else [])
    assert "status=413" in timing_line(capsys)


def test_decodes_are_bounded_by_max_concurrent_decodes(monkeypatch):
    active, peak = [0], [0]

    async def decode_long(*a, **kw):
        active[0] += 1
        peak[0] = max(peak[0], active[0])
        await asyncio.sleep(0.05)
        active[0] -= 1
        return np.zeros(16000, dtype=np.int16), audio.DecodeInfo()

    monkeypatch.setattr(audio, "decode_long", decode_long)

    async def go():
        proxy = _chunk_proxy(max_concurrent_decodes=2)
        await asyncio.gather(*(proxy._decode(b"x", Timing("transcriptions")) for _ in range(5)))

    run(go())
    assert peak[0] == 2


def test_multipart_rejects_short_boundary_and_too_many_parts():
    with pytest.raises(audio.AudioError, match="boundary"):
        parse_multipart(b"--a\r\n\r\nx\r\n--a--\r\n", "multipart/form-data; boundary=a")
    b = "b" * 16
    part = f'--{b}\r\nContent-Disposition: form-data; name="k"\r\n\r\nv\r\n'.encode()
    ok = part * 64 + f"--{b}--\r\n".encode()
    assert parse_multipart(ok, f"multipart/form-data; boundary={b}").fields == {"k": "v"}
    with pytest.raises(audio.AudioError, match="parts"):
        parse_multipart(part + ok, f"multipart/form-data; boundary={b}")


def test_multipart_accepts_real_client_boundaries():
    # httpx (OpenAI SDK) / requests: 32 hex; aiohttp: 32 hex; curl: 24 dashes + 16+ hex.
    for b in ("0" * 32, "------------------------d74496d66958873e"):
        body, _ = build_multipart({"model": "m"}, b"RIFF", "a.wav", "audio/wav")
        body = body.replace(body[2:body.index(b"\r\n")], b.encode())
        up = parse_multipart(body, f"multipart/form-data; boundary={b}")
        assert up.file == b"RIFF" and up.fields == {"model": "m"}


# --- transcript parsing ------------------------------------------------------------------------


def test_parse_card_example():
    raw = ("[0.48][S01]Welcome everyone[1.66][12.26][S02]The new transcription pipeline is ready for "
           "evaluation[13.81][14.36][S01]Great, include the diarization results in the report[18.76]<|im_end|>")
    segs = transcript.parse(raw)
    assert [(s.start, s.end, s.speaker) for s in segs] == [(0.48, 1.66, "S01"), (12.26, 13.81, "S02"),
                                                           (14.36, 18.76, "S01")]  # fmt: skip
    assert segs[1].text == "The new transcription pipeline is ready for evaluation"
    assert transcript.to_raw(segs) == transcript.clean(raw)


def test_parse_truncated_reply_keeps_tail_words():
    segs = transcript.parse("[0.00][S01]one two[2.00][2.50][S02]three fo", length=30.0)
    assert [(s.speaker, s.text) for s in segs] == [("S01", "one two"), ("unknown", "three fo")]
    assert segs[1].start == 2.0 and segs[1].end == 30.0
    assert transcript.parse("no markup at all", 5.0)[0].speaker == "unknown"
    assert transcript.parse("") == [] and transcript.parse("<|im_end|>") == []


# SGLang Omni v0.1.2's segment regex, which parse must agree with on every reply.
_OMNI_SEGMENT_RE = re.compile(
    r"\[(?P<start>\d+(?:\.\d+)?)\]\s*\[(?P<speaker>S\d{2,})\](?P<text>.*?)\s*\[(?P<end>\d+(?:\.\d+)?)\]"
    r"(?=\s*(?:\[\d+(?:\.\d+)?\]\s*\[S\d{2,}\]|$))",
    re.DOTALL,
)


def test_parse_matches_omni_segment_regex():
    replies = [
        "[0.48][S01]Welcome everyone[1.66][12.26][S02]The new pipeline [3] is ready[13.81]",
        "[0.0] [S01] spaced  [1.0]\n[1.5]\t[S02]next[2.0] ",
        "[1][S01]a[2]b[3][4][S02]c[5]",  # inner time tag not followed by a header stays in the text
        "[1][S01]a[2][S02]b",  # a header right after a time tag is not a closing tag
        "[1][S01][2][S01]x[3]",
        "lead [1][S01]a[2][x][S03]tail[9]",
        "[1][S01][S02]a[2]",
        "[1][S01]a[2.5][3][S1]b[4]",
    ]
    rng = np.random.default_rng(0)
    pieces = ["[1]", "[2.5]", "[S01]", "[S1]", " ", "\n", "a", "[", "]", "<|im_end|>"]
    replies += ["".join(rng.choice(pieces, rng.integers(0, 14))) for _ in range(20000)]
    for raw in replies:
        s = transcript.clean(raw)
        want = [(float(m["start"]), m["speaker"], m["text"].strip(), float(m["end"]))
                for m in _OMNI_SEGMENT_RE.finditer(s)]  # fmt: skip
        got = [(g.start, g.speaker, g.text, g.end) for g in transcript.parse(raw) if g.speaker != "unknown"]
        assert got == [(a, spk, txt, max(a, b)) for a, spk, txt, b in want], raw


def test_parse_is_linear_on_adversarial_reply():
    raw = "[1][S01]x" * 20000  # ~40 s with SGLang Omni's regex
    t0 = time.perf_counter()
    segs = transcript.parse(raw, 30.0)
    assert time.perf_counter() - t0 < 1.0
    assert [(s.speaker, s.text) for s in segs] == [("unknown", " ".join(["x"] * 20000))]


def test_verbose_json_untagged_segment_has_no_tag():
    segs = [transcript.Segment(0, 1, "S01", "a"), transcript.Segment(1, 2, "unknown", "b")]
    out = transcript.to_verbose_json(segs, 2.0, None)
    assert [s["text"] for s in out["segments"]] == ["[S01]a", "b"]
    assert _B10_SPEAKER_TAG.match(out["segments"][1]["text"]) is None


# --- in-process duration probe -------------------------------------------------------------------


def _encode(pcm: np.ndarray, fmt: str, seekable: bool = True) -> bytes:
    if not seekable:
        return subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "s16le", "-ar", "16000", "-ac", "1", "-i", "-",
                               "-f", fmt, "-"], input=pcm.tobytes(), capture_output=True, check=True).stdout  # fmt: skip
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, f"a.{fmt}")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "s16le", "-ar", "16000", "-ac", "1", "-i", "-",
                        "-y", path], input=pcm.tobytes(), check=True)  # fmt: skip
        with open(path, "rb") as f:
            return f.read()


@needs_ffmpeg
@pytest.mark.parametrize("fmt,seekable", [("wav", True), ("flac", True)])
def test_fast_duration_needs_no_subprocess(fmt, seekable, monkeypatch):
    data = _encode(tone(37.5), fmt, seekable)

    def boom(*a, **k):
        raise AssertionError("ffprobe/temp file used")

    monkeypatch.setattr(audio, "probe_bytes_duration_s", boom)
    monkeypatch.setattr(audio, "_write_tmp", boom)
    assert audio.fast_duration_s(data) == pytest.approx(37.5, abs=0.06)


@needs_ffmpeg
def test_other_containers_are_probed_out_of_process(monkeypatch):
    data = _encode(tone(37.5), "m4a", True)
    calls = []
    real = audio.probe_bytes_duration_s
    monkeypatch.setattr(audio, "probe_bytes_duration_s", lambda d: calls.append(d) or real(d))
    assert audio.fast_duration_s(data) == pytest.approx(37.5, abs=0.06) and calls == [data]


@needs_ffmpeg
def test_piped_flac_without_sample_count_falls_back_to_ffprobe():
    """A FLAC encoded to a pipe has no total-sample count; its duration needs the fallback."""
    data = _encode(tone(37.5), "flac", seekable=False)
    assert audio.flac_duration_s(data) is None


def test_flac_header_parse_and_fallbacks(monkeypatch):
    assert audio.flac_duration_s(b"RIFF....") is None
    # STREAMINFO with total samples 0 (unknown, as a piped encode writes): no header duration
    info = bytearray(34)
    info[10], info[11], info[12] = 0x03, 0xE8, 0x00  # 16000 Hz in the top 20 bits
    assert audio.flac_duration_s(b"fLaC" + bytes([0x80, 0, 0, 34]) + bytes(info)) is None
    monkeypatch.setattr(audio, "probe_bytes_duration_s", lambda d: 12.0)
    assert audio.fast_duration_s(b"not audio") == 12.0  # last resort stays ffprobe


@needs_ffmpeg
def test_short_file_single_pass_skips_temp_file_and_forwards_same_bytes(monkeypatch, capsys):
    data = flac(tone(25))

    def boom(*a, **k):
        raise AssertionError("temp file or ffprobe on a file below the chunk trigger")

    monkeypatch.setattr(audio, "_write_tmp", boom)
    monkeypatch.setattr(audio, "probe_bytes_duration_s", boom)

    async def fn(client, base, fake):
        async with client.post(base + "/v1/audio/transcriptions", data=form(data, "verbose_json")) as r:
            assert r.status == 200
        return fake

    fake = run(_with_servers({"chunk_s": 300.0, "speaker_link": "none"}, fn))
    assert fake.uploads[0].file == data
    assert "audio_s=25.0" in timing_line(capsys)


def _parse_multipart_by_split(body: bytes, delim: bytes) -> Upload:
    """parse_multipart's earlier split-based loop, which the index-based one must match."""
    up = Upload(fields={}, file=None)
    for raw in body.split(delim)[1:]:
        if raw.startswith(b"--"):
            break
        raw = raw[2:] if raw.startswith(b"\r\n") else raw
        head, sep, data = raw.partition(b"\r\n\r\n")
        if not sep:
            continue
        if data.endswith(b"\r\n"):
            data = data[:-2]
        headers = {}
        for line in head.decode("utf-8", "replace").split("\r\n"):
            k, _, v = line.partition(":")
            headers[k.strip().lower()] = v.strip()
        disp = dict(server._PARAM.findall(";" + headers.get("content-disposition", "").split(";", 1)[-1]))
        name = disp.get("name")
        if name == "file":
            up.file = data
            up.filename = disp.get("filename") or "audio"
            up.content_type = headers.get("content-type", up.content_type)
        elif name:
            up.fields[name] = data.decode("utf-8", "replace").strip()
    return up


def test_parse_multipart_matches_split_parse():
    b = "x" * 16
    rng = np.random.default_rng(1)
    pieces = [f"--{b}".encode(), b"\r\n", b"\r\n\r\n", b"--", b"a", b"Content-Type: audio/wav",
              b'Content-Disposition: form-data; name="file"; filename="a.wav"',
              b'Content-Disposition: form-data; name="model"']  # fmt: skip
    for _ in range(20000):
        body = b"".join(rng.choice(pieces, rng.integers(0, 14)))
        got = parse_multipart(body, f"multipart/form-data; boundary={b}")
        assert got == _parse_multipart_by_split(body, f"--{b}".encode()), body


def test_body_over_max_body_is_413_and_full_body_budget_503s(monkeypatch):
    monkeypatch.setattr(server, "MAX_BODY", 400 * 1024)

    async def go():
        fake = FakeOmni()
        up = TestServer(fake.app())
        await up.start_server()
        proxy = Proxy(replace(Settings(), upstream=str(up.make_url("")).rstrip("/"), speaker_link="none",
                              max_buffered_body_mb=1, buffer_wait_s=0.1))  # fmt: skip
        srv = TestServer(proxy.app())
        await srv.start_server()
        import aiohttp

        try:
            url = str(srv.make_url("/v1/audio/transcriptions"))
            async with aiohttp.ClientSession() as client:
                async with client.post(url, data=form(b"\0" * (500 * 1024))) as r:
                    assert r.status == 413
                async with client.post(url, data=form(b"\0" * (100 * 1024))) as r:
                    assert r.status == 200
                assert proxy.body_budget.used == 0.0
                await proxy.body_budget.acquire(900 * 1024)  # other requests' bodies
                async with client.post(url, data=form(b"\0" * (100 * 1024))) as r:
                    assert r.status == 503  # 2 x 100 KB does not fit in the 124 KB left
                assert proxy.body_budget.used == 900 * 1024 and not proxy.body_budget._waiters
            assert len(fake.bodies) == 1
        finally:
            await srv.close()
            await up.close()

    run(go())


def test_passthrough_bodies_share_the_body_budget(monkeypatch):
    monkeypatch.setattr(server, "MAX_BODY", 400 * 1024)

    async def go():
        fake = FakeOmni()
        up = TestServer(fake.app())
        await up.start_server()
        proxy = Proxy(replace(Settings(), upstream=str(up.make_url("")).rstrip("/"), speaker_link="none",
                              max_buffered_body_mb=1, buffer_wait_s=0.1))  # fmt: skip
        srv = TestServer(proxy.app())
        await srv.start_server()
        import aiohttp

        try:
            url = str(srv.make_url("/v1/echo"))
            async with aiohttp.ClientSession() as client:
                async with client.post(url, data=b"\0" * (500 * 1024)) as r:
                    assert r.status == 413
                async def chunked():
                    for _ in range(5):
                        yield b"\1" * (100 * 1024)

                async with client.post(url, data=chunked()) as r:
                    assert r.status == 413  # no Content-Length: capped while reading
                async with client.post(url, data=b"x" * (200 * 1024)) as r:
                    assert r.status == 200 and await r.read() == b"x" * (200 * 1024)
                assert proxy.body_budget.used == 0.0
                await proxy.body_budget.acquire(900 * 1024)  # other requests' bodies
                async with client.post(url, data=b"y" * (200 * 1024)) as r:
                    assert r.status == 503  # 200 KB does not fit in the 124 KB left
                async with client.get(str(srv.make_url("/health"))) as r:
                    assert r.status == 200  # bodyless requests never wait on the budget
                assert proxy.body_budget.used == 900 * 1024 and not proxy.body_budget._waiters
            assert fake.bodies == [b"x" * (200 * 1024)]
        finally:
            await srv.close()
            await up.close()

    run(go())


def test_stalled_bodies_get_408_and_release_the_body_budget():
    async def go():
        fake = FakeOmni()
        up = TestServer(fake.app())
        await up.start_server()
        proxy = Proxy(replace(Settings(), upstream=str(up.make_url("")).rstrip("/"), speaker_link="none",
                              body_read_timeout_s=0.2))  # fmt: skip
        srv = TestServer(proxy.app())
        await srv.start_server()
        import aiohttp

        async def stalled():
            yield b"\1" * 1024
            await asyncio.sleep(5)  # a slow-drip caller holding its reservation
            yield b"\1"

        try:
            async with aiohttp.ClientSession() as client:
                for path in ("/v1/echo", "/v1/audio/transcriptions"):
                    async with client.post(str(srv.make_url(path)), data=stalled()) as r:
                        assert r.status == 408, path
                    assert proxy.body_budget.used == 0.0 and not proxy.body_budget._waiters
            assert fake.bodies == []
        finally:
            await srv.close()
            await up.close()

    run(go())


def test_gzip_bodies_reserve_and_cap_decoded_size(monkeypatch):
    import gzip

    monkeypatch.setattr(server, "MAX_BODY", 400 * 1024)

    async def go():
        fake = FakeOmni()
        up = TestServer(fake.app())
        await up.start_server()
        proxy = Proxy(replace(Settings(), upstream=str(up.make_url("")).rstrip("/"), speaker_link="none",
                              max_buffered_body_mb=1, buffer_wait_s=0.1))  # fmt: skip
        srv = TestServer(proxy.app())
        await srv.start_server()
        import aiohttp

        gz = {"Content-Encoding": "gzip"}
        try:
            echo, tx = str(srv.make_url("/v1/echo")), str(srv.make_url("/v1/audio/transcriptions"))
            async with aiohttp.ClientSession(auto_decompress=False) as client:
                async with client.post(echo, data=gzip.compress(b"\0" * (500 * 1024)), headers=gz) as r:
                    assert r.status == 413  # decoded size counts against MAX_BODY
                async with client.post(echo, data=gzip.compress(b"x" * (200 * 1024)), headers=gz) as r:
                    assert r.status == 200 and await r.read() == b"x" * (200 * 1024)
                assert proxy.body_budget.used == 0.0
                await proxy.body_budget.acquire(700 * 1024)
                async with client.post(echo, data=gzip.compress(b"y" * (200 * 1024)), headers=gz) as r:
                    assert r.status == 503  # reserves MAX_BODY, not the ~1 KB encoded length
                async with client.post(tx, data=gzip.compress(b"z" * 1024), headers=gz) as r:
                    assert r.status == 503  # reserves 2 * MAX_BODY
                assert proxy.body_budget.used == 700 * 1024 and not proxy.body_budget._waiters
            assert fake.bodies == [b"x" * (200 * 1024)]
        finally:
            await srv.close()
            await up.close()

    run(go())


def test_audio_budget_waits_in_order_and_frees_cancelled_waiters():
    async def go():
        b = Budget(100.0)
        await b.acquire(70.0)
        order = []

        async def take(name, s):
            await b.acquire(s)
            order.append(name)

        big = asyncio.ensure_future(take("big", 60.0))
        small = asyncio.ensure_future(take("small", 10.0))
        await asyncio.sleep(0.01)
        assert order == []  # small waits behind big (arrival order), though it would fit
        cancelled = asyncio.ensure_future(take("cancelled", 100.0))
        await asyncio.sleep(0.01)
        b.release(70.0)
        await asyncio.sleep(0.01)
        await asyncio.gather(big, small)
        assert order == ["big", "small"] and b.used == 70.0
        cancelled.cancel()
        await asyncio.gather(cancelled, return_exceptions=True)
        assert not b._waiters
        b.release(60.0)
        b.release(10.0)
        assert b.used == 0.0
        await b.acquire(80.0)
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(b.acquire(30.0), 0.05)
        assert b.used == 80.0 and not b._waiters

    run(go())


@needs_ffmpeg
@pytest.mark.parametrize("status", [200, 500])
def test_chunked_request_holds_its_decoded_length_until_it_ends(status):
    """A 70 s chunked request reserves MOSS_MAX_AUDIO_S before decoding, holds 70 s while its
    chunks generate and nothing once it returns, success or upstream error."""
    held = []

    class Watch(FakeOmni):
        async def transcriptions(self, request):
            held.append(proxy.audio_budget.used)
            return await super().transcriptions(request)

    async def go():
        nonlocal proxy
        fake = Watch(status)
        up = TestServer(fake.app())
        await up.start_server()
        proxy = Proxy(replace(Settings(), upstream=str(up.make_url("")).rstrip("/"), chunk_s=30.0,
                              speaker_link="none", max_audio_s=100.0, max_buffered_audio_s=200.0))  # fmt: skip
        srv = TestServer(proxy.app())
        await srv.start_server()
        import aiohttp

        try:
            url = str(srv.make_url("/v1/audio/transcriptions"))
            async with aiohttp.ClientSession() as client, client.post(url, data=form(flac(tone(70)))) as r:
                assert r.status == status
        finally:
            await srv.close()
            await up.close()

    proxy = None
    run(go())
    assert held and all(abs(h - 70.0) < 0.01 for h in held)
    assert proxy.audio_budget.used == 0.0


@needs_ffmpeg
def test_full_audio_budget_returns_503_without_decoding(monkeypatch, capsys):
    monkeypatch.setattr(audio, "decode_long", lambda *a, **kw: pytest.fail("decoded"))

    async def go():
        fake = FakeOmni()
        up = TestServer(fake.app())
        await up.start_server()
        proxy = Proxy(replace(Settings(), upstream=str(up.make_url("")).rstrip("/"), chunk_s=30.0,
                              speaker_link="none", max_audio_s=100.0, max_buffered_audio_s=150.0,
                              buffer_wait_s=0.1))  # fmt: skip
        await proxy.audio_budget.acquire(60.0)  # another request's decoded audio
        srv = TestServer(proxy.app())
        await srv.start_server()
        import aiohttp

        try:
            url = str(srv.make_url("/v1/audio/transcriptions"))
            async with aiohttp.ClientSession() as client, client.post(url, data=form(flac(tone(70)))) as r:
                assert r.status == 503
            assert proxy.audio_budget.used == 60.0 and not proxy.audio_budget._waiters
            assert fake.bodies == []
        finally:
            await srv.close()
            await up.close()

    run(go())
    assert "status=503" in timing_line(capsys)


def test_buffered_budget_must_fit_one_request(monkeypatch):
    monkeypatch.setenv("MOSS_MAX_AUDIO_S", "7200")
    monkeypatch.setenv("MOSS_MAX_BUFFERED_AUDIO_S", "3600")
    with pytest.raises(ValueError, match="MOSS_MAX_BUFFERED_AUDIO_S"):
        load()
