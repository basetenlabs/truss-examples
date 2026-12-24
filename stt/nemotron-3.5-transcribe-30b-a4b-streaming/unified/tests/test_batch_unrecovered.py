"""In batch, a decode no retry recovered fails its chunk instead of returning no words.

No words means silence to baseten-stt, so a dropped chunk would lose up to ``max_turn_s`` of
speech from a successful response. ``TurnDecodeError`` makes its fan-out split the chunk, decode
each half once, and report what still fails in ``failed_segments``. These run that fan-out and
response builder against a mocked sidecar. Streaming keeps no words (test_answer_guard.py).
"""

from __future__ import annotations

import base64
import io
import json
import logging
import wave

import httpx
import numpy as np
import pytest
from baseten_stt.backend.base import TurnDecodeError
from baseten_stt.protocol.capabilities import PCM16_16K_MONO, GrantedConfig, SegmentationMode
from nemotron_stt import engine
from nemotron_stt.backend import NemotronBackend
from nemotron_stt.engine import _SidecarEngine

# The streaming preset's stt-server 0.4.1 has no batch API.
pytest.importorskip("baseten_stt.batch.fanout")

RATE = engine.SAMPLE_RATE
CHUNK_S = 4
RUNAWAY = "Please provide a direct link so I can help you."
REFUSAL = "I'm sorry, but I can't help with that."
WRONG_SCRIPT = "\u4e09\u4e0d\u6ee1"


@pytest.fixture(autouse=True)
def _guard_on(monkeypatch):
    monkeypatch.setattr(engine, "ANSWER_GUARD", True)
    engine.GUARD_COUNTS.clear()
    yield
    engine.GUARD_COUNTS.clear()


def _reply(text: str, finish: str = "stop") -> httpx.Response:
    return httpx.Response(
        200, json={"choices": [{"message": {"content": text}, "finish_reason": finish}]}
    )


def _seconds(request: httpx.Request) -> float:
    for part in json.loads(request.content)["messages"][0]["content"]:
        uri = next((v["url"] for v in part.values() if isinstance(v, dict) and "url" in v), None)
        if uri:
            with wave.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1]))) as w:
                return w.getnframes() / w.getframerate()
    raise AssertionError("no audio in the request")


async def _transcribe(
    reply, language: str, *, batch: bool = True, chunk_s: int = CHUNK_S
) -> tuple[dict, int]:
    """One ``chunk_s`` chunk through baseten-stt's fan-out: the response body, sidecar calls."""
    from baseten_stt.batch.chunks import Chunk
    from baseten_stt.batch.fanout import FanOut
    from baseten_stt.batch.response import build as build_body

    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return reply(_seconds(request))

    pcm = np.full(chunk_s * RATE, 100, dtype=np.int16)
    granted = GrantedConfig(
        input_format=PCM16_16K_MONO,
        segmentation_mode=SegmentationMode.CLIENT_FLUSH,
        partials=False,
        partial_interval_s=None,
        language=language,
    )
    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(base_url="http://sidecar", transport=transport) as client:
        backend = NemotronBackend(_SidecarEngine(client, fail_unrecovered=batch), max_turn_s=120)
        results = await FanOut(
            backend, granted, pcm, sample_rate=RATE, fanout=2, sessions=None, admission_wait_s=0
        ).run([Chunk(0, len(pcm))])
    body, _ = build_body(
        results,
        sample_rate=RATE,
        duration_s=chunk_s,
        granted=granted,
        adjustments=[],
        max_turn_s=120,
        reportable=frozenset({"en"}),
    )
    return body, calls


@pytest.mark.asyncio
@pytest.mark.parametrize(("language", "calls"), [("en", 3), ("auto", 4)])
async def test_a_runaway_chunk_is_split_and_both_halves_recovered(language, calls):
    def reply(seconds: float) -> httpx.Response:
        return _reply(RUNAWAY, "length") if seconds == CHUNK_S else _reply("hello there")

    body, made = await _transcribe(reply, language)
    assert made == calls
    assert [s["text"] for s in body["segments"]] == ["hello there", "hello there"]
    assert body["failed_segments"] == []
    assert engine.GUARD_COUNTS["failed_chunks"] == 1
    assert engine.GUARD_COUNTS["empty_fallbacks"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("language", "text", "finish"),
    [
        ("en", RUNAWAY, "length"),
        ("auto", RUNAWAY, "length"),
        ("en", WRONG_SCRIPT, "stop"),
    ],
    ids=["runaway-named", "runaway-auto", "wrong-script"],
)
async def test_a_chunk_that_never_decodes_is_reported_whole(language, text, finish, caplog):
    caplog.set_level(logging.INFO)
    body, _ = await _transcribe(lambda s: _reply(text, finish), language)
    failed = body["failed_segments"]
    assert body["segments"] == []
    assert len(failed) == 2
    assert (failed[0]["start"], failed[-1]["end"]) == (0, CHUNK_S)
    assert failed[0]["end"] == failed[1]["start"]
    # Zero data retention: neither the client's message nor the log quotes the decode.
    said = " ".join([f["message"] for f in failed] + [r.getMessage() for r in caplog.records])
    assert text not in said and "direct link" not in said


@pytest.mark.asyncio
@pytest.mark.parametrize("retry", [REFUSAL + " Sorry.", ""], ids=["answers-again", "blank"])
async def test_a_refusal_no_retry_recovers_is_a_failure(retry):
    replies = [REFUSAL, retry]
    transport = httpx.MockTransport(lambda r: _reply(replies.pop(0)))
    async with httpx.AsyncClient(base_url="http://sidecar", transport=transport) as client:
        with pytest.raises(TurnDecodeError):
            await _SidecarEngine(client, fail_unrecovered=True).transcribe(b"\x01\x00" * RATE)


@pytest.mark.asyncio
async def test_a_blank_wrong_script_retry_is_split_and_both_halves_recovered():
    """The first decode heard speech, so a blank stricter retry is not silence."""
    whole = [WRONG_SCRIPT, ""]

    def reply(seconds: float) -> httpx.Response:
        return _reply(whole.pop(0) if seconds == 120 else "hello there")

    body, calls = await _transcribe(reply, "en", chunk_s=120)
    assert (calls, whole) == (4, [])
    assert [s["text"] for s in body["segments"]] == ["hello there", "hello there"]
    assert body["failed_segments"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("batch", [True, False], ids=["batch", "streaming"])
async def test_a_blank_wrong_script_retry_fails_in_batch_only(batch):
    replies = [WRONG_SCRIPT, ""]
    transport = httpx.MockTransport(lambda r: _reply(replies.pop(0)))
    async with httpx.AsyncClient(base_url="http://sidecar", transport=transport) as client:
        decode = _SidecarEngine(client, fail_unrecovered=batch).transcribe(b"\x01\x00" * RATE, "en")
        if batch:
            with pytest.raises(TurnDecodeError):
                await decode
        else:
            assert await decode == ("", "en")
    assert replies == []


@pytest.mark.asyncio
async def test_a_stray_foreign_letter_loses_no_text():
    """Both decodes keep one Greek letter in a correct transcript: returned whole, not split."""
    text = "the \u03b2 blockers should help with that"
    body, calls = await _transcribe(lambda s: _reply(text), "en")
    assert (calls, [s["text"] for s in body["segments"]], body["failed_segments"]) == (2, [text], [])


@pytest.mark.asyncio
async def test_a_dropped_connection_does_not_fail_the_file():
    drops = [httpx.RemoteProtocolError("closed")]

    def reply(seconds: float) -> httpx.Response:
        if drops:
            raise drops.pop()
        return _reply("hello there")

    body, calls = await _transcribe(reply, "en")
    assert (calls, [s["text"] for s in body["segments"]]) == (2, ["hello there"])
    assert body["failed_segments"] == []


@pytest.mark.asyncio
async def test_silence_is_still_no_words():
    body, calls = await _transcribe(lambda s: _reply(""), "en")
    assert (calls, body["segments"], body["failed_segments"]) == (1, [], [])


@pytest.mark.asyncio
async def test_without_the_flag_the_same_chunk_is_silently_empty():
    """What this fixes: the streaming behaviour, run under batch, loses the chunk."""
    body, calls = await _transcribe(lambda s: _reply(RUNAWAY, "length"), "en", batch=False)
    assert (calls, body["segments"], body["failed_segments"]) == (1, [], [])


@pytest.mark.parametrize(
    ("apis", "fails"), [("batch", True), (" Batch ", True), ("realtime", False), (None, False)]
)
def test_build_turns_it_on_for_batch_only(apis, fails, monkeypatch):
    from baseten_stt.server import multiproc

    context = multiproc.ProcessContext(index=0, count=2, engine_client=engine.SIDECAR_URL)
    monkeypatch.setattr(multiproc, "process_context", lambda: context)
    monkeypatch.delenv("BASETEN_STT_APIS", raising=False)
    if apis is not None:
        monkeypatch.setenv("BASETEN_STT_APIS", apis)
    assert engine.build()._engine._fail_unrecovered is fails
