"""The answer guard, ported from the H100 preset as unified-nvfp4 has it.

Run with the other suites (see the README's Tests section), with ``packages`` on PYTHONPATH.
"""

from __future__ import annotations

import json
import logging

import httpx
import pytest
from baseten_stt.backend.base import TurnDecodeError
from baseten_stt.protocol.capabilities import GrantedContext
from nemotron_stt import engine
from nemotron_stt.engine import PROMPT, _SidecarEngine, looks_like_an_answer, prompt_for

ONE_SECOND = b"\x01\x00" * engine.SAMPLE_RATE
CARD_AUTO = prompt_for("auto", None, auto_language="as spoken")
#: What a chatbot answer looks like; must never reach a log line.
REFUSAL = "I'm sorry, but I can't provide a direct link to that."
ANSWER_RUNAWAY = "Please provide a direct link so I can help you with the request you mentioned."


def _client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url="http://sidecar", transport=httpx.MockTransport(handler))


def _reply(text: str, finish: str = "stop", tokens: int = 5) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": text}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 40, "completion_tokens": tokens},
        },
    )


def _prompt_of(request: httpx.Request) -> str:
    return json.loads(request.content)["messages"][0]["content"][0]["text"]


def _no_content_logged(caplog, *texts: str) -> None:
    """Zero data retention: no transcript text, prompt or language in any log line."""
    for record in caplog.records:
        message = record.getMessage()
        for word in ("sorry", "provide", "direct link", "hello there", "as spoken", "English", *texts):
            assert word not in message, (word, message)


@pytest.fixture(autouse=True)
def _guard_on(monkeypatch):
    monkeypatch.setattr(engine, "ANSWER_GUARD", True)
    engine.GUARD_COUNTS.clear()
    yield
    engine.GUARD_COUNTS.clear()


def test_the_card_prompt_under_auto_names_as_spoken():
    assert CARD_AUTO == engine.LANGUAGE_PROMPT.format(language="as spoken")
    assert prompt_for("auto") == PROMPT
    ctx = GrantedContext(text="Cardiology clinic.", keyterms=("stent",))
    assert prompt_for("auto", ctx, auto_language="as spoken") == (
        CARD_AUTO + " Cardiology clinic. Context terms: stent."
    )


@pytest.mark.parametrize(
    ("text", "answer"),
    [
        ("I'm sorry, I can't help.", True),
        ("  i\u2019m SORRY but no", True),
        ("I cannot do that.", True),
        ("As an AI, I don't", True),
        ("Hello there.", False),
        ("", False),
    ],
)
def test_looks_like_an_answer(text, answer):
    assert looks_like_an_answer(text) is answer


@pytest.mark.asyncio
async def test_a_refusal_is_retried_under_the_card_prompt_and_the_transcript_kept(caplog):
    prompts = []

    def handler(request: httpx.Request) -> httpx.Response:
        prompts.append(_prompt_of(request))
        return _reply(REFUSAL) if len(prompts) == 1 else _reply("hello there")

    caplog.set_level(logging.INFO, logger="nemotron_stt.engine")
    async with _client(handler) as client:
        assert await _SidecarEngine(client).transcribe(ONE_SECOND) == ("hello there", None)
    assert prompts == [PROMPT, CARD_AUTO]
    assert engine.GUARD_COUNTS == {"first_answer_opening": 1, "retries": 1, "recovered": 1}
    lines = [r.getMessage() for r in caplog.records if "decode answered, retried" in r.getMessage()]
    assert len(lines) == 1 and "retry_ms=" in lines[0] and "first_capped=False" in lines[0]
    _no_content_logged(caplog, REFUSAL)


@pytest.mark.asyncio
async def test_a_runaway_to_max_tokens_is_retried_and_recovered(caplog):
    """An answer that opens "Please provide a direct link..." matches no answer prefix: the
    guard still catches it because it ran to max_tokens, and the turn no longer fails."""
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return _reply(ANSWER_RUNAWAY, "length", 76) if len(calls) == 1 else _reply("hello there")

    caplog.set_level(logging.INFO, logger="nemotron_stt.engine")
    async with _client(handler) as client:
        assert await _SidecarEngine(client).transcribe(ONE_SECOND) == ("hello there", None)
    assert engine.GUARD_COUNTS == {"first_capped": 1, "retries": 1, "recovered": 1}
    _no_content_logged(caplog, ANSWER_RUNAWAY)


@pytest.mark.asyncio
async def test_a_retry_that_runs_away_too_is_no_words_not_a_failed_turn(caplog):
    def handler(request: httpx.Request) -> httpx.Response:
        return _reply(ANSWER_RUNAWAY, "length", 76)

    caplog.set_level(logging.INFO, logger="nemotron_stt.engine")
    async with _client(handler) as client:
        assert await _SidecarEngine(client).transcribe(ONE_SECOND) == ("", None)
    assert engine.GUARD_COUNTS == {
        "first_capped": 1, "retries": 1, "repeat_capped": 1, "empty_fallbacks": 1,
    }
    dropped = [r for r in caplog.records if "decode answered, dropped" in r.getMessage()]
    assert len(dropped) == 1 and dropped[0].levelno == logging.WARNING
    _no_content_logged(caplog, ANSWER_RUNAWAY)


@pytest.mark.asyncio
async def test_a_retry_that_refuses_again_is_no_words():
    def handler(request: httpx.Request) -> httpx.Response:
        return _reply(REFUSAL) if _prompt_of(request) == PROMPT else _reply("I cannot help with that.")

    async with _client(handler) as client:
        assert await _SidecarEngine(client).transcribe(ONE_SECOND) == ("", None)
    assert engine.GUARD_COUNTS == {
        "first_answer_opening": 1, "retries": 1, "retry_answered": 1, "empty_fallbacks": 1,
    }


@pytest.mark.asyncio
async def test_a_retry_that_repeats_the_first_decode_is_kept():
    """A caller can say "I'm sorry" too: the card prompt agreeing word for word keeps it."""

    def handler(request: httpx.Request) -> httpx.Response:
        return _reply("I'm sorry I'm late.")

    async with _client(handler) as client:
        assert await _SidecarEngine(client).transcribe(ONE_SECOND) == ("I'm sorry I'm late.", None)
    assert engine.GUARD_COUNTS == {"first_answer_opening": 1, "retries": 1, "retry_agreed": 1}


@pytest.mark.asyncio
async def test_a_named_language_is_not_retried_and_a_capped_decode_is_no_words(caplog):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return _reply(ANSWER_RUNAWAY, "length", 76)

    caplog.set_level(logging.INFO, logger="nemotron_stt.engine")
    async with _client(handler) as client:
        assert await _SidecarEngine(client).transcribe(ONE_SECOND, "en") == ("", "en")
    assert len(calls) == 1
    assert engine.GUARD_COUNTS == {
        "first_capped": 1, "retry_skipped_named_language": 1, "empty_fallbacks": 1,
    }
    _no_content_logged(caplog, ANSWER_RUNAWAY)


@pytest.mark.asyncio
async def test_a_clean_decode_is_one_request_and_counts_nothing():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return _reply("hello there")

    async with _client(handler) as client:
        assert await _SidecarEngine(client).transcribe(ONE_SECOND) == ("hello there", None)
    assert len(calls) == 1 and not engine.GUARD_COUNTS


@pytest.mark.asyncio
async def test_guard_off_a_capped_decode_fails_the_turn_and_logs_sizes_only(monkeypatch, caplog):
    monkeypatch.setattr(engine, "ANSWER_GUARD", False)
    caplog.set_level(logging.INFO, logger="nemotron_stt.engine")
    async with _client(lambda r: _reply(ANSWER_RUNAWAY, "length", 76)) as client:
        with pytest.raises(TurnDecodeError):
            await _SidecarEngine(client).transcribe(ONE_SECOND)
    assert not engine.GUARD_COUNTS
    capped = [r.getMessage() for r in caplog.records if "decode hit max_tokens" in r.getMessage()]
    assert capped == [
        (
            f"decode hit max_tokens: audio_s=1.0 max_tokens={engine.max_tokens_for(ONE_SECOND)} "
            f"completion_tokens=76 chars={len(ANSWER_RUNAWAY)}"
        )
    ]
    _no_content_logged(caplog, ANSWER_RUNAWAY)


@pytest.mark.asyncio
async def test_guard_off_a_refusal_is_returned_as_is(monkeypatch):
    monkeypatch.setattr(engine, "ANSWER_GUARD", False)
    async with _client(lambda r: _reply(REFUSAL)) as client:
        assert await _SidecarEngine(client).transcribe(ONE_SECOND) == (REFUSAL, None)


def test_build_refuses_a_bad_guard_value(monkeypatch):
    monkeypatch.setenv("NEMOTRON_ANSWER_GUARD", "on")
    with pytest.raises(ValueError, match="NEMOTRON_ANSWER_GUARD must be 0 or 1"):
        engine.build()


# Review fixes: a named-language decode that only opens like an answer is kept, prefixes match
# whole words, and a blank retry is no words rather than a recovery.


@pytest.mark.parametrize(
    ("text", "answer"),
    [
        ("As an airline pilot, I fly twice a week.", False),
        ("As an aide to the senator", False),
        ("As an AI, I can't", True),
        ("I'm sorryyy, what?", False),
        ("I'm sorry.", True),
        ("I am sorry", True),
        ("I cannotice", False),
        ("I cannot", True),
        ("I can't sleep.", True),
    ],
)
def test_answer_prefixes_match_whole_words(text, answer):
    assert engine.looks_like_an_answer(text) is answer


@pytest.mark.asyncio
async def test_a_named_language_answer_like_transcript_is_kept(caplog):
    """An explicit English session has no alternate prompt to retry with: an uncapped decode
    that only opens like an answer is what the caller said, so it is kept, in one request."""
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return _reply("I can't sleep.")

    caplog.set_level(logging.INFO, logger="nemotron_stt.engine")
    async with _client(handler) as client:
        assert await _SidecarEngine(client).transcribe(ONE_SECOND, "en") == ("I can't sleep.", "en")
    assert len(calls) == 1
    assert engine.GUARD_COUNTS == {
        "first_answer_opening": 1, "retry_skipped_named_language": 1, "kept_named_language": 1,
    }
    kept = [r.getMessage() for r in caplog.records if "decode opens like an answer, kept" in r.getMessage()]
    assert len(kept) == 1
    _no_content_logged(caplog, "I can't sleep", "sleep")


@pytest.mark.asyncio
async def test_a_word_that_only_starts_like_a_prefix_is_one_request():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return _reply("As an airline pilot, I fly twice a week.")

    async with _client(handler) as client:
        assert await _SidecarEngine(client).transcribe(ONE_SECOND) == (
            "As an airline pilot, I fly twice a week.",
            None,
        )
    assert len(calls) == 1 and not engine.GUARD_COUNTS


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "retry_body",
    [
        {"choices": [{"message": {"content": "  "}, "finish_reason": "stop"}], "usage": {"completion_tokens": 1}},
        {"usage": {"completion_tokens": 0}},
    ],
    ids=["empty-text", "no-choices"],
)
async def test_a_blank_retry_is_counted_as_empty_not_recovered(retry_body, caplog):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return _reply(REFUSAL) if len(calls) == 1 else httpx.Response(200, json=retry_body)

    caplog.set_level(logging.INFO, logger="nemotron_stt.engine")
    async with _client(handler) as client:
        assert await _SidecarEngine(client).transcribe(ONE_SECOND) == ("", None)
    assert len(calls) == 2
    assert engine.GUARD_COUNTS == {
        "first_answer_opening": 1, "retries": 1, "retry_empty": 1, "empty_fallbacks": 1,
    }
    dropped = [r.getMessage() for r in caplog.records if "decode answered, dropped" in r.getMessage()]
    assert len(dropped) == 1 and "outcome=retry_empty" in dropped[0]
    _no_content_logged(caplog, REFUSAL)
