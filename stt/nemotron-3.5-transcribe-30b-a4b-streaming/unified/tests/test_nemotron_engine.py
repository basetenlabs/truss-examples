"""The sidecar engine: the request it sends, what it makes of the reply, and how it starts.

Run with the stream tests (see test_nemotron_stream.py). The sidecar itself needs the image's
GPU stack, so it is an ``httpx.MockTransport`` here, and startup is driven with real
subprocesses that never become healthy.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import json
import os
import subprocess
import sys
import time
import wave
from pathlib import Path

import httpx
import pytest
from baseten_stt.backend.base import TurnDecodeError
from nemotron_stt import engine
from baseten_stt.protocol.capabilities import GrantedContext
from nemotron_stt.engine import (
    PROMPT,
    RETRY_INSTRUCTION,
    _SidecarEngine,
    _wait_for_sidecar,
    parse_response,
    pcm_to_wav,
    in_wrong_script,
    mostly_right_script,
    prompt_for,
    request_body,
)

ONE_SECOND = b"\x01\x00" * engine.SAMPLE_RATE


def _client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url="http://sidecar", transport=httpx.MockTransport(handler))


def test_wav_round_trips_pcm():
    with wave.open(io.BytesIO(pcm_to_wav(ONE_SECOND)), "rb") as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 16_000)
        assert wav.readframes(wav.getnframes()) == ONE_SECOND


def test_request_carries_instruction_audio_and_scaled_cap():
    body = request_body(ONE_SECOND * 10)
    text, audio = body["messages"][0]["content"]
    # Without the instruction the model answers about the audio instead of transcribing it.
    assert text == {"type": "text", "text": PROMPT}
    uri = audio["audio_url"]["url"]
    assert uri.startswith("data:audio/wav;base64,")
    assert base64.b64decode(uri.split(",", 1)[1]) == pcm_to_wav(ONE_SECOND * 10)
    assert body["temperature"] == 0
    assert body["max_tokens"] == 10 * engine.TOKENS_PER_AUDIO_S + 32
    assert body["chat_template_kwargs"] == {"enable_thinking": False}


def test_a_session_that_sets_nothing_keeps_the_measured_prompt():
    assert prompt_for() == prompt_for("auto", None) == PROMPT
    assert prompt_for("auto", GrantedContext()) == PROMPT


def test_a_named_language_takes_the_cards_instruction():
    assert prompt_for("en") == (
        "Audio transcription. Language: English. Wording: verbatim, including fillers and "
        "repetitions. Formatting: punctuation and capitalization. Output: transcript only."
    )
    assert "Language: Tamil." in prompt_for("ta")


def test_context_follows_the_instruction():
    context = GrantedContext(
        text="Transcribe only the speaker nearest to the microphone.",
        keyterms=("Yusuf Hernandez", "W2702727"),
    )
    assert prompt_for("auto", context) == (
        "Transcribe this audio. Transcribe only the speaker nearest to the microphone."
        " Context terms: Yusuf Hernandez, W2702727."
    )
    assert prompt_for("en", GrantedContext(keyterms=("Elm Street",))).endswith(
        "Output: transcript only. Context terms: Elm Street."
    )


def test_the_request_carries_the_prompt_it_is_given():
    text, _ = request_body(ONE_SECOND, "Transcribe this audio. Context terms: X.")["messages"][0][
        "content"
    ]
    assert text == {"type": "text", "text": "Transcribe this audio. Context terms: X."}


@pytest.mark.parametrize(
    ("body", "text"),
    [
        ({"choices": [{"message": {"content": "  hello there \n"}}]}, "hello there"),
        ({"choices": [{"message": {"content": None}}]}, ""),
        ({"choices": [{"message": {"content": ""}}]}, ""),
        ({"choices": []}, ""),
        ({}, ""),
    ],
)
def test_parse_response(body, text):
    assert parse_response(body) == text


def test_a_decode_that_ran_out_of_tokens_fails_the_turn():
    # Truncated text returned as a final would lose the rest of the turn silently.
    body = {"choices": [{"message": {"content": "the the the"}, "finish_reason": "length"}]}
    with pytest.raises(TurnDecodeError):
        parse_response(body)


@pytest.mark.asyncio
async def test_transcribe_posts_to_chat_completions():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "hola mundo"}}]})

    async with _client(handler) as client:
        assert await _SidecarEngine(client).transcribe(ONE_SECOND) == ("hola mundo", None)
    assert [r.url.path for r in seen] == ["/v1/chat/completions"]


@pytest.mark.asyncio
async def test_transcribe_sends_the_sessions_instruction_and_reports_a_named_language():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "hello"}}]})

    context = GrantedContext(keyterms=("Elm Street",))
    async with _client(handler) as client:
        assert await _SidecarEngine(client).transcribe(ONE_SECOND, "en", context) == (
            "hello",
            "en",
        )
    assert seen[0]["messages"][0]["content"][0]["text"] == prompt_for("en", context)


@pytest.mark.asyncio
async def test_transcribe_raises_on_sidecar_error():
    async with _client(lambda r: httpx.Response(400, json={"error": "bad audio"})) as client:
        with pytest.raises(httpx.HTTPStatusError):
            await _SidecarEngine(client).transcribe(ONE_SECOND)


@pytest.mark.asyncio
async def test_cancelling_a_decode_abandons_the_request():
    started = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        started.set()
        await asyncio.sleep(30)
        return httpx.Response(200, json={"choices": [{"message": {"content": "late"}}]})

    async with _client(handler) as client:
        task = asyncio.create_task(_SidecarEngine(client).transcribe(ONE_SECOND))
        await asyncio.wait_for(started.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)


def test_wait_fails_fast_when_the_sidecar_exits(monkeypatch):
    monkeypatch.setattr(engine, "SIDECAR_URL", "http://127.0.0.1:9")  # nothing listens
    proc = subprocess.Popen(["/bin/sh", "-c", "exit 3"])
    with pytest.raises(RuntimeError, match="exited with code 3"):
        _wait_for_sidecar(proc, timeout_s=60)


def test_wait_times_out_and_stops_the_sidecar(monkeypatch):
    monkeypatch.setattr(engine, "SIDECAR_URL", "http://127.0.0.1:9")
    monkeypatch.setattr(engine.time, "sleep", lambda s: None)
    proc = subprocess.Popen(["/bin/sh", "-c", "sleep 60"])
    with pytest.raises(RuntimeError, match="not healthy"):
        _wait_for_sidecar(proc, timeout_s=0.5)
    assert proc.wait(timeout=10) is not None


def test_a_sidecar_exit_stops_the_server(monkeypatch):
    """vLLM dying after startup must end the process, since the probes would stay green."""
    signals = []
    monkeypatch.setattr(engine.os, "kill", lambda pid, sig: signals.append((pid, sig)))
    monkeypatch.setattr(engine.time, "sleep", lambda s: None)
    monkeypatch.setattr(engine.os, "_exit", lambda code: signals.append(("exit", code)))
    proc = subprocess.Popen(["/bin/sh", "-c", "exit 1"])
    engine._supervise(proc)
    assert signals == [(engine.os.getpid(), engine.signal.SIGTERM), ("exit", 1)]


def test_warmup_audio_is_not_silence():
    pcm = engine._warmup_audio(1.0)
    assert len(pcm) == 2 * engine.SAMPLE_RATE
    assert any(pcm)


@pytest.mark.parametrize(
    "text, language, wrong",
    [
        ("L I 点儿 C O M", "en", True),
        ("பேரு பேசுறேன் பா.", "en", True),
        ("Семьдесят семь.", "en", True),
        ("Sì, con l'uva.", "en", False),
        # Latin outside the Latin blocks, and marks every script shares, are not another script.
        ("Iʼm calling about my order.", "en", False),
        ("The oﬃce shipped it.", "en", False),
        ("Order ＡＢＣ one two three.", "en", False),
        ("It's 5 µm, the 1º one.", "en", False),
        ("ˈhɛloʊ", "en", False),
        # A non-Latin decode is still caught, modifier letters and all.
        ("はい、そうですー。", "en", True),
        ("Γεια σας.", "en", True),
        ("I said 你好.", "en", True),
        ("Tôi tên là Ngọc.", "vi", False),
        ("Семьдесят семь.", "ru", False),
        ("你好", "auto", False),
    ],
)
def test_wrong_script(text, language, wrong):
    assert in_wrong_script(text, language) is wrong


def _scripted(*answers):
    seen = []
    replies = list(answers)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content)["messages"][0]["content"][0]["text"])
        return httpx.Response(200, json={"choices": [{"message": {"content": replies.pop(0)}}]})

    return seen, handler


@pytest.mark.asyncio
async def test_a_wrong_script_decode_is_retried_with_the_stricter_instruction(caplog):
    seen, handler = _scripted("L I 点儿 C O M", "L I dot C O M")
    with caplog.at_level("DEBUG"):
        async with _client(handler) as client:
            assert await _SidecarEngine(client).transcribe(ONE_SECOND, "en") == ("L I dot C O M", "en")
    assert seen == [
        prompt_for("en"),
        prompt_for("en") + " " + RETRY_INSTRUCTION.format(language="English"),
    ]
    # Zero data retention: the retry is logged by length, never by text or language.
    logged = " ".join(r.getMessage() for r in caplog.records)
    assert "retried: chars 12 -> 13" in logged
    assert "点" not in logged and "dot" not in logged and "English" not in logged


@pytest.mark.asyncio
async def test_a_second_wrong_script_decode_is_no_words():
    seen, handler = _scripted("三不满一没有。", "三不满。")
    async with _client(handler) as client:
        assert await _SidecarEngine(client).transcribe(ONE_SECOND, "en") == ("", "en")
    assert len(seen) == 2


BETA = "The doctor said the β blockers should help with that."


@pytest.mark.parametrize(
    ("text", "mostly"),
    [(BETA, True), ("I said 你好.", False), ("L I 点儿 C O M", False), ("三不满。", False), ("", False), ("12.", False)],
)
def test_mostly_right_script(text, mostly):
    assert mostly_right_script(text) is mostly


@pytest.mark.asyncio
@pytest.mark.parametrize("batch", [True, False], ids=["batch", "streaming"])
@pytest.mark.parametrize(
    ("first", "retry", "kept"),
    [(BETA, BETA + " Yes.", BETA + " Yes."), (BETA, "", BETA), (BETA, "三不满。", BETA), ("三不满。", BETA, BETA)],
    ids=["both-stray", "blank-retry", "foreign-retry", "foreign-first"],
)
async def test_batch_keeps_a_stray_foreign_letter_and_streaming_does_not(first, retry, kept, batch, caplog):
    seen, handler = _scripted(first, retry)
    with caplog.at_level("DEBUG"):
        async with _client(handler) as client:
            decode = _SidecarEngine(client, fail_unrecovered=batch).transcribe(ONE_SECOND, "en")
            assert await decode == (kept if batch else "", "en")
    assert len(seen) == 2
    # Zero data retention.
    logged = " ".join(r.getMessage() for r in caplog.records)
    assert "β" not in logged and "doctor" not in logged


@pytest.mark.asyncio
@pytest.mark.parametrize("batch", [True, False], ids=["batch", "streaming"])
async def test_a_stray_foreign_letter_survives_a_runaway_retry_in_batch(batch):
    replies = [(BETA, "stop"), ("a a a", "length")]

    def handler(request: httpx.Request) -> httpx.Response:
        text, finish = replies.pop(0)
        return httpx.Response(
            200, json={"choices": [{"message": {"content": text}, "finish_reason": finish}]}
        )

    async with _client(handler) as client:
        decode = _SidecarEngine(client, fail_unrecovered=batch).transcribe(ONE_SECOND, "en")
        if batch:
            assert await decode == (BETA, "en")
        else:
            with pytest.raises(TurnDecodeError):
                await decode
    assert replies == []


def _dropping(*errors):
    """A sidecar that raises each of ``errors`` in turn, then answers."""
    pending, calls = list(errors), []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.content)
        if pending:
            raise pending.pop(0)("SECRET", request=request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "hello"}}]})

    return calls, handler


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [httpx.RemoteProtocolError, httpx.ReadError, httpx.WriteError])
async def test_a_dropped_connection_is_retried_once(error, caplog):
    calls, handler = _dropping(error)
    with caplog.at_level("DEBUG"):
        async with _client(handler) as client:
            assert await _SidecarEngine(client).transcribe(ONE_SECOND) == ("hello", None)
    assert len(calls) == 2 and calls[0] == calls[1]
    logged = " ".join(r.getMessage() for r in caplog.records)
    assert error.__name__ in logged and "SECRET" not in logged


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("errors", "raised", "sent"),
    [
        ((httpx.ReadError, httpx.ReadError), httpx.ReadError, 2),
        ((httpx.ReadError, httpx.ConnectError), httpx.ConnectError, 2),
        ((httpx.ReadTimeout,), httpx.ReadTimeout, 1),
        ((httpx.ConnectError,), httpx.ConnectError, 1),
    ],
    ids=["dropped-twice", "sidecar-died", "timeout", "sidecar-down"],
)
async def test_other_connection_failures_still_fail(errors, raised, sent):
    calls, handler = _dropping(*errors)
    async with _client(handler) as client:
        with pytest.raises(raised):
            await _SidecarEngine(client).transcribe(ONE_SECOND)
    assert len(calls) == sent


@pytest.mark.asyncio
async def test_detection_and_right_script_decodes_are_not_retried():
    seen, handler = _scripted("你好", "hello")
    async with _client(handler) as client:
        assert await _SidecarEngine(client).transcribe(ONE_SECOND) == ("你好", None)
        assert await _SidecarEngine(client).transcribe(ONE_SECOND, "en") == ("hello", "en")
    assert len(seen) == 2


@pytest.mark.asyncio
async def test_an_english_decode_with_a_modifier_apostrophe_is_kept_as_is():
    seen, handler = _scripted("Iʼm calling about my order.")
    async with _client(handler) as client:
        assert await _SidecarEngine(client).transcribe(ONE_SECOND, "en") == (
            "Iʼm calling about my order.",
            "en",
        )
    assert seen == [prompt_for("en")]


# NEMOTRON_DIAG_WARMUP_PROFILE (diagnostic warmup profiler).

_HOOK_DIR = engine.__file__.rsplit("/nemotron_stt/", 1)[0] + "/sidecar/autotune_hook"


def test_warmup_profiles_every_turn(monkeypatch):
    real_client = httpx.Client
    monkeypatch.setattr(
        engine.httpx, "Client",
        lambda **kw: real_client(transport=httpx.MockTransport(
            lambda r: httpx.Response(200, json={"choices": []})), **kw),
    )
    turns = []

    class Profiler:
        def turn(self, name):
            turns.append(name)
            return contextlib.nullcontext()

    engine._warmup("http://sidecar", Profiler(), label="boot1 pass1")
    assert turns == [f"warmup boot1 pass1 {s:.0f}s" for s in engine.WARMUP_AUDIO_S] + [
        f"warmup boot1 pass1 {engine.WARMUP_CONCURRENCY}x"
    ]


def test_parse_vllm_metrics_sums_label_sets():
    text = (
        "# HELP vllm:e2e_request_latency_seconds x\n"
        'vllm:e2e_request_latency_seconds_sum{engine="0",model_name="m"} 1.5\n'
        'vllm:e2e_request_latency_seconds_sum{engine="1",model_name="m"} 2.0\n'
        'vllm:e2e_request_latency_seconds_count{engine="0",model_name="m"} 3.0\n'
        'vllm:e2e_request_latency_seconds_bucket{le="1.0"} 9.0\n'
        "vllm:num_requests_running 1.0\n"
    )
    assert engine._parse_vllm_metrics(text) == {
        "vllm:e2e_request_latency_seconds_sum": 3.5,
        "vllm:e2e_request_latency_seconds_count": 3.0,
    }


def test_process_tree_and_cache_sizes(tmp_path):
    child = subprocess.Popen(["/bin/sh", "-c", "sleep 30"])
    try:
        assert child.pid in engine._descendants(os.getpid())
        assert engine._proc_stat(os.getpid())[1] == os.getppid()
    finally:
        child.kill()
        child.wait()
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "f").write_bytes(b"x" * 10)
    assert engine._tree_size(str(tmp_path)) == (1, 10)
    assert engine._tree_size(str(tmp_path / "missing")) == (0, 0)


def test_stack_dumps_reach_only_registered_processes(tmp_path, monkeypatch, caplog):
    """A registered process prints its stacks and lives; an unregistered one is never signalled
    (SIGUSR2 would end it)."""
    markers = tmp_path / "markers"
    env = dict(os.environ, PYTHONPATH=_HOOK_DIR, NEMOTRON_DIAG_WARMUP_PROFILE="1",
               NEMOTRON_DIAG_STACK_DIR=str(markers))
    env.pop("NEMOTRON_AUTOTUNE_REUSE_HOOK", None)
    root = subprocess.Popen(
        [sys.executable, "-c",
         "import subprocess, sys, time\n"
         "plain = subprocess.Popen(['sleep', '60'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
         "print(plain.pid, flush=True)\n"
         "def waiting_in_python():\n    time.sleep(60)\n"
         "waiting_in_python()\n"],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        plain = int(root.stdout.readline())
        assert (markers / str(root.pid)).exists()
        monkeypatch.setenv("NEMOTRON_DIAG_STACK_DIR", str(markers))
        profiler = engine._WarmupProfiler("http://127.0.0.1:9", root.pid, "test")
        with caplog.at_level("INFO", logger=engine.logger.name):
            profiler._dump_stacks("turn", 5.0)
        assert f"[{root.pid}]" in caplog.text
        time.sleep(1.0)
        assert root.poll() is None
        assert engine._proc_stat(plain) is not None
    finally:
        subprocess.run(["kill", "-9", str(plain)], check=False)  # it holds the pipes open
        root.kill()
        _, err = root.communicate(timeout=10)
    assert "waiting_in_python" in err


def test_profiled_turn_logs_a_summary(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(engine, "DIAG_SAMPLE_AT_S", (0.05,))
    monkeypatch.setattr(engine, "DIAG_SAMPLE_EVERY_S", 0.05)
    monkeypatch.setattr(engine, "DIAG_STACKS_FROM_S", 1e9)
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    profiler = engine._WarmupProfiler("http://127.0.0.1:9", os.getpid(), "test")
    with caplog.at_level("INFO", logger=engine.logger.name):
        with profiler.turn("warmup 8s"):
            (tmp_path / "kernel.cubin").write_bytes(b"x" * 2048)
            time.sleep(0.3)
    assert "diag[test] warmup 8s +0s: cpu" in caplog.text
    assert "triton=+1f/" in caplog.text


def test_the_sidecar_never_logs_requests():
    """Prompts carry customer context and keyterms. vLLM 0.32 logs requests only with
    --enable-log-requests (off by default); the script states the off switch explicitly."""
    script = (Path(__file__).resolve().parents[1] / "packages" / "sidecar" / "start_vllm.sh").read_text()
    args = script.split("VLLM_ARGS=(", 1)[1].split("\n)", 1)[0].split()
    assert "--no-enable-log-requests" in args
    assert "--enable-log-requests" not in args
    assert "--enable-log-outputs" not in args
