"""MOSS-Transcribe-Diarize long-form proxy.

Sits on the public port in front of SGLang Omni (which moves to 127.0.0.1:8001):

- every path passes through unchanged (``/v1/models``, ``/health``, ``/metrics``, ...);
- ``POST /v1/audio/transcriptions`` (multipart ``file``):
  - single pass (``MOSS_CHUNK_S=0``, or audio no longer than the chunk trigger): the client's
    multipart body goes to SGLang Omni byte for byte (rebuilt only to add ``max_new_tokens``
    when ``MOSS_MAX_TOKENS_PER_S`` is set and the client sent none, or to cap the client's at
    ``MOSS_MAX_TOKENS_CAP``);
  - chunked (audio longer than ~1.1 x ``MOSS_CHUNK_S``): the file is decoded to 16 kHz mono,
    cut at the quietest point near every ``MOSS_CHUNK_S`` seconds, each chunk is sent as its own
    WAV transcription request (the client's ``prompt``, ``language`` and ``temperature`` kept,
    ``response_format=json``) and the chunks decode in parallel; their ``[t][Sxx]text[t]``
    replies are shifted to file time, speakers are linked across chunks (``MOSS_LINK=embed``:
    WeSpeaker embeddings + constrained clustering) and the reply is rebuilt in the format the
    client asked for (``json`` / ``text``: the raw model format; ``verbose_json``: segments
    with inline ``[Sxx]`` tags, SGLang Omni's own shape);
- one ``timing`` log line per transcription request: audio length, chunks, prep/decode,
  queue, generation (whole request and slowest chunk), linking, completion tokens (counted
  with the checkpoint tokenizer; SGLang Omni's transcription reply carries no usage) against
  the output budget, and how many requests or chunks used up their budget (``n_cap``);
- pooled upstream connections expire before uvicorn's keep-alive and a closed one is retried
  once on a fresh connection.

Ported from the VibeVoice-ASR long-audio preset's ``vv_longform`` (model-registry PR #1337,
head 216e0a1): ``chunking``, ``linking``, ``embed`` and ``wespeaker`` are unchanged apart from
names and the 16 kHz rate; this module and ``transcript`` are rewritten for SGLang Omni's
multipart route and MOSS's output format. VibeVoice's canonical-prompt lever has no
counterpart: SGLang Omni already applies MOSS's own prompt, ``<|im_end|>`` stop and a
duration-scaled output budget when the client sends none.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import json
import math
import os
import re
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import aiohttp
from aiohttp import hdrs, web

from . import audio, chunking, linking, transcript
from .config import Settings

# SGLang Omni v0.1.2 output budget when a request sends no max_new_tokens
# (models/moss_transcribe_diarize/request_builders.py: max(generation_config 5120, 10/s)).
SERVER_DEFAULT_MAX_NEW_TOKENS = 5120
SERVER_DEFAULT_TOKENS_PER_S = 10
AUDIO_TOKENS_PER_S = 12.5  # processor_config.json audio_tokens_per_second
MIN_MAX_TOKENS = 256
FORWARDED_FIELDS = ("model", "language", "prompt", "temperature")

_HOP = {"host", "content-length", "transfer-encoding", "connection", "keep-alive",
        "content-encoding", "upgrade", "te", "trailer", "proxy-connection"}  # fmt: skip
MAX_BODY = 100 * 1024 * 1024  # Baseten ingress caps bodies at 100 MB
UPSTREAM_KEEPALIVE_S = 2.0  # below uvicorn's 5 s keep-alive
STALE_CONN_ERRORS = (aiohttp.ServerDisconnectedError, aiohttp.ClientOSError)


@dataclass
class Timing:
    route: str
    t0: float = field(default_factory=time.perf_counter)
    status: int = 0
    audio_s: float | None = None
    n_chunks: int = 0
    audio_tokens_est: int | None = None
    completion_tokens: int | None = None
    max_new_tokens: int | None = None
    max_new_tokens_src: str = "server"  # server | client | rule
    n_cap: int = 0
    prep_ms: float = 0.0
    queue_ms: float = 0.0
    gen_ms: float = 0.0
    chunk_gen_ms_max: float = 0.0
    link_ms: float = 0.0
    link: str | None = None  # set only for multi-chunk requests
    n_speakers: int | None = None
    embed_ms: float = 0.0
    decode: audio.DecodeInfo | None = None
    error: str | None = None  # status code, body length or exception class only (ZDR)
    upstream_retries: int = 0

    def line(self) -> str:
        total = (time.perf_counter() - self.t0) * 1000

        def f(v):
            if v is None:
                return "na"
            return f"{v:.1f}" if isinstance(v, float) else str(v)

        parts = [
            f"route={self.route}", f"status={self.status}", f"audio_s={f(self.audio_s)}",
            f"n_chunks={self.n_chunks}", f"audio_tokens_est={f(self.audio_tokens_est)}",
            f"completion_tokens={f(self.completion_tokens)}",
            f"max_new_tokens={f(self.max_new_tokens)}", f"max_new_tokens_src={self.max_new_tokens_src}",
            f"n_cap={self.n_cap}", f"prep_ms={self.prep_ms:.1f}", f"queue_ms={self.queue_ms:.1f}",
            f"gen_ms={self.gen_ms:.1f}", f"chunk_gen_ms_max={self.chunk_gen_ms_max:.1f}",
            f"link_ms={self.link_ms:.1f}", f"total_ms={total:.1f}",
        ]  # fmt: skip
        if self.link is not None:
            parts += [f"link={self.link}", f"n_speakers={f(self.n_speakers)}", f"embed_ms={self.embed_ms:.1f}"]
        if self.decode is not None:
            d = self.decode
            parts += [f"decode_ms={d.decode_ms:.1f}", f"prep_mode={d.mode}", f"n_seg={d.n_segments}"]
            if d.seam_mismatch:
                parts.append(f"seam_mismatch={d.seam_mismatch}")
        if self.upstream_retries:
            parts.append(f"upstream_retries={self.upstream_retries}")
        if self.error:
            parts.append("error=" + json.dumps(self.error))
        return "timing " + " ".join(parts)


class Budget:
    """Process-wide budget (audio seconds of decoded PCM, or request-body bytes) that requests
    may hold at once. Waiters are served in arrival order; ``release`` is synchronous so it is
    safe in ``finally``."""

    def __init__(self, total: float):
        self.total = total
        self.used = 0.0
        self._waiters: collections.deque[tuple[float, asyncio.Future]] = collections.deque()

    async def acquire(self, s: float) -> None:
        if not self._waiters and self.used + s <= self.total:
            self.used += s
            return
        fut = asyncio.get_running_loop().create_future()
        entry = (s, fut)
        self._waiters.append(entry)
        try:
            await fut
        except BaseException:
            if fut.done() and not fut.cancelled():
                self.release(s)  # granted as the waiter was cancelled
            else:
                with contextlib.suppress(ValueError):
                    self._waiters.remove(entry)
                self._wake()
            raise

    def release(self, s: float) -> None:
        self.used -= s
        self._wake()

    def _wake(self) -> None:
        while self._waiters and self.used + self._waiters[0][0] <= self.total:
            s, fut = self._waiters.popleft()
            if not fut.done():
                self.used += s
                fut.set_result(None)


class UpstreamError(Exception):
    def __init__(self, status: int, body: bytes, content_type: str = "application/json"):
        super().__init__(f"upstream HTTP {status}")
        self.status, self.body, self.content_type = status, body, content_type


def _is_stale(exc: BaseException) -> bool:
    return isinstance(exc, STALE_CONN_ERRORS) and not isinstance(exc, aiohttp.ClientConnectorError)


def _json_error(status: int, message: str) -> web.Response:
    body = {"error": {"message": message, "type": "BadRequestError" if status < 500 else "ServerError",
                      "code": status}}  # fmt: skip
    return web.json_response(body, status=status)


# --- multipart -------------------------------------------------------------------------------


@dataclass
class Upload:
    fields: dict[str, str]
    file: bytes | None
    filename: str = "audio"
    content_type: str = "application/octet-stream"


MIN_BOUNDARY_LEN = 8  # httpx/OpenAI SDK, requests, aiohttp, curl and browsers all use >= 16
MAX_PARTS = 64  # a transcription form has the file plus a handful of fields

_PARAM = re.compile(r';\s*([A-Za-z0-9_\-]+)="?([^";]*)"?')


def parse_multipart(body: bytes, content_type: str) -> Upload:
    """Split a ``multipart/form-data`` body (bytes kept exactly; no line-ending rewriting)."""
    params = dict(_PARAM.findall(";" + content_type.split(";", 1)[1])) if ";" in content_type else {}
    boundary = params.get("boundary")
    if not content_type.lower().startswith("multipart/form-data") or not boundary:
        raise audio.AudioError("expected multipart/form-data with a boundary")
    if len(boundary) < MIN_BOUNDARY_LEN:
        raise audio.AudioError(f"multipart boundary must be at least {MIN_BOUNDARY_LEN} characters")
    delim = b"--" + boundary.encode()
    if body.count(delim) > MAX_PARTS + 1:
        raise audio.AudioError(f"multipart body has more than {MAX_PARTS} parts")
    up = Upload(fields={}, file=None)
    # Index into ``body`` rather than splitting it, so the file part is the only copy made.
    pos = body.find(delim)
    while pos >= 0:
        a = pos + len(delim)
        pos = body.find(delim, a)
        b = pos if pos >= 0 else len(body)
        if body.startswith(b"--", a, b):
            break
        if body.startswith(b"\r\n", a, b):
            a += 2
        h = body.find(b"\r\n\r\n", a, b)
        if h < 0:
            continue
        d0, d1 = h + 4, b
        if body.endswith(b"\r\n", d0, d1):
            d1 -= 2
        headers = {}
        for line in body[a:h].decode("utf-8", "replace").split("\r\n"):
            k, _, v = line.partition(":")
            headers[k.strip().lower()] = v.strip()
        disp = dict(_PARAM.findall(";" + headers.get("content-disposition", "").split(";", 1)[-1]))
        name = disp.get("name")
        if name == "file":
            up.file = body[d0:d1]
            up.filename = disp.get("filename") or "audio"
            up.content_type = headers.get("content-type", up.content_type)
        elif name:
            up.fields[name] = body[d0:d1].decode("utf-8", "replace").strip()
    return up


def _body_reservation(request: web.Request) -> int:
    """Body-budget bytes to reserve before reading. aiohttp decodes Content-Encoding bodies but
    content_length stays the encoded size, so encoded bodies reserve the decoded cap."""
    encoding = request.headers.get(hdrs.CONTENT_ENCODING, "identity").strip().lower()
    if request.content_length is None or encoding != "identity":
        return MAX_BODY
    return request.content_length


async def _read_body(request: web.Request) -> bytes | None:
    """The request body, or None past ``MAX_BODY``. Unlike ``request.read()`` this keeps no copy
    on the request, so a handler that drops its reference frees the body."""
    if request.content_length is not None and request.content_length > MAX_BODY:
        return None
    parts, n = [], 0
    async for chunk in request.content.iter_any():
        n += len(chunk)
        if n > MAX_BODY:
            return None
        parts.append(chunk)
    return b"".join(parts)


def build_multipart(fields: dict[str, str], file_bytes: bytes, filename: str,
                    content_type: str) -> tuple[bytes, str]:
    """(body, Content-Type) for a ``multipart/form-data`` request with ``file`` + ``fields``."""
    boundary = "mosslongform" + uuid.uuid4().hex
    out = []
    for k, v in fields.items():
        out.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    out.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
               f"Content-Type: {content_type}\r\n\r\n".encode())  # fmt: skip
    out.append(file_bytes)
    out.append(f"\r\n--{boundary}--\r\n".encode())
    return b"".join(out), f"multipart/form-data; boundary={boundary}"


def reply_text(raw: bytes, content_type: str) -> str:
    """The transcript in an upstream transcription reply (json / verbose_json / text)."""
    if "json" in (content_type or ""):
        try:
            obj = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return ""
        return str(obj.get("text") or "") if isinstance(obj, dict) else ""
    return raw.decode("utf-8", "replace")


class Proxy:
    def __init__(self, settings: Settings, embedder=None, tokenizer=None):
        self.s = settings
        self.session: aiohttp.ClientSession | None = None
        self.chunk_sem = asyncio.Semaphore(max(1, settings.max_inflight_chunks))
        self.decode_sem = asyncio.Semaphore(max(1, settings.max_concurrent_decodes))
        self.audio_budget = Budget(settings.max_buffered_audio_s)
        self.body_budget = Budget(settings.max_buffered_body_mb * 1024 * 1024)
        # Speaker linking (MOSS_LINK=embed with MOSS_CHUNK_S>0): the embedding model loads on
        # the CPU at startup, moves to the GPU once SGLang Omni answers, and /v1/models +
        # /health return 503 until it is ready. ``embedder`` injects a ready one (tests).
        self.embedder = embedder
        self.link_ready = asyncio.Event()
        self._link_pool: ThreadPoolExecutor | None = None
        self._link_task: asyncio.Task | None = None
        # Completion-token counting for the timing log only (None until loaded, or if absent).
        self.tokenizer = tokenizer
        self._prep_pool = ThreadPoolExecutor(max_workers=settings.prep_threads + 1,
                                             thread_name_prefix="moss_prep")  # fmt: skip
        self._encode_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="moss_encode")

    # --- lifecycle -----------------------------------------------------------------------------

    async def start(self, app: web.Application) -> None:
        self.session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=10),
            connector=aiohttp.TCPConnector(limit=0, keepalive_timeout=UPSTREAM_KEEPALIVE_S),
        )
        if self.tokenizer is None and self.s.log_timing:
            asyncio.get_running_loop().run_in_executor(self._encode_pool, self._load_tokenizer)
        if self.s.link_embed:
            self._link_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="moss_link")
            if self.embedder is not None:
                self.link_ready.set()
            else:
                self._link_task = asyncio.create_task(self._load_linker())

    async def stop(self, app: web.Application) -> None:
        if self._link_task is not None:
            self._link_task.cancel()
        if self._link_pool is not None:
            self._link_pool.shutdown(wait=False, cancel_futures=True)
        self._prep_pool.shutdown(wait=False, cancel_futures=True)
        self._encode_pool.shutdown(wait=False, cancel_futures=True)
        if self.session is not None:
            await self.session.close()

    def _load_tokenizer(self) -> None:
        path = os.path.join(self.s.model_path, "tokenizer.json")
        try:
            from tokenizers import Tokenizer

            self.tokenizer = Tokenizer.from_file(path)
        except Exception as exc:  # noqa: BLE001 - token counts are diagnostics only
            print(f"[moss_longform] no tokenizer for token counts ({path}): {exc!r}", file=sys.stderr, flush=True)

    def _count_tokens(self, text: str) -> int | None:
        if self.tokenizer is None:
            return None
        try:
            return len(self.tokenizer.encode(text, add_special_tokens=False).ids)
        except Exception:  # noqa: BLE001
            return None

    async def _load_linker(self) -> None:
        loop = asyncio.get_running_loop()
        try:
            t0 = time.perf_counter()

            def load():
                from .embed import SpeakerEmbedder  # torch import happens here, off the default path

                return SpeakerEmbedder(self.s.link_model_path, self.s.link_device,
                                       self.s.link_gpu_mem_fraction, self.s.link_cpu_threads)  # fmt: skip

            emb = await loop.run_in_executor(self._link_pool, load)
            t1 = time.perf_counter()
            # Touch the GPU only after SGLang Omni has sized its memory pool.
            assert self.session is not None
            while True:
                try:
                    async with self.session.get(self.s.upstream + "/health") as r:
                        if r.status == 200:
                            break
                except aiohttp.ClientError:
                    pass
                await asyncio.sleep(1.0)
            t2 = time.perf_counter()
            dev = await loop.run_in_executor(self._link_pool, emb.to_device)
            t3 = time.perf_counter()
            self.embedder = emb
            self.link_ready.set()
            print(f"[moss_longform] speaker linker ready on {dev}: cpu_load_ms={(t1 - t0) * 1000:.0f} "
                  f"to_device_ms={(t3 - t2) * 1000:.0f} (after SGLang Omni ready)", file=sys.stderr, flush=True)  # fmt: skip
        except asyncio.CancelledError:
            raise
        except BaseException as exc:  # noqa: BLE001 - fail the replica loudly, never serve unlinked
            print(f"[moss_longform] speaker linker failed to load: {exc!r}; exiting", file=sys.stderr, flush=True)
            os._exit(1)

    def app(self) -> web.Application:
        app = web.Application(client_max_size=MAX_BODY)
        app.on_startup.append(self.start)
        app.on_cleanup.append(self.stop)
        app.router.add_post("/v1/audio/transcriptions", self.transcriptions)
        app.router.add_route("*", "/{tail:.*}", self.passthrough)
        return app

    def _log(self, t: Timing) -> None:
        if self.s.log_timing:
            print(t.line(), flush=True)

    # --- upstream requests ---------------------------------------------------------------------

    @contextlib.asynccontextmanager
    async def _upstream(self, method: str, url: str, t: Timing | None = None, **kw):
        """``session.request`` that retries once, on a fresh unpooled connection, when the pooled
        connection turns out to be closed. ``data`` must be bytes so it can be resent."""
        assert self.session is not None
        fresh = None
        try:
            try:
                resp = await self.session.request(method, url, **kw)
            except STALE_CONN_ERRORS as exc:
                if not _is_stale(exc):
                    raise
                if t is not None:
                    t.upstream_retries += 1
                print(f"[moss_longform] upstream {method}: stale connection ({type(exc).__name__}); "
                      "retrying once on a fresh connection", file=sys.stderr, flush=True)  # fmt: skip
                fresh = aiohttp.ClientSession(
                    timeout=aiohttp.ClientTimeout(total=None, sock_connect=10),
                    connector=aiohttp.TCPConnector(force_close=True),
                )
                resp = await fresh.request(method, url, **kw)
            try:
                yield resp
            finally:
                resp.release()
        finally:
            if fresh is not None:
                await fresh.close()

    async def passthrough(self, request: web.Request) -> web.StreamResponse:
        assert self.session is not None
        if (self.s.link_embed and not self.link_ready.is_set()
                and request.method == "GET" and request.path in ("/v1/models", "/health")):
            return _json_error(503, "speaker linker loading")
        held = 0  # body-budget bytes
        try:
            body = b""
            if request.body_exists:
                length = request.content_length
                if length is not None and length > MAX_BODY:
                    return _json_error(413, f"request body over {MAX_BODY} bytes")
                want = _body_reservation(request)
                try:
                    await asyncio.wait_for(self.body_budget.acquire(want), self.s.buffer_wait_s)
                except TimeoutError:
                    return _json_error(503, "too many large uploads in progress on this replica; retry later")
                held = want
                try:
                    body = await asyncio.wait_for(_read_body(request), self.s.body_read_timeout_s)
                except TimeoutError:
                    return _json_error(408, "request body not received in time")
                if body is None:
                    return _json_error(413, f"request body over {MAX_BODY} bytes")
                if len(body) < held:
                    self.body_budget.release(held - len(body))
                    held = len(body)
            headers = {k: v for k, v in request.headers.items() if k.lower() not in _HOP}
            url = self.s.upstream + str(request.rel_url)
            try:
                async with self._upstream(request.method, url, headers=headers, data=body) as up:
                    resp = web.StreamResponse(status=up.status)
                    for k, v in up.headers.items():
                        if k.lower() not in _HOP:
                            resp.headers[k] = v
                    await resp.prepare(request)
                    async for chunk in up.content.iter_any():
                        await resp.write(chunk)
                    await resp.write_eof()
                    return resp
            except aiohttp.ClientConnectionError as exc:
                return _json_error(503, f"engine not reachable: {exc}")
        finally:
            self.body_budget.release(held)

    async def _post_transcription(self, data: bytes, content_type: str,
                                  t: Timing | None) -> tuple[int, bytes, str]:
        async with self._upstream("POST", self.s.upstream + "/v1/audio/transcriptions", t, data=data,
                                  headers={"Content-Type": content_type}) as up:  # fmt: skip
            raw = await up.read()
            return up.status, raw, up.headers.get("Content-Type", "application/json")

    # --- output budget -------------------------------------------------------------------------

    def _budget(self, dur: float | None, client: str | None) -> tuple[int | None, str]:
        """(max_new_tokens to send or None, source). Client value wins, then the rule."""
        if client:
            try:
                return min(int(client), self.s.max_tokens_cap), "client"
            except ValueError:
                return None, "client"
        if self.s.max_tokens_per_s is not None and dur is not None:
            mt = int(math.ceil(self.s.max_tokens_per_s * dur)) + self.s.max_tokens_base
            return max(MIN_MAX_TOKENS, min(self.s.max_tokens_cap, mt)), "rule"
        return None, "server"

    @staticmethod
    def _effective_budget(sent: int | None, dur: float | None) -> int | None:
        if sent is not None:
            return sent
        if dur is None:
            return None
        return max(SERVER_DEFAULT_MAX_NEW_TOKENS, math.ceil(dur * SERVER_DEFAULT_TOKENS_PER_S))

    def _chunking(self, dur: float | None) -> bool:
        return bool(self.s.chunk_s > 0 and dur is not None and dur > self.s.effective_chunk_trigger_s)

    # --- single pass ---------------------------------------------------------------------------

    async def _single(self, request: web.Request, body: bytes, up: Upload, dur: float | None,
                      t: Timing, probe: asyncio.Future | None) -> web.Response:
        t.n_chunks = 1
        if (probe is not None and dur is None and self.s.max_tokens_per_s is not None
                and not up.fields.get("max_new_tokens")):
            with contextlib.suppress(Exception):
                dur = await probe
        sent, t.max_new_tokens_src = self._budget(dur, up.fields.get("max_new_tokens"))
        data, ctype = body, request.headers.get("Content-Type", "")
        rewrite = t.max_new_tokens_src == "rule" or str(sent) != up.fields.get("max_new_tokens")
        if rewrite and sent is not None and up.file is not None:
            fields = {**up.fields, "max_new_tokens": str(sent)}
            data, ctype = await asyncio.get_running_loop().run_in_executor(
                self._encode_pool, build_multipart, fields, up.file, up.filename, up.content_type)
        g0 = time.perf_counter()
        status, raw, rtype = await self._post_transcription(data, ctype, t)
        t.gen_ms = t.chunk_gen_ms_max = (time.perf_counter() - g0) * 1000
        t.status = status
        if probe is not None and dur is None:
            with contextlib.suppress(Exception):
                dur = await probe
        t.audio_s = dur
        if dur is not None:
            t.audio_tokens_est = int(math.ceil(dur * AUDIO_TOKENS_PER_S))
        t.max_new_tokens = self._effective_budget(sent, dur)
        if status == 200:
            t.completion_tokens = self._count_tokens(transcript.clean(reply_text(raw, rtype)))
            if t.completion_tokens is not None and t.max_new_tokens is not None:
                t.n_cap = int(t.completion_tokens >= t.max_new_tokens)
        else:
            t.error = f"upstream HTTP {status} ({len(raw)} B body)"
        return web.Response(status=status, body=raw, headers={"Content-Type": rtype})

    # --- chunked -------------------------------------------------------------------------------

    async def _run_chunks(self, up: Upload, pcm, dur: float, t: Timing) -> list[transcript.Segment]:
        rate = audio.SAMPLE_RATE
        loop = asyncio.get_running_loop()
        cuts = await loop.run_in_executor(self._prep_pool, chunking.bounds, pcm, rate, self.s.chunk_s,
                                          self.s.cut_search_s)  # fmt: skip
        t.n_chunks = len(cuts)
        link_on = self.s.link_embed and len(cuts) > 1
        if len(cuts) > 1:
            t.link = "embed" if link_on else "none"
        waits: list[float] = []
        gens: list[float] = []
        embed_ms: list[float] = []
        embed_tasks: list[asyncio.Future] = []
        base = {k: up.fields[k] for k in FORWARDED_FIELDS if up.fields.get(k)}
        base["response_format"] = "json"

        async def one(i: int, a: int, b: int):
            length = (b - a) / rate
            sent, src = self._budget(length, up.fields.get("max_new_tokens"))
            fields = dict(base)
            if sent is not None:
                fields["max_new_tokens"] = str(sent)
            q0 = time.perf_counter()
            async with self.chunk_sem:
                waits.append((time.perf_counter() - q0) * 1000)
                # Encode inside the slot so at most max_inflight_chunks WAV bodies exist at once.
                data, ctype = await loop.run_in_executor(
                    self._encode_pool, lambda: build_multipart(fields, audio.to_wav(pcm[a:b]),
                                                               f"chunk{i}.wav", "audio/wav"))  # fmt: skip
                g0 = time.perf_counter()
                status, raw, rtype = await self._post_transcription(data, ctype, t)
                gens.append((time.perf_counter() - g0) * 1000)
            if status != 200:
                raise UpstreamError(status, raw, rtype)
            text = transcript.clean(reply_text(raw, rtype))
            segs = await loop.run_in_executor(self._prep_pool, transcript.parse, text, length)
            task = None
            if link_on:
                task = asyncio.ensure_future(self._embed_chunk(i, a, length, pcm, segs, embed_ms))
                embed_tasks.append(task)
            budget = self._effective_budget(sent, length)
            return segs, self._count_tokens(text), budget, src, task

        g0 = time.perf_counter()
        chunk_tasks = [asyncio.ensure_future(one(i, a, b)) for i, (a, b) in enumerate(cuts)]
        try:
            results = await asyncio.gather(*chunk_tasks)
        except BaseException:
            for task in chunk_tasks:
                task.cancel()
            await asyncio.gather(*chunk_tasks, return_exceptions=True)
            for task in embed_tasks:
                task.cancel()
            await asyncio.gather(*embed_tasks, return_exceptions=True)
            raise
        t.gen_ms = (time.perf_counter() - g0) * 1000
        t.queue_ms = max(waits) if waits else 0.0
        t.chunk_gen_ms_max = max(gens) if gens else 0.0
        l0 = time.perf_counter()
        labels = None
        if link_on:
            items = [it for r in await asyncio.gather(*(r[4] for r in results)) for it in r]
            if len(items) > self.s.link_max_items:
                t.link = "capped"
                print(f"[moss_longform] speaker linking skipped: {len(items)} items > MOSS_LINK_MAX_ITEMS="
                      f"{self.s.link_max_items}; chunk-local labels", file=sys.stderr, flush=True)  # fmt: skip
            else:
                labels = await loop.run_in_executor(self._link_pool, linking.labels, items,
                                                    self.s.link_threshold, self.s.link_min_s)  # fmt: skip
            t.embed_ms = sum(embed_ms)
        parts = [(a / rate, (b - a) / rate, r[0]) for (a, b), r in zip(cuts, results)]
        segs = transcript.stitch(parts, labels)
        if len(cuts) > 1:
            t.n_speakers = len({s.speaker for s in segs if s.speaker != "unknown"})
        t.link_ms = (time.perf_counter() - l0) * 1000
        counts = [r[1] for r in results]
        t.completion_tokens = None if any(c is None for c in counts) else sum(counts)
        budgets = [r[2] for r in results]
        t.max_new_tokens = None if any(b is None for b in budgets) else sum(budgets)
        t.max_new_tokens_src = results[0][3]
        t.n_cap = sum(1 for c, b in zip(counts, budgets) if c is not None and b is not None and c >= b)
        return segs

    async def _embed_chunk(self, i: int, a: int, length: float, pcm, segs: list[transcript.Segment],
                           embed_ms: list[float]) -> list[linking.Item]:
        """Embed each local speaker of chunk ``i`` (starting at sample ``a``)."""
        rate = audio.SAMPLE_RATE
        ranges = linking.speaker_ranges(segs, length, self.s.link_max_s)
        if not ranges:
            return []
        await self.link_ready.wait()
        items = linking.make_items(i, a / rate, length, segs, ranges)
        clips = [linking.gather(pcm, rate, a, ranges[it.speaker]) for it in items]

        def run():
            t0 = time.perf_counter()
            out = []
            for clip in clips:
                # < 0.2 s cannot give a usable embedding; such a speaker keeps its own label.
                try:
                    out.append(self.embedder.embed_pcm(clip) if clip.size >= 0.2 * rate else None)
                except ValueError as exc:
                    print(f"[moss_longform] speaker embedding failed: {exc}", file=sys.stderr, flush=True)
                    out.append(None)
            embed_ms.append((time.perf_counter() - t0) * 1000)
            return out

        loop = asyncio.get_running_loop()
        for it, e in zip(items, await loop.run_in_executor(self._link_pool, run)):
            it.emb = e
        return items

    # --- route ---------------------------------------------------------------------------------

    async def transcriptions(self, request: web.Request) -> web.StreamResponse:
        t = Timing("transcriptions")
        loop = asyncio.get_running_loop()
        held = 0  # body-budget bytes: the body plus parse_multipart's copy of the file
        try:
            length = request.content_length
            if length is not None and length > MAX_BODY:
                t.status = 413
                return _json_error(413, f"request body over {MAX_BODY} bytes")
            want = 2 * _body_reservation(request)
            try:
                await asyncio.wait_for(self.body_budget.acquire(want), self.s.buffer_wait_s)
            except TimeoutError:
                t.status, t.error = 503, "body buffer budget full"
                return _json_error(503, "too many large uploads in progress on this replica; retry later")
            held = want
            try:
                body = await asyncio.wait_for(_read_body(request), self.s.body_read_timeout_s)
            except TimeoutError:
                t.status, t.error = 408, "body read timed out"
                return _json_error(408, "request body not received in time")
            if body is None:
                t.status = 413
                return _json_error(413, f"request body over {MAX_BODY} bytes")
            if 2 * len(body) < held:
                self.body_budget.release(held - 2 * len(body))
                held = 2 * len(body)
            up = await loop.run_in_executor(self._encode_pool, parse_multipart, body,
                                            request.headers.get("Content-Type", ""))  # fmt: skip
            if up.file is None:
                t.status = 400
                return _json_error(400, "multipart field 'file' is required")
            if self.s.chunk_s <= 0:
                # Single pass: forward first; probe the duration alongside, for the log only.
                probe = loop.run_in_executor(self._prep_pool, audio.fast_duration_s, up.file)
                t.prep_ms = (time.perf_counter() - t.t0) * 1000
                return await self._single(request, body, up, None, t, probe)
            # Container duration first (in-process header read); decode only audio that will be chunked.
            dur = await loop.run_in_executor(self._prep_pool, audio.fast_duration_s, up.file)
            if dur is not None and not self._chunking(dur):
                t.prep_ms = (time.perf_counter() - t.t0) * 1000
                return await self._single(request, body, up, dur, t, None)
            if dur is not None and dur > self.s.max_audio_s:
                return self._too_long(dur, True, t)
            # Reserve the most a capped decode can return (a header can be missing or wrong),
            # then shrink to the decoded length.
            reserved = self.s.max_audio_s
            try:
                await asyncio.wait_for(self.audio_budget.acquire(reserved), self.s.buffer_wait_s)
            except TimeoutError:
                t.status, t.error = 503, "audio buffer budget full"
                return _json_error(503, "too much long audio in progress on this replica; retry later")
            try:
                pcm = await self._decode(up.file, t)
                dur = pcm.shape[0] / audio.SAMPLE_RATE
                if dur < reserved:
                    self.audio_budget.release(reserved - dur)
                    reserved = dur
                t.audio_s = dur
                t.audio_tokens_est = int(math.ceil(dur * AUDIO_TOKENS_PER_S))
                t.prep_ms = (time.perf_counter() - t.t0) * 1000
                if not self._chunking(dur):
                    del pcm
                    return await self._single(request, body, up, dur, t, None)
                # Only the PCM is needed from here on; drop the upload's copies of the file.
                body = up.file = None
                self.body_budget.release(held)
                held = 0
                segs = await self._run_chunks(up, pcm, dur, t)
            finally:
                self.audio_budget.release(reserved)
            t.status = 200
            fmt = up.fields.get("response_format", "json")
            if fmt == "verbose_json":
                return web.json_response(transcript.to_verbose_json(segs, dur, up.fields.get("language")))
            raw = transcript.to_raw(segs)
            if fmt == "text":
                return web.Response(text=raw)
            return web.json_response({"text": raw, "usage": None})
        except audio.AudioTooLong as exc:
            return self._too_long(exc.duration_s, exc.exact, t)
        except audio.AudioError as exc:
            t.status, t.error = 400, type(exc).__name__
            return _json_error(400, str(exc))
        except UpstreamError as exc:
            t.status, t.error = exc.status, f"upstream HTTP {exc.status} ({len(exc.body)} B body)"
            return web.Response(status=exc.status, body=exc.body, headers={"Content-Type": exc.content_type})
        except aiohttp.ClientConnectionError as exc:
            t.status, t.error = 503, type(exc).__name__
            return _json_error(503, f"engine not reachable: {exc}")
        finally:
            self.body_budget.release(held)
            self._log(t)

    def _too_long(self, dur: float, exact: bool, t: Timing) -> web.Response:
        t.status, t.error = 413, "audio too long"
        if exact:
            t.audio_s = dur
        length = f"{dur:.0f} s" if exact else f"longer than {self.s.max_audio_s:.0f} s"
        return _json_error(413, f"audio is {length}; this deployment accepts at most "
                                f"{self.s.max_audio_s:.0f} s (MOSS_MAX_AUDIO_S)")  # fmt: skip

    async def _decode(self, data: bytes, t: Timing):
        async with self.decode_sem:
            pcm, info = await audio.decode_long(
                data, self._prep_pool, parallel=self.s.prep_parallel,
                min_parallel_s=self.s.effective_chunk_trigger_s, workers=self.s.prep_threads,
                min_seg_s=self.s.prep_min_seg_s, fallback=self.s.prep_seam_fallback,
                max_s=self.s.max_audio_s,
            )  # fmt: skip
        t.decode = info
        return pcm


def main(settings: Settings) -> None:
    proxy = Proxy(settings)
    print(f"[moss_longform] listening {settings.listen_host}:{settings.listen_port} -> {settings.upstream} "
          f"settings={settings}", file=sys.stderr, flush=True)  # fmt: skip
    web.run_app(proxy.app(), host=settings.listen_host, port=settings.listen_port,
                access_log=None, print=None)  # fmt: skip
