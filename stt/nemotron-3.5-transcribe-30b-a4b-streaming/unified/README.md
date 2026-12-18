# NVIDIA Nemotron-3.5-Transcribe-30B-A4B — Unified Real-time

Nemotron 3.5 Transcribe over [baseten-stt](https://github.com/basetenlabs/baseten-stt)'s
unified WebSocket protocol (`/v1/realtime`). The model itself is batch-only; baseten-stt
turns it into a real-time endpoint the same way it serves Whisper and Qwen3-ASR:

- **Turns** end on `client_flush` (the client sends `input_audio_buffer.flush`) or
  `server_vad` (the server's Silero VAD ends the turn on silence).
- **Finals** decode the whole turn once.
- **Partials** (opt-in per session) re-decode the trailing 8 s of the turn on the session's
  negotiated interval. They are `replace`-style: each supersedes the last.

Listed in the Model Library as "NVIDIA Nemotron 3.5 Transcribe 30B-A4B (Real-time)", next to
the batch preset. Serves NVIDIA's public checkpoint, as the batch preset does.

## How it is built

The Qwen3-ASR unified preset (`stt/qwen3-asr-1.7b-streaming/unified`) loads vLLM in-process.
That doesn't work here: the model needs NeMo Speech's vLLM plugin on vLLM 0.32 with a CUDA 13
torch stack (NVIDIA validates Python 3.13), while baseten-stt runs on the server image's Python
3.12 with its own pins. So:

| Piece | What |
|---|---|
| Server | `baseten/stt-server:0.4.1` (baseten-stt v0.4.1), Python 3.12. Results below predate it unless marked 0.4.1 |
| Backend | `packages/nemotron_stt`: the template's stream unchanged except for the name, and an engine that calls a sidecar |
| Engine | The batch preset's `vllm serve` (`stt/nemotron-3.5-transcribe-30b-a4b/rtx-pro-6000/batch`, NVIDIA's model-card flags: MTP-8, FP32 SSM state, utilization 0.94, 65,536-token window, no async scheduling; thinking off), launched by `build()` from `/opt/nemo-speech/venv` on `127.0.0.1:8000` |
| Decode | One `/v1/chat/completions` request per final or partial: the turn's PCM as WAV, prompt "Transcribe this audio." unless the session sets a language or context (below) |
| Cancel | Cancelling a decode closes its request; vLLM aborts requests whose client disconnected |
| CUDA toolchain | The slim image has no CUDA toolkit, but FlashInfer JIT-compiles its ReplaySSM (`checkpointing_ssu`) module and Triton its kernels at start (fused-MoE and sampling come prebuilt from `flashinfer-jit-cache`), with the CUDA 13 wheels (nvcc, crt, nvvm, nvrtc) and ninja the lock installs into the venv; the sidecar points `CUDA_HOME` at them |

Weights, build and engine envelope match the batch preset (see its README):

- **Weights.** The public `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B` at revision
  `a188fff`, mounted at `/app/checkpoint/model` (`BASETEN_MODEL_PATH`). No secret is needed.
  The pinned Speech commit registers the public `config.json`'s architecture name, so no
  `--hf-overrides`.
- **Build.** The model card's locked install, with the batch preset's pins. The one difference
  is the CUDA toolchain from wheels above, because this image has no `/usr/local/cuda`.
- **Envelope.** The batch preset's `vllm serve` flags, written out in
  `packages/sidecar/start_vllm.sh`, and its `environment_variables`. The sidecar drops only
  the CTC timestamp middleware and listens on localhost.
- **Turn length.** stt-server (since 0.2.0) cuts a turn at 29 s (`BASETEN_STT_MAX_TURN_S`, unset here),
  as for the other unified presets, and the final says `ended_by: max_turn_length`. That keeps
  a final's decode bounded. The model's 65,536-token window would hold about an hour per turn,
  so the cap can be raised (up to 3600, or `0` for none) at the cost of final latency.

No probe answers until the sidecar is ready and warm. Before the prebuilt FlashInfer kernels
below, a cold start (deploy `3y6elmn`, vLLM 0.32, no BDN startup cache yet) took 712 s of engine init, about 6 min of it silent after "Warming up
Mamba2" while FlashInfer and Triton JIT-compile, and was ready ~20 min after the deployment was
created. The BDN startup cache (`ORG_ENABLE_BDN_STARTUP_CACHE`) publishes the JIT caches once a
replica is ready and restores them on later starts of the same deployment, per GPU type; a new
deployment starts cold. Leave `VLLM_CACHE_ROOT`, `TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR` and
`FLASHINFER_WORKSPACE_BASE` unset: pointed at the shared `/cache/org` mount, they left the engine
idle (about 0 CPU) after "Warming up Mamba2" until the startup check killed it (#1077), which
looked like a 25-45 min kernel compile but was not. FlashInfer's prebuilt `flashinfer-jit-cache`
wheel (sm120f provider) skips the fused-MoE and sampling compiles: cold engine init
was 328 / 315 s against 712 s, with SSU autotuning enabled. Serving performance
takes priority over cold-start time, so ReplaySSM (`checkpointing_ssu`) autotuning
remains enabled and backend selection is unchanged. The experimental SSU skip and
saved tuning file are not shipped; performance parity was not benchmarked across
GPU architectures. On vLLM 0.28 the wheel stalled ~3% of finals for 2-8 s; on 0.32 the
finals tail matched the run without it (c1 p99 1690 ms both, c32 p99 2189 vs 2254 ms). `build()`
then decodes 1-29 s turns of seeded noise, one at a time and then 32 at once, so the first
decodes' Triton compiles happen before the replica reports ready (`NEMOTRON_WARMUP=0` skips it).

After startup a thread watches the sidecar. baseten-stt's probes only check that the backend was
built, so if vLLM exits the thread stops the server (SIGTERM, then a hard exit after 30 s) and the
platform replaces the replica, instead of keeping one that fails every decode.

A decode that stops on `max_tokens` (12 tokens per second of audio, about 4x the model's rate) is
usually the model answering the audio as a chatbot would instead of transcribing it. The answer
guard (`NEMOTRON_ANSWER_GUARD`, `1` by default, ported from the [H100](../h100/README.md) preset
as `unified-nvfp4` has it) retries such a decode once, and one that opens like an answer ("I'm
sorry", "I cannot", ..., as whole words, so "As an airline" does not match), under the card's ASR
instruction (`Language: as spoken` under `auto`). A retry that answers too, runs out of tokens, or
comes back blank is an empty transcript, not a failed turn; a retry that repeats the first decode
word for word is kept. Named-language sessions get no retry (their prompt already is the card's):
an uncapped decode there that only opens like an answer ("I can't sleep") is kept, and a capped
one is an empty transcript. Each retry, keep and drop logs one line (outcome, audio seconds,
tokens, retry ms; no text or language), and `engine.GUARD_COUNTS` counts the outcomes
(`retries`, `retry_empty`, `kept_named_language`, `empty_fallbacks`, ...). With `NEMOTRON_ANSWER_GUARD=0` a capped decode fails the turn with
`transcription.failed` and the session continues.
A partial tick whose audio hasn't changed since the last partial is skipped.

### Language and context

The model takes both as instructions, so the backend writes them into the decode's prompt
(`engine.prompt_for`). A client sets them with `session.update`, and every decode in the
session, partials included, carries them:

| Session sets | Prompt |
|---|---|
| Nothing (`language` defaults to `auto`) | `Transcribe this audio.`, as measured below |
| `language: "en"` (any of the card's 40, as BCP-47 codes) | The card's verbatim ASR instruction with the language named: `Audio transcription. Language: English. Wording: verbatim, including fillers and repetitions. Formatting: punctuation and capitalization. Output: transcript only.` |
| `context.text` | Appended to the instruction as written: domain framing, or a further instruction such as the card's near-field one (`Transcribe only the speaker nearest to the microphone. Do not transcribe any other voices.`) |
| `context.keyterms` | Appended in the card's contextual-ASR form: `Context terms: <term>, <term>.` |

The context slot holds 256 words across text and terms.

#### On noisy telephone audio

16 τ-voice retail calls (111 min of the caller's side: 8 kHz μ-law with street, metro, crowd
and TV noise), replayed through a voice-agent chain into this preset, every session with the
same turns from one Silero VAD pass. Scored against what the simulated caller said:

| Session sets | Caller words wrong or missed | of which missed | Words added | WER | Digit runs caught | Final after VAD stop, p50 |
|---|---|---|---|---|---|---|
| Nothing (`auto`) | 26.5% | 14.0% | 20.5% | 47.0% | 75/104 | 0.53 s |
| `language: "en"` | 26.1% | 14.9% | 16.7% | 42.8% | 77/104 | 0.53 s |
| `en` + the card's near-field `context.text` | 34.7% | 24.3% | 4.0% | 38.7% | 58/104 | 0.51 s |
| *Nemotron ASR NIM, for reference* | *24.7%* | *16.0%* | *2.2%* | *26.9%* | *76/104* | *~0 s* |

Most added words are background voices transcribed as the caller's. With `auto` some come out
in their own language -- in a full 114-call τ-voice run, 717 of 4,296 finals were Tamil,
Russian or Chinese -- and on noise-only turns the model sometimes answers instead of
transcribing ("I'm sorry, I cannot provide a transcription...": 15 finals here with `auto`,
3 with `en`, 0 with near-field).

- **`language`:** name it when it's known. `en` removed most of the added words at no cost to
  the caller's.
- **Near-field:** keeps other voices out, but also drops parts of the caller on noisy phone
  audio, a third of the digit runs among them. Not a default for phone agents.
- **Key terms:** not measured here yet.

## Results

### Public checkpoint (PR CI)

The PR's b10-bench run (`run-851f331762a3`, `workload.json`'s cells, 1x RTX PRO 6000, partials
on) on the public checkpoint at `a188fff`, served by stt-server 0.2.0. 0 errors.

| | c1 | c32 |
|---|---|---|
| Final latency p50 / p90 | 1,267 / 1,396 ms | 1,493 / 1,885 ms |
| Time to first partial p50 | -197 ms | 799 ms |
| Throughput | 0.09 streams/s | 2.07 streams/s |

| WER (naive, 150 samples, concurrency 8) | Final | Partial |
|---|---|---|
| pipecat | 1.44% | 20.73% |
| mu-bench-full | 22.61% | 27.31% |

The c1 p99 (50 s) is the one stalled stream per run noted under the v1.0.1 results below.

### Earlier runs on v1.0.1

Everything below was measured on v1.0.1 with the same model-card flags, downloaded from NGC,
before this preset moved to the public checkpoint. (The v1.0.1 deployments passed
`--mamba-cache-mode all`; with prefix caching off vLLM 0.28.0 resolves that to `none`, as this
preset now states.)

#### v1.0.1, model card recipe

b10-bench (`baseten_stt_unified`, pipecat, partials every 0.5 s, 1x real time, 0.5 s server
VAD), deployment `wl5vzd03` / `w60m272` on 1x RTX PRO 6000. 528 streams in all, 0 failed.
Final latency is from the end of the turn's audio to its final transcript.

| Cell | Result |
|---|---|
| Quality, `client_flush`, 100 clips, concurrency 8 | naive WER 1.27% |
| Quality, `server_vad`, 100 clips, concurrency 8 | naive WER 1.61% |
| Latency, `client_flush`, 64 clips, concurrency 1 / 8 / 16 / 32 | final p50 1.26 / 1.36 / 1.40 / 1.51 s |
| Latency, `server_vad`, 64 clips, concurrency 1 / 8 / 16 / 32 | final p50 0.76 / 0.88 / 0.83 / 0.93 s; p99 at 8-32 2.1-2.5 s |

On the EA checkpoint (MTP-4 + async, 0.2 s server VAD) the same set measured 2.24%
(`client_flush`) and 6.56% (`server_vad`) WER, and `client_flush` final p50 1.24 -> 1.64 s.

- **First sessions after boot returned nothing** in these runs. The first decodes JIT-compile
  Triton kernels (vLLM logs `eagle_*` and `_causal_conv1d_fwd_kernel` compiles), the client
  closes, and the server's 5 s drain gives up. The startup warmup now runs those decodes before
  the replica reports ready.
- **One concurrency-1 stream per run stalls ~55 s.** It happened in both modes here, and once
  (57 s) on the EA checkpoint. It is not a kernel compile (no JIT warnings in that window), and
  it doesn't recur at concurrency 8-32, which replay the same 64 clips. Cause not found.

## Capacity

### stt-server 0.4.1 (#1493)

On stt-server 0.4.1 with `BASETEN_STT_VAD_MODE=batched` and `BASETEN_STT_PIPELINE=direct` (the
preset defaults since #1493), one replica holds about **128 server_vad streams** at a client
TTFS p90 of ~1.5 s, so `predict_concurrency` is 128 and `BASETEN_STT_MAX_SESSIONS` 130 (they
were 32 and 48; the sweeps below raised them further to find the knee). Client TTFS p90 (pipecat
short turns, b10-bench, 180 s sustained per level, every request successful unless marked *):

| Streams | pool + pipecat (server defaults) | batched + pipecat | pool + direct | batched + direct |
|---:|---:|---:|---:|---:|
| 64 | 1.20 s | 1.22 s | 1.22 s | 1.21 s |
| 96 | 1.31 s | 1.31 s | 1.34 s | 1.30 s* |
| 128 | 2.65 s | 1.49 s | 1.93 s* | 1.45 s |
| 160 | | 3.90 s* | 3.85 s | |
| 192 | | 4.77 s* | 4.53 s | |

All four arms ran on ali-ue1-prod-1. A matched pair on aws-uw2-prod-2 (the final head):

| Streams | pool + pipecat | batched + direct (shipped) |
|---:|---:|---:|
| 96 | 1.39 s | 1.37 s |
| 128 | 4.68 s | 1.56 s |
| 160 | 9.54 s | 4.06 s |
| 192 | 10.94 s (97 RTFx) | 5.03 s (127 RTFx) |

\* One turn of the cell failed on a decode that ran to `max_tokens` (about 1 turn in 2,000 in
every arm; this preset had no answer guard then), so the cell is excluded from ranking. WER was
unchanged across arms (pipecat 1.30-1.40%, mu-bench-full 22.4-22.9% naive, 250 samples). Records:
`model-scout/experiments/stt/nemotron-3.5-transcribe-30b-a4b-streaming/study-stt041-rtx.md`.

### Earlier (v1.0.1)

On v1.0.1, one replica sustains about **32 real-time streams** with partials every 0.5 s. Past that, latency
grows by tens of seconds while completed streams level off at ~2.3-3.1/s, so `predict_concurrency`
was 32 until stt-server 0.4.1 (above).

High-concurrency sweeps (b10-bench, 128-256 pipecat clips per level, caps lifted to 256
connections / 288 sessions so the server, not admission, sets the limit). Final latency p50:

| Streams | RTX PRO 6000, MTP-8 (`31rp519`) | H100, MTP-8 (`q92n585`) | RTX PRO 6000, MTP-2 + async (`wdxjlrk`) |
|---|---|---|---|
| 32 | **1.65 s / 0.98 s** | 1.82 s / 1.27 s | 2.23 s / 1.42 s |
| 64 | 10.8 s / 7.3 s | 8.1 s / 8.2 s | 7.9 s / 7.9 s |
| 128 | 25.1 s / 21.0 s | 25.0 s / 15.6 s | 18.8 s / 19.4 s |
| 256 | 32.2 s / 14.2 s (72% `server_vad` streams failed) | 26.1 s / 27.1 s | 45.4 s / 24.5 s |
| Completed streams/s, 64-128 | 2.8-3.1 | 2.4-3.0 | 2.3-3.1 |

Each cell is `client_flush` / `server_vad`. Runs:
[run-acda244e0d09](https://batch-bench.internal.basetensors.com/?view=runs&run=run-acda244e0d09),
[run-e3710f134eea](https://batch-bench.internal.basetensors.com/?view=runs&run=run-e3710f134eea),
[run-a03f0db0ccaf](https://batch-bench.internal.basetensors.com/?view=runs&run=run-a03f0db0ccaf).
With the shipped caps (32 connections, 48 sessions;
[run-8d6c1644e7ad](https://batch-bench.internal.basetensors.com/?view=runs&run=run-8d6c1644e7ad)),
latency stays at 1.6 s / 1.0 s through 48 streams, and streams past the cap fail instead of
queueing: 5-15% at 64 and ~50% at 128.

- **H100 doesn't raise the ceiling.** The 64 GB checkpoint leaves 7.6 GiB of KV cache at 0.94
  utilization (vLLM: "maximum concurrency for 65,536 tokens per request: 7.88x"), so vLLM runs
  7-13 requests at once and queues up to ~200.
- **MTP-2 + async scheduling doesn't either.** It removed vLLM's queue (up to 43 running, 0
  waiting, KV cache at most 35%) without changing throughput, and is slower at 32 streams.
- **The limit is upstream of the vLLM engine.** GPUs were ~50-65% busy and the container used
  ~2.5 of its 15 CPU cores with no throttling, which points at a single-threaded process
  (baseten-stt's server or vLLM's single API server) rather than the GPU. Not yet confirmed with
  per-process CPU.

## Compared with Nemotron ASR Streaming

The motivation for these sweeps: whether Nemotron Transcribe can replace
[Nemotron ASR Streaming](../../nemotron-asr-streaming-0.6b/streaming-multilingual/README.md) (0.6B
cache-aware RNNT, NIM 1.4.0) as a voice agent's STT. Its numbers are from that preset's
2026-10-09 sweep, not rerun here.

| 1x H100 | Nemotron Transcribe (this preset, v1.0.1) | Nemotron ASR Streaming |
|---|---|---|
| Model | 30B MoE speech LLM (~4.3B active) | 0.6B streaming RNNT |
| Streams within real time | ~32 | ~416 |
| Final latency at that load (p50) | 1.3-1.8 s | 0.51 s (p95 0.75 s) |
| At 128 streams | p50 15.6-25.0 s | p50 0.32 s, p95 0.34 s |
| At 256 streams | p50 26-27 s | p50 0.43 s, p95 0.56 s |
| Where it saturates | between 32 and 64 streams | ~450 streams (4.6 s at 512) |
| Limiting factor | per-request work upstream of vLLM; KV cache on H100 | NIM's WebSocket bridge (gRPC holds 0.8 s at 1000) |
| WER, pipecat streaming | 1.3% (`client_flush`) / 1.6% (`server_vad`) | not measured on these clips |

Per GPU, Nemotron ASR Streaming serves roughly 13x the concurrent streams at a third to a fifth
of the latency, so replacing it with Transcribe means roughly 13x the GPUs for the same traffic,
in exchange for Transcribe's accuracy. Read the ratio as an order of magnitude: the harnesses,
audio (short pipecat turns here, ~65 s streams there) and latency definitions differ.

Levers not yet measured: partials every 1-2 s instead of 0.5 s (fewer decodes per stream), the
FP8 checkpoint (more KV cache), and more server processes (`--api-server-count`, baseten-stt
workers) if the single-process hypothesis holds.

## FlashInfer autotune reuse (on by default)

`NEMOTRON_AUTOTUNE_REUSE=1` lets a warm start skip FlashInfer's start-time tuning for the ops
in the autotune file the BDN startup cache restored. vLLM 0.32 loads that file but FlashInfer
0.7.0.post1 still re-profiles `checkpointing_ssu` every start (its cold-L2 policy ignores file
entries while tuning). `packages/sidecar/autotune_hook/sitecustomize.py` runs inside vLLM right before kernel warmup loads the file and
skips only when the file is the one vLLM resolves for this exact config (same vLLM config hash),
is the only one in the cache, and matches the installed FlashInfer version and this GPU's name.
Cold starts and mismatches tune as before and log `autotune_reuse:` with the reason. `0` opts
out. Same implementation as the H100 streaming preset, vendored here.

`NEMOTRON_DIAG_RESTART_ONCE=1` (diagnostic) starts vLLM twice in the container so the reuse is
measured on a warm start; see `packages/sidecar/start_vllm.sh`.

`NEMOTRON_DIAG_WARMUP_PROFILE=1` (diagnostic) profiles the STT warmup, which takes ~85 s on RTX PRO
6000 against ~3 s on H100 (one 1 s and one 8 s turn). It runs the warmup twice and logs, per turn
(`diag[...]` lines), vLLM's request-time histogram deltas, CPU per sidecar process and thread with
GPU utilisation every 10 s, SIGUSR2 Python stack dumps of the vLLM processes and the growth of each
JIT cache directory (CUDA driver, Triton, Inductor, vLLM, FlashInfer). With
`NEMOTRON_DIAG_RESTART_ONCE=1`, boot 1 runs it as well, so boot 2's first pass shows whether
on-disk caches remove the cost. Logs carry no request content.

What it found (exec-13, q9opglx): the 1 s and 8 s turns spend 27.6 s and 53.3 s in prefill, all of
it in the MTP draft's FlashAttention 2 call (`vllm_flash_attn.flash_attn_varlen_func`) with the
engine at 100% CPU and the GPU idle, and each adds one entry (19.2 / 31.5 MiB) to the CUDA driver's
JIT cache. vLLM 0.32's `_vllm_fa2_C` ships only sm_80 SASS and compute_80 PTX, so on sm120 the
driver compiles each FA2 kernel variant from PTX at first use (H100 runs FA3, sm_90 SASS). A
second pass in the same process takes 5 s. The BDN startup cache already persists the driver cache
(`CUDA_CACHE_PATH`), so later cold starts should skip it. `NEMOTRON_ATTENTION_BACKEND` (default
unset) moves attention off FA2 (`TRITON_ATTN`, `FLASHINFER`). exec-14 showed that
`--attention-backend` alone moves only the backbone: vLLM 0.32 auto-selects the MTP draft's
backend unless `speculative_config.attention_backend` is set, so the draft stayed on FA2 and the
warmup still took 75.9 s (FlashInfer) / 74.2 s (Triton). The start script now sets the draft's
backend too; `NEMOTRON_DRAFT_ATTENTION_BACKEND` overrides it separately (`auto` = vLLM's pick).

`FLASHINFER` for backbone and draft removes the FA2 warmup JIT (exec-18, qe7219p: boot1 warmup
pass 1 10.8 s instead of 74-85 s) but is opt-in, not the default. Across cold starts on
ali-ue1-prod-1 it served with a c32 tail (client p95 ~2.2-2.3 s and p95 time to first partial
~1.0 s, against ~1.75 s / ~0.7 s) in 10 of 14 runs (exec-19, 20, 22, 23, 25, 27, 28, 31, 32,
33; clean in exec-18, 21, 24, 29), with or without prebuilt FlashInfer modules. Every vLLM-auto
(FA2) baseline on that cluster served cleanly (exec-26, 34). c1 and WER did not change. The
cause is not identified. Triton for both (exec-16) also removes the JIT but raises c32 p95 by
~30%. So the default stays vLLM's pick (FA2): a deployment's first cold start pays the ~85 s
warmup JIT once, and the BDN startup cache restores the driver cache (`CUDA_CACHE_PATH`) for
later starts.

No FlashInfer module is prebuilt into the image. Image-built sm120f `checkpointing_ssu` and
`trtllm_utils` cut cold start by ~55 s (init engine 190 vs 248 s here, 268 vs 323 s on the batch
preset), but on the batch preset they raised c1 server p50 in all three cold starts that used them
(445 / 496 / 569 ms against 302-373 ms; c96 and p95 unchanged; exec-43, 44, 50 vs 45-49), so they
were dropped again. A cold start JIT-compiles `checkpointing_ssu` (~55 s) as main does.

## Tests

```bash
PYTHONPATH=stt/nemotron-3.5-transcribe-30b-a4b-streaming/unified/packages \
  uv run --no-project --python 3.12 --with pytest --with pytest-asyncio --with httpx \
  --with <path to baseten-stt> pytest stt/nemotron-3.5-transcribe-30b-a4b-streaming/unified/tests -q
```

The stream tests are the template's. The engine tests cover the request body, response
parsing, the empty-output and truncated cases, cancellation, sidecar startup failure, the
sidecar supervisor and the warmup audio. One stream test covers skipping unchanged partials.
`tests/test_answer_guard.py` covers the answer guard: each outcome (a blank retry, empty text or
no choices, included), its counters, whole-word prefix matching, a named-language answer-like
transcript kept, the guard turned off, and that its log lines carry no text.

`tests/test_autotune_reuse.py` (standard library and pytest only) covers the reuse decision and
the hook against a stand-in vLLM:
`python -m pytest stt/nemotron-3.5-transcribe-30b-a4b-streaming/unified/tests/test_autotune_reuse.py`.

## CI perf gate override (#2248)

The PR's STT benchmark gate for the answer guard was overridden with the `perf-override` label,
approved by the PR owner. Attempt 1 had one cell outside the 10% band (c1 server latency 177 to
219 ms on the pipecat set), which the placement evidence in PR comment 7825004101 attributes to
cluster placement rather than the change; the one allowed rerun stalled in the bench harness
(45/128 sessions, 4 h timeout) and gave no verdict. Benchmark comment: 7818214546.