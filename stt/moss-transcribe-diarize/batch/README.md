# MOSS Transcribe-Diarize

[MOSS-Transcribe-Diarize 0.9B](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize)
performs multilingual transcription, speaker diarization, and timestamping in one
pass. This configuration serves it with SGLang Omni on one RTX PRO 6000.

`data/moss_pipeline.yaml` tunes SGLang Omni for that GPU: an FP8 KV cache (long-audio decode is
bound by KV reads, and the RTX PRO 6000 has about half the H100's memory bandwidth), up to 64
running requests, and larger encoder batches and request-build queues so short clips are not
starved upstream of decode. Measured against the same recipe on one H100 in bf16, with identical
b10-bench cells: 5-minute clips at 32 concurrent reach 375x real time (H100: 327) and 30-minute
clips at 16 concurrent 86x (H100: 85), with no errors.

The deployment exposes the OpenAI-compatible transcription endpoint:

```bash
curl -X POST \
  "https://model-<MODEL_ID>.api.baseten.co/environments/production/sync/v1/audio/transcriptions" \
  -H "Authorization: Api-Key <BASETEN_API_KEY>" \
  -F model=OpenMOSS-Team/MOSS-Transcribe-Diarize \
  -F file=@audio.wav \
  -F response_format=verbose_json
```

Use `response_format=json` for the raw transcript or `verbose_json` for parsed
speaker segments. For long audio, pass a larger output budget such as
`-F max_new_tokens=65536`.

## Response

`verbose_json` returns the usual OpenAI transcription envelope plus `segments`:

```json
{
  "text": "full transcript ...",
  "segments": [
    {"start": 12.34, "end": 15.67, "text": "[S1] and then we shipped it"},
    {"start": 15.90, "end": 17.02, "text": "[S0] right"}
  ]
}
```

Two things differ from what callers usually assume:

- **The speaker is an inline `[S<n>]` tag at the start of `text`**, not a field.
  Strip it yourself; there is no `speaker` key anywhere in the response. A segment
  can also arrive untagged, so treat "no tag" as a real case rather than an error.
- **Segment bounds are `start` / `end`**, not `start_time` / `end_time`. A consumer
  that assumes the longer names silently reads every segment as starting at 0.0.

Speaker labels are session-local (`S0`, `S1`, ...) and carry no identity across
requests.


## Long audio

MOSS can transcribe up to about 90 minutes in one pass, but one long sequence decodes slowly: a
1-hour file takes about 74 s. By default this preset puts `packages/moss_longform` (vendored from
the VibeVoice-ASR long-audio preset, model-registry PR #1337 head 216e0a1) in front of SGLang Omni.
Files longer than 330 s are cut at the quietest point near every 300 s, the chunks are transcribed
in parallel, and speakers are linked across chunks with WeSpeaker ResNet34-LM embeddings. Shorter
files are forwarded to SGLang Omni byte for byte.

Measured on one RTX PRO 6000, against the same preset with the proxy off (Model Scout
confirmation, `model-scout/experiments/stt/moss-transcribe-diarize/study-longform.md`):

| | Proxy off (single pass) | Default (300 s chunks) |
| --- | ---: | ---: |
| 1-hour podcast, c1, server p90 | 80.7 s | 29.3 s |
| 1-hour podcast, c1, RTFx | 48 | 156 |
| AMI meetings (16), tcpWER | 17.45% | 16.15% |
| AMI DER | 25.2% | 23.3% |
| AMI speaker-count error (MAE) | 0.125 | 0.44 |
| 5-minute podcast, c1 / c16, server p90 | 5.1 / 13.4 s | 5.2 / 13.4 s |
| pipecat WER / mu-bench-full micro WER | 2.60% / 20.70% | 2.46% / 20.82% |

**Speaker-count tradeoff.** Linking is not perfect: on chunked files the transcript tends to name
more speakers than are present (AMI: 7 extra speakers across 16 meetings vs 1 single pass; a
1-hour podcast comes back with 7-8 speaker labels; its true count was not measured). Words and
timestamps get better, labels get noisier. Callers that need exact speaker counts on long audio
can set `MOSS_PROXY=0`, which runs the plain single-pass server (the command `data/start.sh`
documents). Lowering `MOSS_LINK_THRESHOLD` below 0.20 did not improve AMI speaker counts. Shorter
chunks (`MOSS_CHUNK_S=150`) speed up 5-minute files by about a third but over-split speakers more
(MAE 0.8) and were not made the default.

Longest audio measured through the proxy: 3,599 s (1-hour podcast) and AMI meetings up to about
50 minutes, with no output-budget truncation (`n_cap=0`). MOSS writes about 8 tokens per audio
second; SGLang Omni's own budget, max(5120, 10 x seconds), applies per chunk.

Startup with the proxy on: SGLang Omni starts on 127.0.0.1:8001, the proxy listens on :8000 at
once, loads the speaker-embedding model on CPU (about 18 s) and moves it to the GPU once SGLang
Omni answers `/health` (about 1 s). `/health` and `/v1/models` return 503 until then, so
readiness waits for both.

| Variable | Default | Effect |
| --- | --- | --- |
| `MOSS_PROXY` | `1` | `0` serves SGLang Omni directly on :8000 (single pass, no proxy) |
| `MOSS_CHUNK_S` | `300` | Audio longer than 1.1 x this is chunked; `0` = one pass per file through the proxy |
| `MOSS_LINK` | `embed` | Chunked files only: `embed` links speakers across chunks; `none` keeps chunk-local labels (`S0302` = chunk 3's `S02`) |
| `MOSS_LINK_THRESHOLD` | `0.20` | Cosine similarity at which speaker clusters stop merging (lower merges more) |
| `MOSS_PREP_PARALLEL` | `1` | Chunked files only: decode long audio as 4 parallel ffmpeg segments (seams checked against a sequential decode; PNS-coded AAC can differ slightly) |
| `MOSS_MAX_AUDIO_S` | `7200` | Chunked files longer than this get 413; the decode itself stops just past it, so a file without a duration header never allocates more |
| `MOSS_MAX_BUFFERED_AUDIO_S` | `57600` | Seconds of decoded audio (32 KB/s) all chunked requests may hold at once; a request reserves `MOSS_MAX_AUDIO_S` before decoding, keeps its decoded length, and waits up to `MOSS_BUFFER_WAIT_S` (300) for room, then gets 503 |
| `MOSS_MAX_BUFFERED_BODY_MB` | `4096` | Upload bytes all transcription requests may buffer at once; a request reserves twice its Content-Length (200 MB without one) before reading its body and waits up to `MOSS_BUFFER_WAIT_S` for room, then gets 503. Bodies over 100 MB get 413 |
| `MOSS_BODY_READ_TIMEOUT_S` | `300` | Seconds a request may take to send its body once it holds its body-budget reservation; a stalled upload gets 408 and frees the reservation |
| `MOSS_MAX_TOKENS_PER_S` | unset | Output budget per request or chunk = this x seconds + `MOSS_MAX_TOKENS_BASE` (256); unset leaves SGLang Omni's default |

A chunked reply has the same shape as a single-pass one (`json`: the raw
`[start][Sxx]text[end]` transcript; `verbose_json`: segments with inline `[Sxx]` tags), with
file-wide timestamps. Each request logs one `timing` line: audio length, chunks, decode, queue
and generation time, linking time, completion tokens (counted with the checkpoint tokenizer)
against the output budget and how many requests or chunks used all of it (`n_cap`).

Engine knobs for sweeps: `MOSS_MAX_RUNNING_REQUESTS`, `MOSS_CUDA_GRAPH_MAX_BS`,
`MOSS_MEM_FRACTION_STATIC`, `MOSS_EXTRA_SERVE_ARGS`, and `MOSS_FACTORY_ARGS_JSON` /
`MOSS_SERVER_ARGS_JSON`, which are merged into `data/moss_pipeline.yaml`'s asr stage.
Tests: `PYTHONPATH=packages python3 -m pytest packages/moss_longform/tests -q` (needs aiohttp,
numpy, pyyaml, pytest and ffmpeg; torch for some tests).