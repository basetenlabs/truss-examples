# Cohere Transcribe 2 (batch, FP8 encoder, RTX PRO 6000)

[CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) is a
2B-parameter speech recognition model for 14 languages (ar, de, el, en, es, fr, it, ja, ko, nl,
pl, pt, vi, zh): a FastConformer encoder and a lightweight Transformer decoder. It detects the
spoken language when none is given and can return word timestamps.

This preset serves it with vLLM's OpenAI-compatible `/v1/audio/transcriptions` route on one
RTX PRO 6000: BF16 weights, with the encoder's linear layers run in static FP8 (see
[FP8 encoder](#fp8-encoder-default-on)) and vLLM's prefill schedule interval set to 6 (see
[Prefill interval](#prefill-interval-default-6)). It loads
[CohereLabs/cohere-transcribe-2.0-vllm](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-vllm)
(the same weights in vLLM's layout) on the `vllm/vllm-openai:cohere-asr-v2` image, pinned by
digest, with the server flags from that model card. `data/start.sh` lists the flags and the few
deviations.

## Example: transcribe an audio file

```python
from openai import OpenAI

model_id = ""  # place model ID here

client = OpenAI(
    api_key="BASETEN-API-KEY",
    base_url=f"https://model-{model_id}.api.baseten.co/environments/production/sync/v1",
)

with open("audio.wav", "rb") as f:
    transcription = client.audio.transcriptions.create(
        model="cohere-transcribe",
        file=f,
    )

print(transcription.text)
```

Optional fields: `language` (one of the 14 codes) sets the language; without it the model
detects it. The model card advises passing it on clips shorter than 4 s when known.
`response_format="verbose_json"` with `timestamp_granularities=["word"]` returns word
timestamps (80 ms resolution in vLLM).

## Serve a fine-tuned checkpoint

- **Hugging Face checkpoint:** replace the first `weights` source in `config.yaml` with
  `hf://<org>/<repo>@<revision>`. The checkpoint must be a full model (LoRA merged) in the
  `cohere-transcribe-2.0-vllm` layout. A private or gated repo also needs
  `auth_secret_name: hf_access_token` on that weights entry.
- **Baseten training checkpoint:** add a top-level `training_checkpoints` block with its
  `artifact_references` and point `BASETEN_MODEL_PATH` at the directory it downloads.

Neither path has been deployed with a real fine-tune yet.

## Hardware

- **GPU:** RTX PRO 6000 (single)

## FP8 encoder (default on)

`CT2_FP8_ENCODER` (default `1`; `0` serves the encoder in BF16) runs the encoder's linears in FP8
(`data/ct2_fp8.py`). It reads Cohere's static activation scales (`fp8_scales.safetensors`
from CohereLabs/cohere-transcribe-2.0 @ 48365bd7, not gated, sha256-pinned), which a second
`weights:` entry mounts from BDN at `/app/ct2_fp8` so cold starts never call huggingface.co. It
quantizes the weights
of 336 encoder GEMMs to FP8 at load (7 per layer: `qkv_proj`, `linear_out`, both `gate_up_proj`
and `down_proj`, `pointwise_conv1`) and runs them on vLLM's `cutlass_scaled_mm`. `pointwise_conv2`
(48, excluded by Cohere) and the decoder stay BF16. It fails fast: anything that stops it from
quantizing every expected layer, or a first FP8 GEMM that is not finite or is more than 0.5
relative L2 away from a BF16 GEMM on the same weights, logs `ct2-fp8 FAILED: <reason>` and stops
the replica, never falling back to BF16. A clean start logs
`ct2-fp8 encoder linears quantized=336 skipped=48 kernel=...` and `ct2-fp8 first fp8 gemm ran ...`
once per engine.

## Prefill interval (default 6)

`CT2_PREFILL_INTERVAL` (default `6`; `1` adds no flag) passes `--prefill-schedule-interval 6`:
vLLM admits new requests, which carry the encoder work, at most once every 6 engine steps, and
the steps in between replay decode CUDA graphs. The encoder costs a nearly flat 23-30 ms per call
whatever the batch size (execs 17 and 19), so admitting more requests per call spreads that cost
over more audio. Short-clip throughput at 256 in flight rose 90% with no cost on long audio or
quality (see [Benchmark results](#benchmark-results)). Interval 8 gave the same 256-in-flight
throughput (-2%, inside noise) with 15% more at 128 in flight; it is a valid setting, not the
default.

## Opt-in levers (default off)

| Lever | What it does | Measured gain | Cost |
| --- | --- | --- | --- |
| `CT2_NUM_ENGINES=2` | Two vLLM engines on the GPU under CUDA MPS | Execs 8-11, before interval 6: +21% at c128 and +37% at c256 (BF16); +35% and +58% with FP8 | Opt-in and unsupported until infra confirms Default compute mode on every RTX PRO 6000 cluster (below); each engine loads its own weights and gets 0.4 of GPU memory; engines load one after another, so startup takes longer; not re-measured with interval 6 |
| `CT2_API_SERVER_COUNT=N` | N vLLM API server processes, each with its own audio decode pool | Exec 25: +26.5% at 512 in flight with 2 servers; exec 27 did not reproduce it (2 servers -21%, 3 servers -9%) | One more Python process (~1.6 cores each at 512 in flight); one engine only; 5 min audio -4% (2 servers) and -5% (3 servers) in exec 27 |
| `CT2_NUMA_PIN=1` | Runs vLLM on the GPU's NUMA node when vLLM would start unbound | None measured: a no-op in exec 15, where vLLM bound every replica itself | One `numactl` probe at startup; memory policy risk below |

`CT2_NUM_ENGINES` (default `1`, the single `vllm serve`): N > 1 runs N vLLM engines on the one GPU
under CUDA MPS (`data/b10_mps.py`, `data/ct2_engines.py`, ported from the Nano batch preset,
#1815), each with `CT2_GPU_MEMORY_UTILIZATION` / N of the GPU (0.4 each for two engines). It fails
fast, with no one-engine fallback: a GPU not in Default compute mode, an MPS daemon that does not
start or an engine that does not load logs
`[mps] compute_mode=<mode> engines_requested=N FAILED: <reason>` and stops the replica; a clean
start logs `[mps] compute_mode=Default engines=N started`.

**MPS is opt-in and unsupported.** MPS on RTX PRO 6000 is confirmed to start only on the ali,
aws-uw2-prod-2 and cor-ue13a-prod-1 clusters, and it needs the GPU in Default compute mode on
every node the preset can land on. `CT2_NUM_ENGINES` > 1 stays off by default and is unsupported
until infra confirms Default compute mode on every RTX PRO 6000 cluster.

`CT2_API_SERVER_COUNT` (default `1`, no flag; kept at 1 by exec 27): N > 1 passes `--api-server-count N`. Each API
server runs its own asyncio loop, `VLLM_MAX_AUDIO_PREPROCESS_WORKERS` decode pool and renderer,
all feeding the one EngineCore. It is refused with `CT2_NUM_ENGINES` > 1.

`CT2_NUMA_PIN` (default `0`, nothing changes): `1` runs vLLM on the GPU's NUMA node when vLLM
would otherwise start unbound ("Automatic NUMA binding unavailable on this host; starting
unbound"), which cost unbound replicas 15-40% in executions 10 and 11 (`data/ct2_numa.py`). It
wraps `vllm serve` (or each `CT2_NUM_ENGINES` engine) in `numactl --cpunodebind=N --preferred=N`
and passes `--no-numa-bind`, so vLLM does not bind the EngineCore a second time. It pins only on a
single unambiguous GPU node (sysfs and NVML agree; sysfs `-1` or NVML naming several nodes skips)
that shares a CPU with the container's affinity, after `numactl <args> true` succeeds, and leaves
vLLM's own binding alone when it applies. Every start logs `[ct2] numa_pin node=N applied` or
`[ct2] numa_pin skipped reason=<reason>`; a skip never stops the replica.

**NUMA pin risk.** A hard memory bind to one node can OOM-kill a host: INC-11669 (2026-12-02) was a
host OOM storm on cir-ue1-prod-1 caused by SGLang's automatic NUMA binding pinning each worker to
one socket's memory ([#mp-alerts](https://basetenlabs.slack.com/archives/C090QPQTHLH/p1796248926282989)).
This pin uses only `--cpunodebind` plus `--preferred`, the policy vLLM's own automatic binding
applies (`vllm/utils/numa_utils.py:428` and `:479-481` in the pinned image), so memory still
spills to other nodes when node N fills; it never uses `--membind` or `--numa-bind-nodes`. It stays
opt-in and should be validated on more nodes and clusters before it becomes a default.

## Encoder CUDA graphs (not adopted)

The encoder runs eagerly: vLLM's Cohere model does not implement encoder CUDA graphs. A graphed
encoder is being studied on a separate draft (#1860) and is not part of this preset, because some
of its outputs are wrong. In execs 18, 20 and 23, 1.5-27% of graph replays differed from the
model's own eager encoder (relative error 0.12-0.49), more often in BF16 than in FP8. Graph replay
matches the same padded, segmented batch layout run eagerly bit for bit, so capture and replay are
not the cause; the mismatch is between that padded layout and the model's own encoder, and its
cause is under investigation on #1860. Earlier speed results (execs 13 and 16: 7-8% slower on two
MPS engines; exec 18: 8-12% lower server p50 at c1) used the same layout and are not trusted
until that is fixed.

Unit tests: `PYTHONPATH=data python3 -m pytest tests` (no GPU).

## Benchmark results

The default config is one engine, FP8 encoder, prefill interval 6, `predict_concurrency` 256, no
MPS and no NUMA pin. Throughput is RTFx (audio seconds per wall-clock second); pipecat cells sum
eight bench clients; all cells below had 0 errors.

**Prefill interval 6** (exec 24, one FP8 engine each, same run:
[`batch-e24-pi6-confirm/results.json`](https://github.com/basetenlabs/model-registry/blob/5287d50541cade44f3f5d4729a85cc28047e7e75/model-scout/experiments/stt/cohere-transcribe-2.0/batch-e24-pi6-confirm/results.json)). The c256 gain reproduced in exec 19 (+105%, an estimate from unaligned
cells) and exec 21 (+86%), each against its own control.

| Cell | Interval 1 | Interval 6 | Change |
| --- | --- | --- | --- |
| pipecat, c256 | 2,115 | 4,018 | +90% |
| pipecat, c128 | 2,061 | 2,501 | +21% |
| pipecat c128, worst-client p90 | 1,019 ms | 608 ms | -40% |
| pipecat c1, client p50 | 317 ms | 246 ms | -22% |
| podcast 5 min, c16 | 2,874 | 2,891 | +0.6% |
| podcast 1 h, c16 | 4,701 | 4,686 | -0.3% |
| WER pipecat / mu-bench full (250 clips) | 1.49% / 22.96% | 1.51% / 23.01% | +0.02 / +0.05 pt |

**FP8 encoder** (exec 15, one engine each, interval 1, both replicas NUMA-bound by vLLM:
[`batch-e15-fp8-numa/results.json`](../../../../model-scout/experiments/stt/cohere-transcribe-2.0/batch-e15-fp8-numa/results.json)). WER is on 1,000 clips
per suite.

| Cell | BF16 encoder | FP8 encoder | Change |
| --- | --- | --- | --- |
| podcast 1 h, c16 | 3,239 | 4,724 | +46% (+44% on the matched pinned pair, 3,239 vs 4,664) |
| podcast 5 min, c16 | 2,525 | 2,975 | +18% |
| pipecat, c128 | 2,126 | 2,205 | +4% |
| pipecat, c256 (unranked) | 2,487-2,535 | 2,157-2,214 | about -13% |
| WER, mu-bench full | 48.67% | 48.44% | -0.23 pt |
| WER, pipecat | 1.90% | 1.85% | -0.05 pt |

At interval 1, one FP8 engine was about 13% slower than BF16 at pipecat c256. With interval 6 the
FP8 engine reaches 4,018 at c256 (exec 24), well above the BF16 interval-1 cells of exec 15; that
comparison crosses runs and is not a matched A/B.

**predict_concurrency 256 kept** (exec 22, interval 4:
[`batch-e22-high-concurrency/results.json`](../../../../model-scout/experiments/stt/cohere-transcribe-2.0/batch-e22-high-concurrency/results.json)). The
model card's 1,000 did not raise throughput: peak 3,749 vs 3,848 RTFx, both at 512 in flight
(-2.6%, inside the 5-7% run-to-run noise). The engine held about 150 sequences either way.

**API server count** (exec 25, interval 6:
[`batch-e25-frontend/results.json`](../../../../model-scout/experiments/stt/cohere-transcribe-2.0/batch-e25-frontend/results.json)). Two API servers gave
4,871 RTFx at 512 in flight against 3,851 for one server's best ranked cell (+26.5%), with
worst-client p90 1,327 ms vs 1,572 ms and WER flat. Exec 27
([`batch-e27-api-confirm`](../../../../model-scout/experiments/stt/cohere-transcribe-2.0/batch-e27-api-confirm/analysis.md))
did not reproduce it: peak combined RTFx 2,724 with 2 servers and 3,149 with 3 against 3,466 with
one, and both lost 4-5% on 5 min audio, so the default stays 1. Cells above 256 in flight in that
run look limited in front of the replica (engine running 35-62 in every arm).

Benchmark history for every Model Scout execution of this study is in
[`model-scout/experiments/stt/cohere-transcribe-2.0/`](../../../../model-scout/experiments/stt/cohere-transcribe-2.0/) (execs 12-24 on branch
`model-scout/cohere-transcribe-2.0-batch-e12`).