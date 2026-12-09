# Cohere Transcribe 2 Nano (batch, BF16, RTX PRO 6000)

[CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
is a 456M-parameter speech recognition model for 14 languages (ar, de, el, en, es, fr, it, ja,
ko, nl, pl, pt, vi, zh), the smaller sibling of
[Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0): a Conformer
encoder (24 layers, width 768) and a 4-layer Transformer decoder. It detects the spoken
language when none is given and can return word timestamps.

This preset serves it with vLLM's OpenAI-compatible `/v1/audio/transcriptions` route on one
RTX PRO 6000 in BF16. It loads
[CohereLabs/cohere-transcribe-2.0-nano-vllm](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano-vllm)
(the same weights in vLLM's layout) on the `vllm/vllm-openai:cohere-asr-v2` image, pinned by
digest, with the server flags from that model card (the same flags as the 2B model's card).
`data/start.sh` lists the flags and the few deviations.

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
  `cohere-transcribe-2.0-nano-vllm` layout. A private or gated repo also needs
  `auth_secret_name: hf_access_token` on that weights entry.
- **Baseten training checkpoint:** add a top-level `training_checkpoints` block with its
  `artifact_references` and point `BASETEN_MODEL_PATH` at the directory it downloads.

Neither path has been deployed with a real fine-tune yet.

## Prefill cadence

`CT2_PREFILL_INTERVAL` (default `"4"`) runs `vllm serve --prefill-schedule-interval 4`: new
requests are admitted at most once every 4 engine steps. vLLM runs any step that carries
encoder input without CUDA graphs for this encoder-decoder model, so the steps in between are
pure decode steps that replay CUDA graphs. In one matched Model Scout run on this preset, 4 raised
short-clip (pipecat, ~10 s) throughput by 28% at 256 concurrent requests and 25% at 128, with
lower p90 request latency, while 5-minute and 1-hour podcasts at 16 concurrent requests held
within 2% and WER was unchanged
([study archive](../../../../model-scout/experiments/stt/cohere-transcribe-2.0-nano/)).
A newly arriving request can wait up to 3 extra engine steps before it starts. Set `"1"` to
admit requests every step (no flag).

## Two engines under CUDA MPS

`CT2_NUM_ENGINES` (default `"2"`) runs two `vllm serve` engines on the one GPU under CUDA MPS,
so their kernels run side by side instead of taking turns. `data/b10_mps.py` starts the MPS
control daemon, then `data/ct2_engines.py` starts the engines one after the other, each with
half of `CT2_GPU_MEMORY_UTILIZATION` (0.4 each, 0.8 for the replica) and the flags in
`data/start.sh`. Both listen on port 8000, and the replica reports ready only once both have
loaded. Each engine has its own engine-core thread and its own pool of 3 audio decode workers.

In the study's final confirmation (Model Scout execution 11), this preset's defaults ran
against the first configuration (one engine, no prefill interval) in the same request, on
fresh 14-CPU, NUMA-bound replicas. WER was unchanged
([study archive](../../../../model-scout/experiments/stt/cohere-transcribe-2.0-nano/)):

| Workload (concurrent requests) | 1 engine RTFx / client p90 | defaults RTFx / client p90 | RTFx change |
| --- | ---: | ---: | ---: |
| pipecat, ~10 s clips (256) | 3,514 / 1,073 ms | 6,865 / 489 ms | +95% |
| 5-minute podcasts (16) | 4,962 / 1,078 ms | 5,526 / 979 ms | +11% |
| 30-minute podcasts (16) | 5,080 / 6,250 ms | 9,590 / 3,693 ms | +89% |
| 1-hour podcasts (16) | 4,941 / 13,120 ms | 9,418 / 7,599 ms | +91% |

RTFx is audio seconds transcribed per wall-clock second. The 1-hour defaults cell had 2 platform
502s out of 1,258 requests, so it is not ranked. Below 16 concurrent requests the two configs
match within 5%.
A diagnostic run (execution 2) found short clips limited by the single engine-core thread, at 98%
of a core, while the GPU was about 30% busy; a second engine adds a second engine-core thread.
Set `"1"` to run a single engine without MPS. `tests/` covers the launcher.

**Requirements.** MPS needs the GPU in the Default compute mode. `data/b10_mps.py` logs the
compute mode at startup (`[b10_mps] GPU compute mode: Default`); on a node where MPS cannot start,
or where no engine registers with it, the replica fails at startup rather than serving without
MPS. MPS has been confirmed to start on RTX PRO 6000 nodes only on the ali, aws-uw2-prod-2 and
cor-ue13a-prod-1 clusters (recorded by the Cohere Transcribe 2 realtime preset,
[#1816](https://github.com/basetenlabs/model-registry/pull/1816)). This preset's own runs started
MPS cleanly on all 8 replicas, but their logs do not name the cluster.

**Before merge: MPS on RTX PRO 6000 needs infra sign-off.** Infra has not yet signed off on MPS
for RTX PRO 6000 nodes, and every node this preset can land on must be in Default compute mode.

**Risks.** Both engines share one MPS server, so they share one fault domain: a fatal GPU fault
in either engine, the MPS server or the MPS control daemon dying, or either engine exiting stops
the replica, and the platform restarts it.

**Known startup warning.** On every replica measured, the second engine logs one PyTorch
allocator warning while it profiles memory, 1-2 s after loading its weights:
`expandable_segments: memory mapping failed with OOM on device 0 while trying to map 20971520
bytes`. The engine recovers, sizes its KV cache (32.4 GiB) and serves normally; no replica
crashed or restarted. It comes from `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, which
`data/start.sh` sets for multi-engine runs. The cause is not measured.

## Hardware

- **GPU:** RTX PRO 6000 (single)