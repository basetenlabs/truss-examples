# Gemma 4 26B-A4B on one B200: image + text (BIS vLLM, online FP8, MTP 3)

Context window: 262,144 tokens (Gemma 4's full window, matching the library `h100x2-fp8/latency` preset).

Google's public `google/gemma-4-26B-A4B-it` (revision `4d7ae498`, Apache-2.0, no Hugging Face secret) served by the
Baseten Inference Stack's vLLM engine with image input on. FP8 is applied at load (vLLM `--quantization fp8`) with an
FP8 KV cache.

| | Per-user tok/s (1 user) | Throughput at 32 users | Peak throughput | Full MMLU |
|---|---|---|---|---|
| This preset (image + text) | 337 | 4.9K tok/s | 8.5K tok/s | 82.30% |
| [`../text-only`](../text-only) | 424 | 7.3K tok/s | 14.3K tok/s | 82.0-82.3% |

b10-bench, 2026-12-07, one replica. MMMU-Pro 68.0% (150 questions, same vision build at KV block 64). Image checks pass.

## Why image input costs 20-40% on B200

Image (mm_prefix) attention rules out FA4 on Gemma 4's 512-dim global layers, so vLLM falls back to FA2/Triton. A
64-token KV block lets it use TRITON_FLASHINFER instead, but that backend only supports piecewise CUDA graphs, which
made decode CPU-bound and host-dependent (5.1-5.2 ms/token on the nodes tested, vs 2.7 ms here). This preset keeps
BIS's default 16-token block. For text-only workloads use [`../text-only`](../text-only).

## Engine settings

MTP 3 with Google's matched `gemma-4-26B-A4B-it-assistant` drafter (beat MTP 2 and 4 by 3-5% at load), 512 sequences,
32K batched tokens, no `gpu_memory_utilization` cap. Image: see [`../text-only/config.yaml`](../text-only/config.yaml).