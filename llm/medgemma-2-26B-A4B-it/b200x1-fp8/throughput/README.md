# MedGemma 2 26B-A4B on one B200: image + text (BIS vLLM, online FP8, MTP 2)

The default B200 preset. Google's `google/medgemma-2-26B-A4B-it` (revision `7b3cfd24`), a medical fine-tune of
Gemma 4 26B-A4B with no architecture changes, served by the Baseten Inference Stack's vLLM engine with image input on.

## Licensing and weights

MedGemma is under Google's Health AI Developer Foundations (HAI-DEF) terms. The checkpoint is gated: the deploying
org's Hugging Face token (secret `hf_access_token`) must belong to an account that accepted the terms. Baseten does
not host or redistribute the weights: they are pulled at deploy time and quantized to FP8 in memory (vLLM
`--quantization fp8`), per compliance review on 2026-12-07.

## Engine settings and why

- **Online FP8 weights + FP8 KV cache.** Matched BF16 accuracy in every engine tested (full MMLU within noise).
- **MTP 2** with Google's `gemma-4-26B-A4B-it-assistant` drafter. On MedGemma it beat MTP 3, 4 and 6 and no
  speculation; the drafter is trained on base Gemma 4, so shorter speculation wastes less work.
- **512 sequences, 32K batched tokens, no `gpu_memory_utilization` cap.** +27% chat throughput at 128 users over
  MTP 4 / 256 sequences. A 32-sequence cap did not reliably lower time to first token, so the latency use case is
  this config with tighter autoscaling.
- **Vision on, BIS default 16-token KV block.** Image attention (mm_prefix) rules out FA4 on Gemma 4's 512-dim
  global layers, so vLLM uses FA2/Triton attention and image support costs about 20%. A 64-token KV block lets vLLM
  pick TRITON_FLASHINFER, which only supports piecewise CUDA graphs: decode then becomes CPU-bound and depends on
  the host (2.8 ms/token on one node, 5.1-5.85 ms on others, including this PR's CI run). The default block keeps
  full CUDA graphs and was consistent (2.7-3.0 ms/token) on every node pool tested.

## Measured (b10-bench, 2026-12-07, one replica, MedGemma 2 weights)

| | Per-user tok/s (1 user) | Throughput at 32 users | Peak throughput | Full MMLU |
|---|---|---|---|---|
| This preset (image + text) | 308 | 5.2K tok/s | 10.8K tok/s | 80.6%* |
| [`../text-only`](../text-only) | 397 | 6.7K tok/s | 13.3K tok/s | 81.0% |

\*Measured on the same full-CUDA-graph vision path with a 32-token block, which performs the same. MMMU-Pro 67.3%
(150 questions). Image checks pass. Compared with the model library's `gemma-4-26B-A4B-it` 2xH100 preset on the same
tests the same day: about 6x peak throughput on one GPU (text-only: about 7x).

## Image

`baseten/dynamo-cache-aware-routing:medgemma-vllm1207--vllm-nightly-89994346-15491a768-63204e55cf`: an SA build
of baseten master `63204e55cf` (Dynamo `15491a768`) on stock vLLM nightly `89994346` (v0.35.0rc1) with
`SKIP_BASETEN_PATCHES=1`. Master's vLLM parser is the first to accept `speculative_config` with a separate draft
volume. Replace it with the next official `bis-llm-vllm` release that has both.