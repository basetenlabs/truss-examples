# Gemma 4 26B-A4B on one RTX PRO 6000: image + text (BIS vLLM, online FP8, MTP 3)

Context window: 262,144 tokens (Gemma 4's full window, matching the library `h100x2-fp8/latency` preset).

On RTX (SM120) vLLM uses Triton attention for Gemma 4 even in text mode, since FA4 has no SM120 path for its
256/512-dim heads, so turning on image input costs nothing measurable. There is no separate RTX text-only preset.

| | Per-user tok/s (1 user) | Throughput at 32 users | Peak throughput | Clinical note at 64 users | Full MMLU |
|---|---|---|---|---|---|
| This preset (image + text) | 234 | 3.1K tok/s | 5.5K tok/s | 1.64K tok/s | 82.34% |
| Same config, text only | 240 | 3.1K tok/s | 5.4K tok/s | 1.63K tok/s | 82.29% |

b10-bench, 2026-12-07, one replica. MMMU-Pro 66.7% (150 questions). Image checks pass. MTP 3 with Google's matched `gemma-4-26B-A4B-it-assistant`
drafter, 256 sequences, 16K batched tokens. Image: see [`../../b200x1-fp8/text-only/README.md`](../../b200x1-fp8/text-only/README.md).