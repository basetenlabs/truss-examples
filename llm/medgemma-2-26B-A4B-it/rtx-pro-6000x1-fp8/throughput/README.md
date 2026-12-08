# MedGemma 2 26B-A4B on one RTX PRO 6000: image + text (BIS vLLM, online FP8, MTP 2)

On RTX (SM120) vLLM already uses Triton attention for Gemma 4 in text mode, since FA4 has no SM120 path for its
256/512-dim heads. Turning on image input therefore costs nothing measurable, and there is no separate RTX text-only
preset.

| | Per-user tok/s (1 user) | Throughput at 32 users | Peak throughput | Clinical note at 64 users | Full MMLU |
|---|---|---|---|---|---|
| This preset (image + text) | 220 | 2.8K tok/s | 5.1K tok/s | 1.57K tok/s | 80.92% |
| Same config, text only | 231 | 2.85K tok/s | 5.2K tok/s | 1.59K tok/s | 80.92% |

b10-bench, 2026-12-07, one replica, MedGemma 2 weights. MMMU-Pro 66.0% (150 questions; B200 image preset 69.3%, within the ±4-point margin). Image checks pass: lab values read from an image, two
images per request, a 1024x1024 image and 8 concurrent image requests. MTP 2, 256 sequences, 16K batched tokens; a
lower sequence cap did not improve time to first token on RTX. Licensing, weights and image: see
[`../../b200x1-fp8/throughput/README.md`](../../b200x1-fp8/throughput/README.md).