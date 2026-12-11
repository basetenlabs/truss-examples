# LingSante 3.1 Air VL — BIS-LLM latency preset

Serves [inclusionAI/LingSante-3.1-air-VL](https://huggingface.co/inclusionAI/LingSante-3.1-air-VL)
(124.8B parameters, BF16, MIT, ungated) on BIS-LLM with an SGLang worker:
262,144-token context, text and image input, B200:4 at TP4. The model card
describes a research model that is not a medical device.

## Image

`gpuTRTImage` is a branch build of basetenlabs/baseten#47601 (stacked on
#47600), built for Ling-3.2. Neither PR is merged. It adds a frontend media
processor for `BailingMoeV3VLForConditionalGeneration`, the class this
checkpoint uses, and a Ling chat template that accepts OpenAI `image_url`
parts. Move the image to a master build once both merge.

## Differences from the model card recipe

- The chat template is the image's Ling-3.2-flash template, not the
  checkpoint's. The two differ only in the audio branch (dropped) and a
  trailing-newline strip before tool calls.
- The 256K YaRN override is written as `text_config.rope_parameters` with
  `mrope_section` and `video_rope`, the form this SGLang build implements for
  Ling VL. The card passes a top-level `rope_scaling` to its own SGLang image.
  The two have not been compared for equivalence.
- Frontend parsers are `glm47`; the worker keeps `ling3`.
- Video input is off (`max_videos: 0`): the model card lists text and image
  input only. MTP speculative decoding is off: the SGLang backport in this
  image does not carry Ling's NEXTN path.
- Latency settings come from the `docker_server` preset in PR #1810, not the
  card: decode CUDA graphs to batch 8, at most 8 running requests, the
  `extra_buffer` Mamba radix cache, chunked prefill 8192, memory fraction 0.85.

## Listing

Published as `lingsante-3.1-air-vl` (listed, model family inclusionAI). The
listing description carries the card's warning that this is a research model,
not a medical device.

## Checks

All on 2026-12-11, against this config at commit `b70c46cd5`.

**CI smoke benchmarks** (B200:4), D(1024,1024) at c1:

| Run | Config | P50 TPOT | P50 TTFT | Output tok/s c1 | Output tok/s c4 |
|---|---|---|---|---|---|
| `run-2488cce8ef76` | Before the latency settings | 3.83 ms | 854 ms | 224 | 810 |
| `run-f289568e03ec` | This config | 3.24 ms | 114 ms | 295 | 957 |

For comparison, the closed `docker_server` preset in PR #1810 (the card's own SGLang image on H100:8)
measured 1.65 ms P50 TPOT in `run-e779a9224860`. The remaining gap looks like the engine build, not
the config.

**MP conformance** (`run-bf92ab476c3a`): 84 of 96 cells pass, including every image cell, tool calls,
streaming tool calls, reasoning and an 85K-token prompt. Failures:
- video cells: video is off by design;
- `tool-call-named-choice` and `tool-call-required-unrelated-prompt`;
- `dynamic-temperature` and `client-cancellation`: thinking used the whole small `max_tokens`;
- one temperature-variability cell and `cached-tokens`.

**Long context, by hand:** a 256,259-token prompt (limit 262,144) with two codes planted at 1/3 and
2/3. With thinking off, the model returned both codes in 17.3 s. This confirms the 256K YaRN override
at the full window.

**Not checked:** streaming image requests and load above c4.