# Gemma 4 31B Instruct (FP8), 2x H100, latency

vLLM 0.31.0 serving `RedHatAI/gemma-4-31B-it-FP8-block` with tensor parallelism 2.

## Speculative decoding

The preset uses Gemma 4 multi-token prediction (MTP) with Google's assistant drafter
`google/gemma-4-31B-it-assistant@627c5ec` (Apache-2.0, ungated) and 3 speculative
tokens (`--speculative-config.method mtp`). It replaced the RedHatAI EAGLE-3 speculator
after a Model Scout study on this preset (December 2026).

Medians of two runs per config (b10-bench llm smoke, client-side aiperf, 300 s per cell,
fresh deployment per run). Lower TPOT is better.

| ISL/OSL, concurrency | TPOT p50, EAGLE-3 (ms) | TPOT p50, MTP-3 (ms) | Change | Output tok/s, EAGLE-3 | Output tok/s, MTP-3 |
| --- | --- | --- | --- | --- | --- |
| 1024/1024, c1 | 11.62 | 9.71 | -16% | 80 | 99 |
| 1024/1024, c16 | 13.25 | 10.04 | -24% | 1126 | 1501 |
| 8192/1024, c1 | 13.19 | 10.19 | -23% | 72 | 94 |
| 8192/1024, c16 | 19.34 (C1 unranked) | 14.85 | -23% | 772 | 1018 |

Mean acceptance length was 2.72 to 2.85 tokens for MTP-3 and 1.98 to 2.25 for EAGLE-3.
MTP with 2 speculative tokens was slower than 3 in every cell; 4 tokens was slower in
three cells and level in one.

## Output quality

MTP-3 gives the same answers as EAGLE-3. On lm-eval (concurrency 1, temperature 0,
seed 1234, thinking off, 0-shot chat), MTP-3 changed 0 of 1,319 GSM8K answers and 1 of
1,008 MMLU-Pro answers (72 per subject). A second EAGLE-3 run changed the same number
against the first: 0 and 1.

| Suite | EAGLE-3 | MTP-3 | MTP-3 minus EAGLE-3 (95% CI) | Answers changed: MTP-3 / EAGLE-3 repeat |
| --- | --- | --- | --- | --- |
| GSM8K, flexible-extract | 87.79% | 87.79% | 0.00 pts (0.00 to 0.00) | 0 / 0 of 1,319 |
| MMLU-Pro, 1,008 items | 85.12% | 85.22% | +0.10 pts (-0.10 to +0.30) | 1 / 1 of 1,008 |

GSM8K reads 94.01% for both arms when answers such as `$26.00` are normalized to `26`.
Rescoring MMLU-Pro to also accept `\boxed{X}` changed no item. This passes the study's
rule: answer changes at most 1.5x the EAGLE-3 repeat's, and the lower CI bound above
-1.5 points.

Study records, plot and gaps: [Model Scout archive](../../../../model-scout/experiments/llm/gemma-4-31B-it/README.md).