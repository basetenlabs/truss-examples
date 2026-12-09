#!/usr/bin/env bash
# Serve Cohere Transcribe 2 Nano with vLLM's OpenAI-compatible /v1/audio/transcriptions.
set -euo pipefail
# Flags follow the CohereLabs/cohere-transcribe-2.0-nano-vllm model card (pinned revision
# afd6933fb4202af436a027b70aa3f8cab490769c), tuned there for many concurrent requests:
#   --max-num-seqs 1024 --max-num-batched-tokens 16384 --gpu-memory-utilization 0.9,
#   vLLM C kernels for RMSNorm / RoPE / SiLU-and-mul, CUDA graphs up to batch 1024.
# --trust-remote-code: as the card serves it. The pinned weights repo ships no Python
#   files, so no repository code runs; the model class is vLLM's own (in the image).
# Deviations from the card's docker run:
#   --served-model-name cohere-transcribe: a checkpoint-neutral alias (the card uses
#     "cohere"), so a fine-tune is not labelled as the base model.
#   --load-format runai_streamer: streams safetensors from the BDN mount, as the other
#     RTX PRO 6000 vLLM STT presets do.
#   --allowed-media-domains: vLLM fetches http(s) audio_url parts of chat requests
#     itself; no host is allowed (.invalid never resolves), so only uploads are served.
# Engines (production setting; config.yaml sets 2, adopted after Model Scout executions 7 and 9;
# mechanism ported from the Nano realtime preset, model-registry #1817, launcher from #1816):
#   CT2_NUM_ENGINES=N (N > 1): N vllm serve engines on the one GPU under CUDA MPS. This script then
#     execs data/b10_mps.py (starts the MPS control daemon, fails the replica if MPS cannot start
#     or no engine registers with it, and stops it if the MPS server or control daemon dies),
#     which runs data/ct2_engines.py (starts the engines one after another, each with
#     --gpu-memory-utilization CT2_GPU_MEMORY_UTILIZATION / N and the same flags as below, all on
#     port 8000 with SO_REUSEPORT, listening only once every engine has loaded; any engine
#     exiting stops the replica). Each engine has its own VLLM_MAX_AUDIO_PREPROCESS_WORKERS pool
#     and its own --prefill-schedule-interval. 1 (the fallback when unset) runs the single
#     vllm serve below, argv unchanged.
# Prefill cadence (production setting; config.yaml sets 4):
#   CT2_PREFILL_INTERVAL=N (N > 1): adds --prefill-schedule-interval N, so new requests (which
#     carry encoder input) are admitted at most once every N engine steps. vLLM runs every step
#     with scheduled encoder input eagerly for encoder-decoder models (v1/worker/gpu/
#     model_runner.py, skip_compiled), so the steps in between become pure decode steps that
#     replay CUDA graphs. 1 (the fallback when unset) adds no flag.
EXTRA_ARGS=()
NUM_ENGINES="${CT2_NUM_ENGINES:-1}"
if ! [[ "${NUM_ENGINES}" =~ ^[1-8]$ ]]; then
  echo "CT2_NUM_ENGINES must be an integer from 1 to 8, got '${NUM_ENGINES}'" >&2
  exit 1
fi
if (( NUM_ENGINES > 1 )); then
  if [[ "${B10_CUDA_MPS:-1}" != "1" ]]; then
    echo "CT2_NUM_ENGINES=${NUM_ENGINES} runs the engines under CUDA MPS; B10_CUDA_MPS must be 1, got '${B10_CUDA_MPS}'" >&2
    exit 1
  fi
  export B10_CUDA_MPS=1
  # As #1817 runs its engines: PyTorch's growable segments, so variable-size encoder allocations
  # do not fragment each engine's caching allocator past its share. One engine keeps the default.
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
  ENGINE_LAUNCH=(python3 /app/data/b10_mps.py python3 /app/data/ct2_engines.py --)
else
  ENGINE_LAUNCH=(vllm serve)
fi
PREFILL_INTERVAL="${CT2_PREFILL_INTERVAL:-1}"
if ! [[ "${PREFILL_INTERVAL}" =~ ^[1-9][0-9]?$ ]]; then
  echo "CT2_PREFILL_INTERVAL must be an integer from 1 to 99, got '${PREFILL_INTERVAL}'" >&2
  exit 1
fi
if (( PREFILL_INTERVAL > 1 )); then
  EXTRA_ARGS+=(--prefill-schedule-interval "${PREFILL_INTERVAL}")
fi
exec "${ENGINE_LAUNCH[@]}" "$BASETEN_MODEL_PATH" \
  --served-model-name cohere-transcribe \
  --trust-remote-code \
  --host 0.0.0.0 \
  --port 8000 \
  --load-format runai_streamer \
  --allowed-media-domains audio-urls-disabled.invalid \
  --max-num-seqs 1024 \
  --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.9 \
  --kernel-config '{"ir_op_priority":{"rms_norm":["vllm_c","native"],"fused_add_rms_norm":["vllm_c","native"]}}' \
  --compilation-config '{"custom_ops":["none","+rotary_embedding","+silu_and_mul"],"max_cudagraph_capture_size":1024,"decode_cudagraph_capture_request_sizes":[1,2,4,8,16,24,32,48,64,96,128,192,256,384,512,768,1024]}' \
  "${EXTRA_ARGS[@]}"
