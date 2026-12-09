#!/usr/bin/env bash
# Serve Cohere Transcribe 2 with vLLM's OpenAI-compatible /v1/audio/transcriptions.
set -euo pipefail
# Flags follow the CohereLabs/cohere-transcribe-2.0-vllm model card (pinned revision
# faabecdb2427a8a7d2ea1715927cb8cf8caf4f25), tuned there for many concurrent requests:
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
#   --prefill-schedule-interval 6 (CT2_PREFILL_INTERVAL, below): not in the card; adopted in
#     Model Scout exec 24.
#   Static-FP8 encoder linears (CT2_FP8_ENCODER, below): not in the card; adopted in exec 15.
# Opt-in (default off in config.yaml; off, the vLLM argv is unchanged):
#   CT2_NUM_ENGINES=N (N > 1): N vllm serve engines on the one GPU under CUDA MPS (ported from the
#     Nano batch preset, model-registry #1815 @ cea0184f, launcher from #1816). This script then
#     execs data/b10_mps.py (checks the GPU is in Default compute mode, starts the MPS control
#     daemon, fails the replica with "[mps] ... FAILED: <reason>" if either fails, if an engine
#     does not load or if no engine registers with MPS, logs "[mps] compute_mode=Default
#     engines=N started" on success, and stops the replica if the MPS server or control daemon
#     dies), which runs data/ct2_engines.py (starts the engines one after another, each with
#     --gpu-memory-utilization CT2_GPU_MEMORY_UTILIZATION / N and the same flags as below, all on
#     port 8000 with SO_REUSEPORT, listening only once every engine has loaded; any engine
#     exiting stops the replica). No one-engine fallback. Each engine has its own
#     VLLM_MAX_AUDIO_PREPROCESS_WORKERS pool. Default 1 runs the single vllm serve below.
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
  # As #1815/#1817 run their engines: PyTorch's growable segments, so variable-size encoder
  # allocations do not fragment each engine's caching allocator past its share. One engine keeps
  # the default.
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
  ENGINE_LAUNCH=(python3 /app/data/b10_mps.py python3 /app/data/ct2_engines.py --)
else
  ENGINE_LAUNCH=(vllm serve)
fi
# A ct2_fp8_encoder.pth left by an earlier run of this script in the same container does nothing in
# this and the other bootstrap calls: its hook runs only where CT2_FP8_SCALES_PATH is set, which
# this script exports just before the final exec.
SITE_PACKAGES="$(python3 -c 'import os, vllm; print(os.path.dirname(os.path.dirname(vllm.__file__)))')"
# Default on (config.yaml sets 1; an unset value also means 1):
#   CT2_FP8_ENCODER=1: static-FP8 encoder linears (data/ct2_fp8.py). config.yaml mounts Cohere's
#   fp8_scales.safetensors (CohereLabs/cohere-transcribe-2.0 @ 48365bd7, not gated) from BDN at
#   /app/ct2_fp8; --verify checks its sha256 (a CT2_FP8_SCALES_PATH override is checked for
#   format only). Then a .pth file loads the hook into every Python process that has
#   CT2_FP8_SCALES_PATH, which is exported only for the final exec (vLLM, its engine subprocesses
#   and each engine of CT2_NUM_ENGINES > 1). Fails the replica instead of serving BF16 if any step
#   fails. 0 deletes the .pth and serves the BF16 encoder. The resolved value is exported so
#   data/ct2_fp8.py (whose own unset default is off) sees the same setting.
export CT2_FP8_ENCODER="${CT2_FP8_ENCODER:-1}"
FP8_PTH="${SITE_PACKAGES}/ct2_fp8_encoder.pth"
FP8_SCALES=""
case "${CT2_FP8_ENCODER}" in
  1|true|on)
    if ! FP8_SCALES="$(python3 /app/data/ct2_fp8.py --verify "${CT2_FP8_SCALES_PATH:-/app/ct2_fp8/fp8_scales.safetensors}")"; then
      echo "ct2-fp8 FAILED: CT2_FP8_ENCODER=1 but the scales file is missing or invalid; exiting" >&2
      exit 1
    fi
    if ! echo "import os, sys, importlib.util as u; s = u.spec_from_file_location('ct2_fp8', '/app/data/ct2_fp8.py'); m = u.module_from_spec(s); sys.modules['ct2_fp8'] = m; s.loader.exec_module(m); m.install_from_pth()" > "${FP8_PTH}"; then
      echo "ct2-fp8 FAILED: CT2_FP8_ENCODER=1 but cannot write ${FP8_PTH}; exiting" >&2
      exit 1
    fi
    if ! CT2_FP8_SCALES_PATH="${FP8_SCALES}" python3 -c 'import sys; sys.exit(0 if getattr(sys.modules.get("ct2_fp8"), "INSTALLED", False) else 1)'; then
      echo "ct2-fp8 FAILED: CT2_FP8_ENCODER=1 but ${FP8_PTH} did not install the hook; exiting" >&2
      exit 1
    fi
    echo "[ct2] ct2-fp8 hook installed (${FP8_PTH}, scales ${FP8_SCALES})"
    ;;
  0|false|off) rm -f "${FP8_PTH}" ;;
  *)
    echo "CT2_FP8_ENCODER must be 0 or 1, got '${CT2_FP8_ENCODER}'" >&2
    exit 1
    ;;
esac
# Opt-in (default off in config.yaml):
#   CT2_NUMA_PIN=1: when vLLM would start the EngineCore NUMA-unbound ("Automatic NUMA binding
#   unavailable on this host; starting unbound"), run it on the GPU's NUMA node instead:
#   data/ct2_numa.py prints "--cpunodebind=N --preferred=N" (the policy vLLM's own auto-bind
#   uses; never --membind) and logs "[ct2] numa_pin node=N applied" or
#   "[ct2] numa_pin skipped reason=<reason>". It pins only on one unambiguous GPU node that shares
#   a CPU with this process's affinity, after "numactl <args> true" succeeds; it skips when vLLM
#   binds by itself. Applied, one engine runs as "numactl <args> vllm serve", and with
#   CT2_NUM_ENGINES > 1 data/ct2_engines.py wraps each engine (CT2_NUMA_PIN_ARGS); either way
#   vLLM gets --no-numa-bind so it never wraps the EngineCore a second time. A skip or an error
#   never stops startup. Default 0 changes nothing (the vLLM argv is unchanged).
unset CT2_NUMA_PIN_ARGS
LAUNCH_PREFIX=()
VLLM_NUMA_ARGS=()
case "${CT2_NUMA_PIN:-0}" in
  1|true|on)
    NUMA_PIN_ARGS="$(python3 /app/data/ct2_numa.py)" || { echo "[ct2] numa_pin skipped reason=error" >&2; NUMA_PIN_ARGS=""; }
    if [[ -n "${NUMA_PIN_ARGS}" ]]; then
      VLLM_NUMA_ARGS=(--no-numa-bind)
      if (( NUM_ENGINES > 1 )); then
        export CT2_NUMA_PIN_ARGS="${NUMA_PIN_ARGS}"
      else
        read -ra NUMA_PIN_ARGV <<< "${NUMA_PIN_ARGS}"
        LAUNCH_PREFIX=(numactl "${NUMA_PIN_ARGV[@]}")
      fi
    fi
    ;;
  0|false|off) ;;
  *)
    echo "CT2_NUMA_PIN must be 0 or 1, got '${CT2_NUMA_PIN}'" >&2
    exit 1
    ;;
esac
# Engine scheduling:
#   CT2_PREFILL_INTERVAL=N (default 6 in config.yaml; an unset value also means 6): adds
#     --prefill-schedule-interval N, so new requests (which carry encoder input) are admitted at
#     most once every N engine steps and the steps in between replay decode CUDA graphs. Adopted
#     in Model Scout exec 24 (batch-e24-pi6-confirm: pipecat c256 +90%, c128 +21%, c128 p90 -40%,
#     5 min and 1 h audio flat). With CT2_NUM_ENGINES > 1 every engine gets it. 1 adds no flag.
#   CT2_API_SERVER_COUNT=N (default 1, no flag; kept at 1 in Model Scout exec 27): N > 1 adds
#     --api-server-count N, so N API server processes each run their own asyncio loop,
#     VLLM_MAX_AUDIO_PREPROCESS_WORKERS decode pool (entrypoints/speech_to_text/base/serving.py:166)
#     and renderer (renderers/base.py:149), all feeding the one EngineCore. One engine only:
#     refused with CT2_NUM_ENGINES > 1.
SCHED_ARGS=()
PREFILL_INTERVAL="${CT2_PREFILL_INTERVAL:-6}"
if ! [[ "${PREFILL_INTERVAL}" =~ ^[1-9][0-9]?$ ]]; then
  echo "CT2_PREFILL_INTERVAL must be an integer from 1 to 99, got '${PREFILL_INTERVAL}'" >&2
  exit 1
fi
if (( PREFILL_INTERVAL > 1 )); then
  SCHED_ARGS+=(--prefill-schedule-interval "${PREFILL_INTERVAL}")
fi
API_SERVER_COUNT="${CT2_API_SERVER_COUNT:-1}"
if ! [[ "${API_SERVER_COUNT}" =~ ^[1-8]$ ]]; then
  echo "CT2_API_SERVER_COUNT must be an integer from 1 to 8, got '${API_SERVER_COUNT}'" >&2
  exit 1
fi
if (( API_SERVER_COUNT > 1 )); then
  if (( NUM_ENGINES > 1 )); then
    echo "CT2_API_SERVER_COUNT=${API_SERVER_COUNT} is wired for one engine only; CT2_NUM_ENGINES is ${NUM_ENGINES}" >&2
    exit 1
  fi
  SCHED_ARGS+=(--api-server-count "${API_SERVER_COUNT}")
fi
# Only now, so the FP8 hook runs in vLLM and its engine processes and nowhere else.
if [[ -n "${FP8_SCALES}" ]]; then
  export CT2_FP8_SCALES_PATH="${FP8_SCALES}"
fi
exec "${LAUNCH_PREFIX[@]}" "${ENGINE_LAUNCH[@]}" "$BASETEN_MODEL_PATH" \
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
  "${VLLM_NUMA_ARGS[@]}" \
  "${SCHED_ARGS[@]}"
