#!/usr/bin/env bash
# Serve MOSS-Transcribe-Diarize with SGLang Omni, optionally behind the moss_longform proxy.
# Every knob is an environment variable so /batch-bench can sweep it with
# truss_overrides.environment_variables. config.yaml turns the proxy on (MOSS_PROXY=1 plus the
# long-audio defaults); with MOSS_PROXY=0 or unset this runs exactly the single-pass command main
# ran before this script existed:
#   sgl-omni serve --config /app/data/moss_pipeline.yaml --model-path /app/checkpoint/model
#     --port 8000 --max-running-requests 64 --cuda-graph-max-bs 64 --mem-fraction-static 0.80
#
# Engine knobs:
#   MOSS_MODEL_PATH            checkpoint dir (default /app/checkpoint/model, the weights mount;
#                              train-to-serve: swap weights.source or mount a checkpoint here)
#   MOSS_MAX_RUNNING_REQUESTS  --max-running-requests (64)
#   MOSS_CUDA_GRAPH_MAX_BS     --cuda-graph-max-bs (64)
#   MOSS_MEM_FRACTION_STATIC   --mem-fraction-static (0.80)
#   MOSS_EXTRA_SERVE_ARGS      extra sgl-omni serve flags, space separated
#   MOSS_FACTORY_ARGS_JSON     JSON object merged into the asr stage's factory_args of
#                              data/moss_pipeline.yaml (e.g. {"encoder_torch_compile": true})
#   MOSS_SERVER_ARGS_JSON      JSON object merged into factory_args.server_args_overrides
#                              (e.g. {"chunked_prefill_size": 16384, "kv_cache_dtype": "auto"})
# Proxy (packages/moss_longform, README "Long audio"):
#   MOSS_PROXY=1               SGLang Omni moves to 127.0.0.1:8001 and the proxy serves :8000;
#                              its own knobs (MOSS_CHUNK_S, MOSS_LINK, ...) are read by the proxy.
set -euo pipefail

OMNI="${MOSS_OMNI_BIN:-/opt/sglang-omni-v0.1.2/bin}"  # overridable for tests only
MODEL_PATH="${MOSS_MODEL_PATH:-/app/checkpoint/model}"
CONFIG=/app/data/moss_pipeline.yaml
PROXY="${MOSS_PROXY:-0}"

if [ -n "${MOSS_FACTORY_ARGS_JSON:-}" ] || [ -n "${MOSS_SERVER_ARGS_JSON:-}" ]; then
  RENDERED=/tmp/moss_pipeline.yaml
  "$OMNI/python" - "$CONFIG" "$RENDERED" <<'PY'
import json, os, sys
import yaml

src, dst = sys.argv[1], sys.argv[2]
cfg = yaml.safe_load(open(src))
stage = next(s for s in cfg["stages"] if s["name"] == "asr")
fa = stage.setdefault("factory_args", {})
fa.update(json.loads(os.environ.get("MOSS_FACTORY_ARGS_JSON") or "{}"))
fa.setdefault("server_args_overrides", {}).update(json.loads(os.environ.get("MOSS_SERVER_ARGS_JSON") or "{}"))
yaml.safe_dump(cfg, open(dst, "w"), sort_keys=False)
print(f"[entrypoint] rendered {dst}: factory_args={json.dumps(fa, sort_keys=True)}", flush=True)
PY
  CONFIG="$RENDERED"
fi

PORT=8000
HOST_ARGS=()
if [ "$PROXY" = "1" ]; then
  PORT=8001
  HOST_ARGS=(--host 127.0.0.1)
fi

args=(
  --config "$CONFIG"
  --model-path "$MODEL_PATH"
  --port "$PORT"
  --max-running-requests "${MOSS_MAX_RUNNING_REQUESTS:-64}"
  --cuda-graph-max-bs "${MOSS_CUDA_GRAPH_MAX_BS:-64}"
  --mem-fraction-static "${MOSS_MEM_FRACTION_STATIC:-0.80}"
)
# shellcheck disable=SC2206
extra=(${MOSS_EXTRA_SERVE_ARGS:-})

if [ "$PROXY" != "1" ]; then
  echo "[entrypoint] sgl-omni serve ${args[*]} ${extra[*]:-}"
  exec "$OMNI/sgl-omni" serve "${args[@]}" "${extra[@]}"
fi

echo "[entrypoint] sgl-omni serve ${args[*]} ${HOST_ARGS[*]} ${extra[*]:-} (behind moss_longform)"
"$OMNI/sgl-omni" serve "${args[@]}" "${HOST_ARGS[@]}" "${extra[@]}" &
OMNI_PID=$!

echo "[entrypoint] moss_longform proxy on :8000 -> 127.0.0.1:$PORT"
MOSS_UPSTREAM="http://127.0.0.1:$PORT" MOSS_MODEL_PATH="$MODEL_PATH" PYTHONPATH=/packages \
  "$OMNI/python" -m moss_longform &
PROXY_PID=$!

# If either process exits, stop the other and exit so the replica restarts.
trap 'kill $OMNI_PID $PROXY_PID 2>/dev/null' TERM INT
set +e
wait -n $OMNI_PID $PROXY_PID
code=$?
echo "[entrypoint] a child exited (code $code); stopping"
kill $OMNI_PID $PROXY_PID 2>/dev/null
wait
exit $code
