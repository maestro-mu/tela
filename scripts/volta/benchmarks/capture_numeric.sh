#!/usr/bin/env bash
set -euo pipefail
cd "${TELA_PROBE_ROOT:-$HOME/tela}"
task_root="$PWD/build-volta-numeric"
test ! -e "$task_root/activation/statistics.jsonl"
mkdir -p "$task_root"/comfy/{custom_nodes,output,input,temp,user} "$task_root/results"
ln -sfn "$PWD/scripts/volta/benchmarks/comfy_metrics" "$task_root/comfy/custom_nodes/volta_metrics"
export VOLTA_NUMERIC_DIR="$task_root/activation" VOLTA_NUMERIC_FULL_GEMM=1
export VOLTA_METRICS_LOG="$task_root/results/comfy-metrics.jsonl"
unset VOLTA_ACTIVATION_DIR LD_PRELOAD
python="$HOME/venvs/comfy-v100/bin/python"
(
  cd "$HOME/ComfyUI"
  exec "$python" main.py --listen 127.0.0.1 --port 8292 --base-directory "$task_root/comfy" \
    --models-directory "$HOME/ComfyUI/models" --user-directory "$task_root/comfy/user" \
    --temp-directory "$task_root/comfy/temp" --cache-none --disable-all-custom-nodes \
    --whitelist-custom-nodes volta_metrics --disable-partner-nodes --disable-assets \
    --disable-auto-launch --preview-method none --use-pytorch-cross-attention --reserve-vram 1.5
) >"$task_root/results/comfy-server.log" 2>&1 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true' EXIT
"$python" - <<'PY'
import time
import urllib.request
for attempt in range(60):
    try:
        with urllib.request.urlopen("http://127.0.0.1:8292/system_stats", timeout=1) as response:
            response.read()
        break
    except OSError:
        time.sleep(1)
else:
    raise RuntimeError("dedicated numeric capture server did not become ready")
PY
"$python" scripts/volta/benchmarks/comfy_baseline.py --url http://127.0.0.1:8292 \
  --output "$task_root/results/comfy-capture.json"
