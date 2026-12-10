#!/usr/bin/env bash
set -euo pipefail
cd "${TELA_PROBE_ROOT:-$HOME/tela}"
task_root="$PWD/build-volta-scaling"
test ! -e "$task_root/trajectory/statistics.jsonl"
mkdir -p "$task_root"/comfy/{custom_nodes,output,input,temp,user} "$task_root/results"
ln -sfn "$PWD/scripts/volta/benchmarks/comfy_metrics" "$task_root/comfy/custom_nodes/volta_metrics"
export VOLTA_SCALING_DIR="$task_root/trajectory"
export VOLTA_METRICS_LOG="$task_root/results/trajectory-metrics.jsonl"
unset VOLTA_ACTIVATION_DIR VOLTA_NUMERIC_DIR LD_PRELOAD
python="$HOME/venvs/comfy-v100/bin/python"
(
  cd "$HOME/ComfyUI"
  exec "$python" main.py --listen 127.0.0.1 --port 8293 --base-directory "$task_root/comfy" \
    --models-directory "$HOME/ComfyUI/models" --user-directory "$task_root/comfy/user" \
    --temp-directory "$task_root/comfy/temp" --cache-none --disable-all-custom-nodes \
    --whitelist-custom-nodes volta_metrics --disable-partner-nodes --disable-assets \
    --disable-auto-launch --preview-method none --use-pytorch-cross-attention --reserve-vram 1.5
) >"$task_root/results/trajectory-server.log" 2>&1 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true' EXIT
"$python" - <<'PY'
import time
import urllib.request
for attempt in range(60):
    try:
        with urllib.request.urlopen("http://127.0.0.1:8293/system_stats", timeout=1) as response:
            response.read()
        break
    except OSError:
        time.sleep(1)
else:
    raise RuntimeError("dedicated scaling server did not become ready")
PY
"$python" scripts/volta/benchmarks/comfy_baseline.py --url http://127.0.0.1:8293 \
  --output "$task_root/results/trajectory-fixture.json"
"$python" - <<'PY'
import json
from pathlib import Path
root = Path("build-volta-scaling")
fixture = json.loads((root / "results/trajectory-fixture.json").read_text())
if fixture["history"]["status"]["status_str"] != "success":
    raise RuntimeError("public scaling fixture failed; inspect its dedicated log")
records = [json.loads(line) for line in (root / "trajectory/statistics.jsonl").read_text().splitlines()]
if len(records) != 400 or {(r["step"], r["block"]) for r in records} != {(s, b) for s in range(8) for b in range(50)}:
    raise RuntimeError("requires complete unique 8x50 trajectory statistics")
if not all(t["finite"] for r in records for t in r["tensors"].values()):
    raise RuntimeError("trajectory contains nonfinite QKV")
print("trajectory: 400/400 unique, full-row finite statistics")
PY
