#!/usr/bin/env bash
set -euo pipefail
cd "${TELA_PROBE_ROOT:-$HOME/tela}"
probe_root="$PWD/build-volta-probe"
mkdir -p "$probe_root"/comfy/{custom_nodes,output,input,temp,user} "$probe_root/results"
ln -sfn "$PWD/scripts/volta/benchmarks/comfy_metrics" "$probe_root/comfy/custom_nodes/volta_metrics"
export VOLTA_METRICS_LOG="${VOLTA_METRICS_LOG:-$probe_root/results/comfy-metrics.jsonl}"
cd "$HOME/ComfyUI"
exec "$HOME/venvs/comfy-v100/bin/python" main.py \
  --listen 127.0.0.1 --port 8289 --base-directory "$probe_root/comfy" \
  --models-directory "$HOME/ComfyUI/models" --user-directory "$probe_root/comfy/user" \
  --temp-directory "$probe_root/comfy/temp" --cache-none --disable-all-custom-nodes \
  --whitelist-custom-nodes volta_metrics --disable-partner-nodes --disable-assets \
  --disable-auto-launch --preview-method none --use-pytorch-cross-attention --reserve-vram 1.5
