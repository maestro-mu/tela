#!/usr/bin/env bash
set -euo pipefail
root="${TELA_QUALITY_ROOT:?set a new isolated output root}"
mkdir -p "$root/comfy"/{custom_nodes,output,input,temp,user}
ln -sfn "$(cd "$(dirname "$0")" && pwd)" "$root/comfy/custom_nodes/phase3b1"
cd /home/mune/ComfyUI
exec flock /tmp/tela-volta-phase2a.lock /home/mune/venvs/comfy-v100/bin/python main.py \
 --listen 127.0.0.1 --port 8291 --base-directory "$root/comfy" \
 --models-directory /home/mune/ComfyUI/models --user-directory "$root/comfy/user" \
 --temp-directory "$root/comfy/temp" --cache-none --disable-all-custom-nodes \
 --whitelist-custom-nodes phase3b1 --disable-partner-nodes --disable-assets \
 --disable-auto-launch --disable-metadata --preview-method none --use-pytorch-cross-attention --reserve-vram 1.5
