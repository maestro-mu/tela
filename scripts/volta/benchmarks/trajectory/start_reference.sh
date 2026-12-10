#!/usr/bin/env bash
set -euo pipefail
root="$PWD"
probe="${TELA_PHASE3A_REFERENCE:-$root/build-phase3a/reference}"
mkdir -p "$probe"/{custom_nodes,output,input,temp,user,tensors}
ln -sfn "$root/scripts/volta/benchmarks/trajectory" "$probe/custom_nodes/phase3a"
export TELA_TRAJECTORY_DIR="$probe/tensors"
cd /home/mune/ComfyUI
exec /home/mune/venvs/comfy-v100/bin/python main.py \
 --listen 127.0.0.1 --port 8290 --base-directory "$probe" \
 --models-directory /home/mune/ComfyUI/models --user-directory "$probe/user" \
 --temp-directory "$probe/temp" --cache-none --disable-all-custom-nodes \
 --whitelist-custom-nodes phase3a --disable-partner-nodes --disable-assets \
 --disable-auto-launch --preview-method none --use-pytorch-cross-attention --reserve-vram 1.5
