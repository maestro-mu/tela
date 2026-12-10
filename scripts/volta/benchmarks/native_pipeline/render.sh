#!/usr/bin/env bash
# Approved CC0 toy boat only. No new prompts, fixtures, assets or runtime Python.
set -euo pipefail
if [[ $# != 5 ]]; then
  echo 'usage: render.sh tela checkpoint models prompt-file output.mp4' >&2
  exit 2
fi
knots=1,0.9882352948188782,0.9729729890823364,0.9523809552192688,0.9230769276618958,0.8780487775802612,0.800000011920929,0.6315789222717285,0
exec "$1" render --checkpoint "$2" --models "$3" --prompt "@$4" \
  --width 640 --height 1152 --frames 141 --seed 702026 --sampler lcm --knots "$knots" \
  --cfg 1 --shift 12/3 --spark off --reuse off --audio generate \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=fp16 --cuda-graph off -o "$5"
