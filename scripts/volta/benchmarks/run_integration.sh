#!/usr/bin/env bash
set -euo pipefail
source "$HOME/.config/tela/env.sh"
export LD_PRELOAD="$CUDA_HOME/lib64/libcudart.so.12:$CUDA_HOME/lib64/libcublasLt.so.12:$CUDA_HOME/lib64/libcublas.so.12"
model=/home/mune/ComfyUI/models/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors
python=/home/mune/venvs/comfy-v100/bin/python
results=build-volta-integration/results
mkdir -p "$results"
bash scripts/volta/benchmarks/build_integration.sh
flock /tmp/tela-volta-phase2a.lock "$python" scripts/volta/benchmarks/integration.py \
  --model "$model" --output "$results/blocks-final.json" > "$results/blocks-final.log" 2>&1
flock /tmp/tela-volta-phase2a.lock "$python" scripts/volta/benchmarks/short_sequence.py \
  --model "$model" --output "$results/sequence.json" > "$results/sequence.log" 2>&1
flock /tmp/tela-volta-phase2a.lock "$python" scripts/volta/benchmarks/integration.py \
  --model "$model" --rows 34457 31222 34878 75626 --blocks 0 --timing-only --synthetic-repeat \
  --output "$results/shapes.json" > "$results/shapes.log" 2>&1
flock /tmp/tela-volta-phase2a.lock "$python" scripts/volta/benchmarks/streaming.py \
  --model "$model" --output "$results/streaming-final.json" > "$results/streaming-final.log" 2>&1
flock /tmp/tela-volta-phase2a.lock "$python" scripts/volta/benchmarks/streaming.py --representative \
  --model "$model" --plans 0 1 3 13 14 --output "$results/representative.json" > "$results/representative.log" 2>&1
flock /tmp/tela-volta-phase2a.lock "$python" scripts/volta/benchmarks/streaming.py --representative \
  --model "$model" --plans 0 15 --output "$results/representative-pinned1.json" > "$results/representative-pinned1.log" 2>&1
for item in pinned1:1:1 pinned2:1:2 staged2:2:2; do
  IFS=: read -r label mode slots <<< "$item"
  flock /tmp/tela-volta-phase2a.lock "$python" scripts/volta/benchmarks/profile_stream.py --representative \
    --model "$model" --pinned "$mode" --slots "$slots" --output "$results/cupti-$label.json" > "$results/cupti-$label.log" 2>&1
done
