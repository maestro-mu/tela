#!/usr/bin/env bash
set -euo pipefail
source "$HOME/.config/tela/env.sh"
model=/home/mune/ComfyUI/models/diffusion_models/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors
fixture=build-phase3a/reference/tensors
python=/home/mune/venvs/comfy-v100/bin/python
for source in 1 2; do
 LD_PRELOAD="$CUDA_HOME/lib64/libcudart.so.12:$CUDA_HOME/lib64/libcublasLt.so.12:$CUDA_HOME/lib64/libcublas.so.12" \
  "$python" scripts/volta/benchmarks/trajectory/profile.py --model "$model" --fixture "$fixture" \
  --output "build-phase3a/cupti-source-$source" --source "$source" > "build-phase3a/cupti-source-$source.log" 2>&1
done
for margin in 0.5 2; do
 "$python" scripts/volta/benchmarks/trajectory/run.py --model "$model" --fixture "$fixture" --steps 1 \
  --margin "$margin" --output "build-phase3a/margin-$margin" > "build-phase3a/margin-$margin-wrapper.log" 2>&1
done
"$python" scripts/volta/benchmarks/trajectory/run.py --model "$model" --fixture "$fixture" --steps 1 \
 --cap 24 --resident 35 --output build-phase3a/cap-24 > build-phase3a/cap-24-wrapper.log 2>&1
