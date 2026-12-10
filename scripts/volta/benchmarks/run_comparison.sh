#!/usr/bin/env bash
set -euo pipefail
source "$HOME/.config/tela/env.sh"
export LD_PRELOAD="/usr/local/cuda/lib64/libcublasLt.so.12${LD_PRELOAD:+:$LD_PRELOAD}"
results=build-volta-prior/results
model="$HOME/ComfyUI/models/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"
python="$HOME/venvs/comfy-v100/bin/python"
mkdir -p "$results"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,temperature.gpu,clocks.sm,clocks.mem,power.draw,ecc.errors.uncorrected.volatile.total \
  --format=csv --loop=1 > "$results/telemetry.csv" &
telemetry_pid=$!
trap 'kill "$telemetry_pid" 2>/dev/null || true' EXIT
PYTHONPATH=scripts/volta/benchmarks "$python" -m unittest test_candidates > "$results/policy-tests.log" 2>&1
"$python" scripts/volta/benchmarks/compare_gemm.py --model "$model" --output "$results/gemm.json" > "$results/gemm.log" 2>&1
"$python" scripts/volta/benchmarks/compare_attention.py --output "$results/attention.json" > "$results/attention.log" 2>&1
"$python" scripts/volta/benchmarks/compare_norm.py --output "$results/norm.json" > "$results/norm.log" 2>&1
"$python" scripts/volta/benchmarks/compare_storage.py --model "$model" --output "$results/storage.json" > "$results/storage.log" 2>&1
