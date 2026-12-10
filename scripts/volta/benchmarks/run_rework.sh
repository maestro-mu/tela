#!/usr/bin/env bash
set -euo pipefail
source "$HOME/.config/tela/env.sh"
export LD_PRELOAD="/usr/local/cuda/lib64/libcudart.so.12:/usr/local/cuda/lib64/libcublasLt.so.12${LD_PRELOAD:+:$LD_PRELOAD}"
results=build-volta-rework/results
mkdir -p "$results"
python="$HOME/venvs/comfy-v100/bin/python"
model="$HOME/ComfyUI/models/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"
nvidia-smi --query-gpu=timestamp,memory.total,memory.used,utilization.gpu,clocks.sm,clocks.mem,power.draw \
  --format=csv --loop=1 >"$results/telemetry.csv" &
telemetry_pid=$!
trap 'kill "$telemetry_pid" 2>/dev/null || true' EXIT
ctest --test-dir build-volta-rework --output-on-failure >"$results/ctest.log" 2>&1
"$python" scripts/volta/benchmarks/rework_bitexact.py --output "$results/bitexact.json" >"$results/bitexact.log" 2>&1
"$python" scripts/volta/benchmarks/rework_gemm.py --model "$model" --rows 128 --chunks 1024 \
  --output "$results/gemm-smoke.json" >"$results/gemm-smoke.log" 2>&1
"$python" scripts/volta/benchmarks/rework_activation.py --samples build-volta-rework/activation \
  --output "$results/activation.json" >"$results/activation.log" 2>&1
"$python" scripts/volta/benchmarks/rework_gemm.py --model "$model" \
  --output "$results/gemm.json" >"$results/gemm.log" 2>&1
"$python" scripts/volta/benchmarks/rework_scaling.py --output "$results/scaling.json" >"$results/scaling.log" 2>&1
"$python" scripts/volta/benchmarks/rework_oracles.py --model "$model" \
  --output "$results/oracles.json" >"$results/oracles.log" 2>&1
"$python" scripts/volta/benchmarks/rework_attention.py --same-build --output "$results/attention.json" >"$results/attention.log" 2>&1
"$python" scripts/volta/benchmarks/rework_transfer.py --model "$model" --output "$results/transfer.json" >"$results/transfer.log" 2>&1
"$python" scripts/volta/benchmarks/rework_startup.py --model "$model" --output "$results/startup.json" >"$results/startup.log" 2>&1
for test in a16 component; do
  compute-sanitizer --tool memcheck --error-exitcode 99 "build-volta-rework/test_volta_$test" >"$results/memcheck-$test.log" 2>&1
done
bash scripts/racecheck.sh build-volta-rework >"$results/racecheck.log" 2>&1
python3 scripts/profile_mem.py --repeat 2 --ram-cap 2G --warm-max-write-mb 1 --max-vram-leak-mb 0 \
  --forbid-nonzero --forbid-oom --json "$results/memory.json" -- build-volta-rework/test_volta_a16 >"$results/memory.log" 2>&1
python3 scripts/volta/mutation_a16.py --build build-volta-rework --run-only >"$results/mutation-a16.jsonl" 2>&1
env -u LD_PRELOAD ASAN_OPTIONS=protect_shadow_gap=0:detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
  ctest --test-dir build-volta-component-asan --output-on-failure >"$results/asan.log" 2>&1
printf 'rework GPU gates finished\n'
