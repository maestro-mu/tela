#!/usr/bin/env bash
set -euo pipefail
source "$HOME/.config/tela/env.sh"
build=build-phase3a
model=/home/mune/ComfyUI/models/diffusion_models/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors
python=/home/mune/venvs/comfy-v100/bin/python
ctest --test-dir "$build" --output-on-failure > "$build/ctest-final.log" 2>&1
env -u LD_PRELOAD ASAN_OPTIONS=protect_shadow_gap=0:detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
 ctest --test-dir build-phase3a-asan --output-on-failure > "$build/asan.log" 2>&1
for test in integration component a16 dense trajectory; do
 compute-sanitizer --tool memcheck --error-exitcode 99 "$build/test_volta_$test" > "$build/memcheck-$test.log" 2>&1
done
bash scripts/racecheck.sh "$build" > "$build/racecheck.log" 2>&1
python3 scripts/volta/mutation_component.py --build "$build" --policies --scaling --run-only > "$build/mutation-component.log" 2>&1
python3 scripts/volta/mutation_a16.py --build "$build" --policies --run-only > "$build/mutation-a16.log" 2>&1
python3 scripts/volta/mutation_integration.py --build "$build" --run-only > "$build/mutation-integration.log" 2>&1
"$python" scripts/volta/benchmarks/trajectory/mutate.py --model "$model" --fixture "$build/safety-fixture" \
 --expected "$build/api-results-v3/baseline" --run-only > "$build/mutation-trajectory.log" 2>&1
"$python" scripts/volta/benchmarks/trajectory/negative.py --model "$model" --fixture "$build/safety-fixture" \
 --output "$build/negative-fixtures" > "$build/negative.log" 2>&1
python3 scripts/profile_mem.py --repeat 2 --ram-cap 80G --warm-max-write-mb 1 --max-vram-leak-mb 0 \
 --forbid-nonzero --forbid-oom --forbid-orphans --json "$build/memory-api.json" -- \
 bash scripts/volta/benchmarks/trajectory/api_memory.sh \
 > "$build/memory-api.log" 2>&1
