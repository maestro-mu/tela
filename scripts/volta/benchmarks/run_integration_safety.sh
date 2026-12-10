#!/usr/bin/env bash
set -euo pipefail
source "$HOME/.config/tela/env.sh"
build=build-volta-integration
results="$build/results"
ctest --test-dir "$build" --output-on-failure > "$results/ctest.log" 2>&1
env -u LD_PRELOAD ASAN_OPTIONS=protect_shadow_gap=0:detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
  ctest --test-dir build-volta-integration-asan --output-on-failure > "$results/asan.log" 2>&1
for test in integration component a16 dense; do
  compute-sanitizer --tool memcheck --error-exitcode 99 "$build/test_volta_$test" > "$results/memcheck-$test.log" 2>&1
done
bash scripts/racecheck.sh "$build" > "$results/racecheck.log" 2>&1
python3 scripts/profile_mem.py --repeat 2 --ram-cap 2G --warm-max-write-mb 1 --max-vram-leak-mb 0 \
  --forbid-nonzero --forbid-oom --forbid-orphans --json "$results/memory.json" -- "$build/test_volta_integration" > "$results/memory.log" 2>&1
python3 scripts/check_spills.py "$build" --strict-hot --json "$results/spills.json" > "$results/spills.log" 2>&1
cuobjdump --dump-sass "$build/libh3_volta.a" > "$results/sass.log" 2>&1
cuobjdump --dump-sass "$build/libh3_volta_dit.a" > "$results/sass-dit.log" 2>&1
python3 scripts/volta/mutation_integration.py --run-only > "$results/mutation.log" 2>&1
