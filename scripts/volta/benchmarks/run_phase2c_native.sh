#!/usr/bin/env bash
set -euo pipefail
source "$HOME/.config/tela/env.sh"
results=build-volta-phase2c/results
ctest --test-dir build-volta-dense --output-on-failure > "$results/native-tests.log" 2>&1
cp build-volta-dense/Testing/Temporary/LastTest.log "$results/native-LastTest.log"
python3 scripts/volta/mutation_dense.py --run-only > "$results/mutation.log" 2>&1
python3 scripts/check_spills.py build-volta-dense --strict-hot --json "$results/spills-production.json" > "$results/spills-production.log" 2>&1
compute-sanitizer --tool memcheck --error-exitcode 86 ./build-volta-dense/test_volta_dense > "$results/native-memcheck.log" 2>&1
bash scripts/racecheck.sh build-volta-dense > "$results/native-racecheck-suite.log" 2>&1
python3 scripts/profile_mem.py --repeat 2 --json "$results/profile-mem.json" \
  --forbid-nonzero --forbid-oom --forbid-orphans --warm-max-write-mb 1 --max-vram-leak-mb 0 --max-rss-mb 2048 \
  -- ./build-volta-dense/test_volta_dense > "$results/profile-mem.log" 2>&1
export LD_PRELOAD="/usr/local/cuda/lib64/libcublasLt.so.12${LD_PRELOAD:+:$LD_PRELOAD}"
"$HOME/venvs/comfy-v100/bin/python" scripts/volta/benchmarks/compare_phase2c.py \
  --cat --cat32 --production --ceilings --only wmma_fp32 fa2_cast_fp32 cutlass_cast_fp32 cat_fp32_lse_prepare production_full128 \
  --output "$results/native32.json" > "$results/native32.log" 2>&1
