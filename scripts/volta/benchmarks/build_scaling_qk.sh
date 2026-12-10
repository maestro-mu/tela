#!/usr/bin/env bash
set -euo pipefail
source "$HOME/.config/tela/env.sh"
build=${1:-build-volta-scaling}
fmha_root=${TELA_FMHA_ROOT:-$HOME/tela-phase2c-1cat}
cutlass_root=${TELA_CUTLASS_ROOT:-$HOME/tela-phase2c-cutlass}
test "$(git -C "$fmha_root" rev-parse HEAD)" = d02a050666497ba88c9c048f656f46ae544fc170
test "$(git -C "$cutlass_root" rev-parse HEAD)" = da5e086dab31d63815acafdac9a9c5893b1c69e2
nvcc -std=c++20 -O3 -arch=sm_70 -Wno-deprecated-gpu-targets \
  --expt-relaxed-constexpr --expt-extended-lambda -Inative/src \
  -I"$fmha_root/flash-attention-v100/kernel/h3" -I"$cutlass_root/include" \
  -I"$cutlass_root/examples/41_fused_multi_head_attention" -Xcompiler=-fPIC -shared \
  scripts/volta/benchmarks/scaling_qk.cu -o "$build/libscaling-qk.so"
