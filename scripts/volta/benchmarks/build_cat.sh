#!/usr/bin/env bash
set -euo pipefail
: "${TELA_CAT_ROOT:?isolated 1Cat v1.6.0 checkout}"
: "${TELA_CAT_CUTLASS:?isolated CUTLASS v4.4.2 checkout}"
test "$(git -C "$TELA_CAT_ROOT" rev-parse HEAD)" = d02a050666497ba88c9c048f656f46ae544fc170
test "$(git -C "$TELA_CAT_CUTLASS" rev-parse HEAD)" = da5e086dab31d63815acafdac9a9c5893b1c69e2
git -C "$TELA_CAT_ROOT" diff --quiet HEAD --
git -C "$TELA_CAT_CUTLASS" diff --quiet HEAD --
source "$HOME/.config/tela/env.sh"
mkdir -p build-volta-phase2c/results
nvcc -std=c++20 -O3 -arch=sm_70 -Wno-deprecated-gpu-targets --expt-relaxed-constexpr \
  --expt-extended-lambda -Xcompiler=-fPIC --shared -Xptxas=-v -lineinfo \
  -I"$TELA_CAT_ROOT/flash-attention-v100/kernel/h3" -I"$TELA_CAT_CUTLASS/include" \
  -I"$TELA_CAT_CUTLASS/examples/41_fused_multi_head_attention" \
  scripts/volta/benchmarks/cat_adapter.cu -o build-volta-phase2c/libcat.so
