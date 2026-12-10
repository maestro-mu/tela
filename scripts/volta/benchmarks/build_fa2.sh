#!/usr/bin/env bash
set -euo pipefail
: "${TELA_FA2_ROOT:?isolated peisuke checkout at b12f7a818695b6d94b66a327387533822e76670d}"
test "$(git -C "$TELA_FA2_ROOT" rev-parse HEAD)" = b12f7a818695b6d94b66a327387533822e76670d
git -C "$TELA_FA2_ROOT" diff --quiet HEAD --
source "$HOME/.config/tela/env.sh"
python="$HOME/venvs/comfy-v100/bin/python"
torch_root="$("$python" -c 'import torch; print(torch.__path__[0])')"
mkdir -p build-volta-phase2c/results
nvcc -std=c++20 -O3 -arch=sm_70 -Wno-deprecated-gpu-targets --expt-relaxed-constexpr \
  --expt-extended-lambda -Xcompiler=-fPIC --shared -Xptxas=-v -lineinfo \
  -DFLASHATTENTION_DISABLE_DROPOUT -DFLASHATTENTION_DISABLE_ALIBI \
  -DFLASHATTENTION_DISABLE_LOCAL -DFLASHATTENTION_DISABLE_SOFTCAP \
  -I"$TELA_FA2_ROOT/csrc/flash_attn/src" -I"$TELA_FA2_ROOT/csrc/cutlass/include" \
  -I"$torch_root/include" -I"$torch_root/include/torch/csrc/api/include" \
  scripts/volta/benchmarks/fa2_adapter.cu -o build-volta-phase2c/libfa2.so \
  -L"$torch_root/lib" -Xlinker=-rpath -Xlinker="$torch_root/lib" -lc10 -lc10_cuda -ltorch_cuda
