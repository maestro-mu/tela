#!/usr/bin/env bash
set -euo pipefail
source "$HOME/.config/tela/env.sh"
build=build-volta-rework
"$CXX" -std=c++20 -O3 -Wall -Wextra -Werror -fPIC -shared -Inative/src -I/usr/local/cuda/include \
  scripts/volta/benchmarks/a16_adapter.cpp -o "$build/liba16.so" \
  -Wl,--start-group "$build/libh3_volta.a" "$build/libh3_core.a" -Wl,--end-group \
  -L/usr/local/cuda/lib64 -Wl,-rpath,/usr/local/cuda/lib64 -lcudart -lcublasLt -ldl -pthread
: "${TELA_FT_ROOT:?fixed FasterTransformer df4a7534860137e060e18d2ebf019906120ea204}"
test "$(git -C "$TELA_FT_ROOT" rev-parse HEAD)" = df4a7534860137e060e18d2ebf019906120ea204
test "$(git -C "$TELA_FT_ROOT/3rdparty/cutlass" rev-parse HEAD)" = cc85b64cf676c45f98a17e3a47c0aafcf817f088
nvcc -std=c++17 -O3 -arch=sm_70 -Wno-deprecated-gpu-targets -DBUILD_CUTLASS_MIXED_GEMM \
  -I"$TELA_FT_ROOT" -I"$TELA_FT_ROOT/3rdparty/cutlass/include" \
  -I"$TELA_FT_ROOT/src/fastertransformer/cutlass_extensions/include" \
  -Xcompiler=-fPIC -shared scripts/volta/benchmarks/ft_adapter.cu -o "$build/libft.so" -Xptxas=-v
