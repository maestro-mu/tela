#!/usr/bin/env bash
set -euo pipefail
: "${TELA_PRIOR_ROOT:?isolated tlsneo checkout at b61a7fbb425650accaa0a1021a055ed4b0e5dd17}"
test "$(git -C "$TELA_PRIOR_ROOT" rev-parse HEAD)" = b61a7fbb425650accaa0a1021a055ed4b0e5dd17
git -C "$TELA_PRIOR_ROOT" diff --quiet HEAD --
source "$HOME/.config/tela/env.sh"
mkdir -p build-volta-prior/results
nvcc -std=c++20 -O3 -arch=sm_70 -Wno-deprecated-gpu-targets \
  -Xcompiler=-Wall,-Wextra,-fPIC --shared -Inative/src \
  scripts/volta/benchmarks/candidate.cu -o build-volta-prior/libcandidate.so -Xptxas=-v
"$CXX" -std=c++20 -O3 -Wall -Wextra -Werror -fPIC -shared \
  -I"$TELA_PRIOR_ROOT/native/src" -I/usr/local/cuda/include \
  scripts/volta/benchmarks/prior_adapter.cpp -o build-volta-prior/libprior.so \
  -Wl,--start-group "$TELA_PRIOR_ROOT"/build/libh3_{kernels,core}.a -Wl,--end-group \
  -L/usr/local/cuda/lib64 -Wl,-rpath,/usr/local/cuda/lib64 -lcublasLt -lcudart -ldl -pthread
"$CXX" -std=c++20 -O3 -Wall -Wextra -Werror -fPIC -shared -Inative/src -I/usr/local/cuda/include \
  scripts/volta/benchmarks/baseline_adapter.cpp -o build-volta-prior/libbaseline.so \
  -Wl,--start-group build-volta/libh3_{volta,core}.a -Wl,--end-group \
  -L/usr/local/cuda/lib64 -Wl,-rpath,/usr/local/cuda/lib64 -lcublasLt -lcudart -ldl -pthread
