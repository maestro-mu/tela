#!/usr/bin/env bash
set -euo pipefail
cd "${TELA_PROBE_ROOT:-$HOME/tela}"
source "$HOME/.config/tela/env.sh"
mkdir -p build-volta-probe/results
nvcc -std=c++20 -O3 -arch=sm_70 -Wno-deprecated-gpu-targets \
  -Xcompiler=-Wall,-Wextra,-fPIC --shared scripts/volta/benchmarks/probe.cu \
  -o build-volta-probe/libprobe.so -lcublasLt -lcuda -Xptxas=-v
