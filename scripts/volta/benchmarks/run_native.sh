#!/usr/bin/env bash
set -euo pipefail
cd "${TELA_PROBE_ROOT:-$HOME/tela}"
source "$HOME/.config/tela/env.sh"
# Select Toolkit 12.9 in this process; torch otherwise preloads its wheel's cuBLASLt 12.6.
export LD_PRELOAD="$CUDA_HOME/lib64/libcudart.so.12:$CUDA_HOME/lib64/libcublasLt.so.12:$CUDA_HOME/lib64/libcublas.so.12"
exec "$HOME/venvs/comfy-v100/bin/python" scripts/volta/benchmarks/gemm.py "$@"
