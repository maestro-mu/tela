#!/usr/bin/env bash
set -euo pipefail
cd "${TELA_PROBE_ROOT:-$HOME/tela}"
source "$HOME/.config/tela/env.sh"
probe_tool="${1:-memcheck}"
case "$probe_tool" in memcheck|racecheck|synccheck) ;; *) exit 2 ;; esac
export LD_PRELOAD="$CUDA_HOME/lib64/libcudart.so.12:$CUDA_HOME/lib64/libcublasLt.so.12:$CUDA_HOME/lib64/libcublas.so.12"
exec compute-sanitizer --target-processes all --tool "$probe_tool" --error-exitcode 99 \
  "$HOME/venvs/comfy-v100/bin/python" scripts/volta/benchmarks/gemm.py --smoke \
  --output "build-volta-probe/results/native-$probe_tool.json"
