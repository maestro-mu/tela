#!/usr/bin/env bash
set -euo pipefail
source "$HOME/.config/tela/env.sh"
build=${1:-build-volta-numeric}
bash scripts/volta/benchmarks/build_component.sh "$build"
"$CXX" -std=c++20 -O3 -Wall -Wextra -Werror -fPIC -shared -Inative/src -I/usr/local/cuda/include \
  scripts/volta/benchmarks/a16_adapter.cpp -o "$build/liba16.so" \
  -Wl,--start-group "$build/libh3_volta.a" "$build/libh3_core.a" -Wl,--end-group \
  -L/usr/local/cuda/lib64 -Wl,-rpath,/usr/local/cuda/lib64 -lcudart -lcublasLt -ldl -pthread
