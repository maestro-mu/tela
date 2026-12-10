#!/usr/bin/env bash
set -euo pipefail
source "$HOME/.config/tela/env.sh"
build=${1:-build-phase3a}
"$CXX" -std=c++20 -O3 -Wall -Wextra -Werror -fPIC -shared -Inative/src -Inative/third_party -I/usr/local/cuda/include \
 native/apps/volta/trajectory.cpp -o "$build/libtrajectory.so" \
 -Wl,--start-group "$build/libh3_volta_dit.a" "$build/libh3_volta.a" "$build/libh3_core.a" -Wl,--end-group \
 -L/usr/local/cuda/lib64 -Wl,-rpath,/usr/local/cuda/lib64 -lcudart -lcublasLt -ldl -pthread
