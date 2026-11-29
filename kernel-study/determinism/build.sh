#!/usr/bin/env bash
# Build logit-dump against one llama.cpp build dir (static libs). Run inside the VM.
# usage: determinism/build.sh [BUILD_DIR]   (default ~/build/vla-int-nozvfh) -> BUILD_DIR/logit-dump
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
b=${1:-~/build/vla-int-nozvfh}
src=$(grep '^CMAKE_HOME_DIRECTORY' "$b/CMakeCache.txt" | cut -d= -f2)
riscv64-linux-gnu-g++-14 -O2 -g -march=rv64gcv_zfh -mabi=lp64d -Wall -Wextra -I"$src/include" -I"$src/ggml/include" \
  "$here/logit-dump.cpp" -o "$b/logit-dump" \
  "$b/src/libllama.a" "$b/ggml/src/libggml.a" "$b/ggml/src/libggml-cpu.a" "$b/ggml/src/libggml-base.a" \
  -static -fopenmp -lm -lpthread
echo "built $b/logit-dump (src $src)"
