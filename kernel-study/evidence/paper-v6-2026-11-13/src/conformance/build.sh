#!/usr/bin/env bash
# Build the conformance harness (RVV, against one fork build dir) and the scalar reference (rv64gc, no V). In the VM.
# usage: conformance/build.sh [BUILD_DIR [OUT_DIR]]   (default ~/build/vla-int-abl, ~/build/conformance)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
b=${1:-~/build/vla-int-abl}
o=${2:-~/build/conformance}
mkdir -p "$o"
src=$(grep '^CMAKE_HOME_DIRECTORY' "$b/CMakeCache.txt" | cut -d= -f2)
riscv64-linux-gnu-g++-14 -O2 -g -march=rv64gcv_zfh -mabi=lp64d -Wall -Wextra -I"$src/ggml/include" -I"$here" \
  "$here/harness.cpp" -o "$o/harness" \
  "$b/ggml/src/libggml.a" "$b/ggml/src/libggml-cpu.a" "$b/ggml/src/libggml-base.a" -static -fopenmp -lm -lpthread
riscv64-linux-gnu-gcc-14 -O2 -g -march=rv64gc -mabi=lp64d -ffp-contract=off -Wall -Wextra -I"$here" \
  "$here/cref.c" -o "$o/cref" -static -lm
# the reference must contain no vector instruction of its own (it also runs with v=false, which would trap)
if riscv64-linux-gnu-objdump -d "$o/cref" | grep -qE '\bvset(i)?vli?\b'; then echo "cref contains vector code" >&2; exit 1; fi
{
  echo "fork build: $b (source $src, $(git -C "$src" rev-parse HEAD), dirty files $(git -C "$src" status --short | wc -l))"
  echo "libggml-cpu.a sha256: $(sha256sum "$b/ggml/src/libggml-cpu.a" | cut -d' ' -f1)"
  echo "rvv-det.h sha256: $(sha256sum "$src/ggml/src/ggml-cpu/rvv-det.h" | cut -d' ' -f1)"
  echo "harness sha256: $(sha256sum "$o/harness" | cut -d' ' -f1)"
  echo "cref sha256: $(sha256sum "$o/cref" | cut -d' ' -f1)"
  echo "compiler: $(riscv64-linux-gnu-gcc-14 --version | head -1)"
} > "$o/build-info.txt"
cat "$o/build-info.txt"
