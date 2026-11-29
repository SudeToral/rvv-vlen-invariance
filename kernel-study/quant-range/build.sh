#!/usr/bin/env bash
# Build the E5 quantizer range test against a pinned llama.cpp build. Run inside the Lima VM.
#
# usage: quant-range/build.sh LLAMA_BUILD   (rv64-default or rv64-nozvfh, under ~/build)
# Output: ~/build/qrange-<LLAMA_BUILD>/quant_range (+ build-info.txt).
set -euo pipefail

variant=$1
here=$(cd "$(dirname "$0")" && pwd)
src=$here/../workspace/llama-upstream
lib=~/build/$variant
out=~/build/qrange-$variant
mkdir -p "$out"

cc=riscv64-linux-gnu-gcc-14
cxx=riscv64-linux-gnu-g++-14
# no -ffast-math: part 1 must use the same IEEE FP32 operations as the quantizers
flags=(-O2 -g -march=rv64gcv -mabi=lp64d -Wall -Wextra -Werror -I"$src/ggml/include" -I"$src/ggml/src")
$cc "${flags[@]}" -c "$here/quant_range.c" -o "$out/quant_range.o"
$cxx -o "$out/quant_range" "$out/quant_range.o" \
  "$lib/ggml/src/libggml-cpu.a" "$lib/ggml/src/libggml-base.a" -fopenmp -lm -lpthread

{
  echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "llama_build: $variant ($(sha256sum "$lib/ggml/src/libggml-cpu.a" | cut -d' ' -f1) libggml-cpu.a)"
  echo "source: $(git -C "$src" rev-parse HEAD)"
  echo "compiler: $($cc --version | head -1)"
  echo "flags: ${flags[*]}"
  echo "quant_range_sha256: $(sha256sum "$out/quant_range" | cut -d' ' -f1)"
} > "$out/build-info.txt"
cat "$out/build-info.txt"
