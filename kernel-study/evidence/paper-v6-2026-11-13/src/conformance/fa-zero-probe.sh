#!/usr/bin/env bash
# C-5: build and run fa-zero-probe.cpp (inside the VM) at VLEN 128 and 1024, contract and control.
# usage: conformance/fa-zero-probe.sh  -> results/conformance/<UTC>-fa-zero-probe/log.txt
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
b=${1:-~/build/vla-int-abl}
out=$here/../results/conformance/$(date -u +%Y%m%dT%H%M%SZ)-fa-zero-probe
mkdir -p "$out"
src=$(grep '^CMAKE_HOME_DIRECTORY' "$b/CMakeCache.txt" | cut -d= -f2)
riscv64-linux-gnu-g++-14 -O2 -march=rv64gcv_zfh -mabi=lp64d -Wall -Wextra -I"$src/ggml/include" "$here/fa-zero-probe.cpp" \
  -o "$out/fa-zero-probe" "$b/ggml/src/libggml.a" "$b/ggml/src/libggml-cpu.a" "$b/ggml/src/libggml-base.a" \
  -static -fopenmp -lm -lpthread 2> /dev/null
Q=~/src/qemu-plugins/qemu-8.2.2+ds/build/qemu-riscv64
for vlen in 128 1024; do
  for det in 1 0; do
    echo "== VLEN $vlen GGML_RVV_DET=$det" | tee -a "$out/log.txt"
    env GGML_RVV_DET=$det OMP_WAIT_POLICY=passive $Q -cpu "rv64,v=true,vlen=$vlen,zfh=true,x-zvfh=true" "$out/fa-zero-probe" 2>&1 \
      | grep -v 'vector version' | tee -a "$out/log.txt"
  done
done
echo "results: $out"
