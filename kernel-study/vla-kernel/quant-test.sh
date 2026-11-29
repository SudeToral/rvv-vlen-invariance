#!/usr/bin/env bash
# Build quant-test.c against a fork build and run it at VLEN 128..1024 (inside the VM). Writes results/quant-test/<UTC>/.
# usage: vla-kernel/quant-test.sh [BUILD_DIR]   (default ~/build/vla-int-nozvfh; CPU without Zvfh/Zvfhmin)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
b=${1:-~/build/vla-int-nozvfh}
out=$here/../results/quant-test/$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$out"
riscv64-linux-gnu-gcc-14 -O2 -g -march=rv64gcv_zfh -mabi=lp64d -Wall -Wextra -Werror "$here/quant-test.c" -o "$b/quant-test" \
  "$b/ggml/src/libggml-cpu.a" "$b/ggml/src/libggml-base.a" -lstdc++ -fopenmp -lm -lpthread
echo "build: $b libggml-cpu.a sha256 $(sha256sum "$b/ggml/src/libggml-cpu.a" | cut -d' ' -f1)" > "$out/info.txt"
for s in ggml_quantize_mat_q8_0_4x1 ggml_quantize_mat_q8_0_4x4; do
  riscv64-linux-gnu-objdump -d --no-show-raw-insn --disassemble=$s "$b/quant-test" > "$out/$s.dis"
done
status=0
for vlen in 128 256 512 1024; do
  cpu="rv64,v=true,vlen=$vlen,zfh=true,x-zvfh=false,x-zvfhmin=false"
  echo "qemu_cpu: $cpu" > "$out/vlen$vlen.txt"
  QEMU_LD_PREFIX=/usr/riscv64-linux-gnu ~/src/qemu-plugins/qemu-8.2.2+ds/build/qemu-riscv64 -cpu "$cpu" "$b/quant-test" 2>&1 \
    | grep -v 'vector version' >> "$out/vlen$vlen.txt" || status=1
  echo "VLEN $vlen: $(tail -1 "$out/vlen$vlen.txt")" | tee -a "$out/summary.txt"
done
echo "results: $out"
exit $status
