#!/usr/bin/env bash
# Build and run int-test.cpp against the integration fork build (default ~/build/vla-int-nozvfh) under QEMU.
# usage: vla-kernel/int-test.sh [BUILD_DIR [QEMU_CPU]]   (inside the VM). Writes results/vla-int/<UTC>/.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
b=${1:-~/build/vla-int-nozvfh}
cpu=${2:-rv64,v=true,vlen=128,zfh=true,x-zvfh=false,x-zvfhmin=false}
src=$here/../workspace/llama-vla
out=$here/../results/vla-int/$(date -u +%Y%m%dT%H%M%SZ)${INT_TAG:+-$INT_TAG}  # INT_TAG: parallel runs
mkdir -p "$out"
# INT_NOBUILD=1: reuse $b/int-test (parallel runs on one build must not relink it concurrently)
[ -n "${INT_NOBUILD:-}" ] || riscv64-linux-gnu-g++-14 -O2 -g -march=rv64gcv_zfh -mabi=lp64d -Wall -Wextra -I"$src/ggml/include" \
  "$here/int-test.cpp" -o "$b/int-test" \
  "$b/ggml/src/libggml.a" "$b/ggml/src/libggml-cpu.a" "$b/ggml/src/libggml-base.a" -fopenmp -lm -lpthread
{
  echo "build: $b ($(git -C "$src" rev-parse HEAD), branch $(git -C "$src" rev-parse --abbrev-ref HEAD), dirty files:" \
       "$(git -C "$src" status --short | wc -l))"
  echo "libggml-cpu.a sha256: $(sha256sum "$b/ggml/src/libggml-cpu.a" | cut -d' ' -f1)"
  echo "qemu_cpu: $cpu"
  echo "env: GGML_VLA_Q8=${GGML_VLA_Q8:-} VLA_Q8_SCALES=${VLA_Q8_SCALES:-} (unset scales = fp16 since 2026-11-08)"
} > "$out/info.txt"
git -C "$src" diff > "$out/fork.diff"
# raw Zvqdotq words in the fork's kernel object (review M4, 2026-11-08): vtype e32 + slice LMUL on every path
obj=$(find "$b/ggml/src" -name 'vla_q8.c.o' | head -1)
riscv64-linux-gnu-objdump -d --no-show-raw-insn "$obj" > "$out/vla_q8-fork.dis"
python3 -I "$here/check-vqdot.py" "$out/vla_q8-fork.dis" > "$out/check-vqdot.txt" || { cat "$out/check-vqdot.txt"; exit 1; }
echo "check_vqdot ($obj): $(tail -1 "$out/check-vqdot.txt")" | tee -a "$out/info.txt"
QEMU_LD_PREFIX=/usr/riscv64-linux-gnu ~/src/qemu-plugins/qemu-8.2.2+ds/build/qemu-riscv64 -cpu "$cpu" "$b/int-test" 2>&1 \
  | grep -v 'vector version' | tee "$out/log.txt"
echo "results: $out"
