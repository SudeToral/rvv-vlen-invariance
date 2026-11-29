#!/usr/bin/env bash
# Native (silicon) counterpart of conformance/run-model-fz.sh, added 2026-11-19 for the BSC HCA RISC-V nodes.
# It runs the SAME statically linked logit-dump binary that produced the QEMU golden files, directly on the
# board (no QEMU), and records one logits.f32 file per cell plus its sha256.
# Usage (on a compute node, inside the bundle dir made by hw/pack.sh):
#     ./run-native.sh [TAG]
# env CELLS = space-separated MODE:UBATCH:THREADS:DET:FA (default: the phase-1 identity set below)
#     MODEL (default ./qwen2.5-0.5b-instruct-q8_0.gguf), N_GEN (default 8, as in the golden runs), PERF=1 to wrap in perf stat
# Results: ./out/<UTC>-<host>[-TAG]/ with info.txt, summary.txt and one dir per cell. Compare with expected.txt.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
model=${MODEL:-$here/qwen2.5-0.5b-instruct-q8_0.gguf}
bin=$here/logit-dump
out=$here/out/$(date -u +%Y%m%dT%H%M%SZ)-$(hostname -s)${1:+-$1}
mkdir -p "$out"
cp "$here/prompt.txt" "$out/prompt.txt"
gcc -march=rv64gcv -O2 -x c - -o "$out/vlenb" <<'EOF' 2>/dev/null || true
#include <stdio.h>
int main(){unsigned long v;__asm__ volatile("csrr %0, vlenb":"=r"(v));printf("%lu\n",v*8);return 0;}
EOF
{
  echo "host: $(hostname) ; date: $(date -u +%FT%TZ)"
  echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-)"
  echo "isa: $(grep -m1 '^isa' /proc/cpuinfo | cut -d: -f2-)"
  echo "vlen: $(${WRAP:-} "$out/vlenb" 2>/dev/null || echo unknown)"
  echo "kernel: $(uname -r) ; affinity: $(taskset -pc $$ | cut -d: -f2-)"
  echo "slurm: job=${SLURM_JOB_ID:-none} partition=${SLURM_JOB_PARTITION:-none}"
  echo "logit-dump sha256: $(sha256sum "$bin" | cut -d' ' -f1)"
  echo "model: $(basename "$model") sha256: $(sha256sum "$model" | cut -d' ' -f1)"
  echo "prompt sha256: $(sha256sum "$out/prompt.txt" | cut -d' ' -f1)"
  echo "N_GEN=${N_GEN:-8} PERF=${PERF:-0} WRAP=${WRAP:-none}"
} > "$out/info.txt"
cat "$out/info.txt"
for cell in ${CELLS:-force:128:1:1:0 force:128:4:1:0 force:1:4:1:0 force:7:4:1:0 force:128:4:1:1 0:128:1:0:0 0:128:4:0:0}; do
  IFS=: read -r mode ub th det fa <<< "$cell"
  name=mode$mode-ub$ub-t$th-det$det-fa$fa
  mkdir -p "$out/$name"
  # WRAP (2026-11-24): optional launcher prefix, e.g. WRAP=./run_on_ai.sh for the K3 A100 cores
  cmd=(${WRAP:-} env GGML_VLA_Q8=$mode GGML_RVV_DET=$det FA=$fa HASH=0 "$bin" "$model" "$out/prompt.txt" "$out/$name" "$ub" "$th" "${N_GEN:-8}")
  [ "${PERF:-0}" = 1 ] && cmd=(perf stat -e cycles,instructions -o "$out/$name/perf.txt" "${cmd[@]}")
  printf '%q ' "${cmd[@]}" > "$out/$name/cmd"; echo >> "$out/$name/cmd"
  s=$(date +%s%N)
  "${cmd[@]}" > "$out/$name/log" 2>&1 || echo "exit $?" >> "$out/$name/log"
  t=$(( ($(date +%s%N) - s) / 1000000 ))
  echo "$name: ${t} ms, logits sha256 $(sha256sum "$out/$name/logits.f32" 2>/dev/null | cut -c1-16)" | tee -a "$out/summary.txt"
done
echo "results: $out"
