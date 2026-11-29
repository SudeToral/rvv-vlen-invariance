#!/bin/bash
# 2026-11-24: K3 A100 cores (fireflyk3). Part 1 = probe, part 2 = identity cells (same logit-dump, same models).
# Submit from ~/hw-bundle:  sbatch -p fireflyk3 a100.sbatch
# Prediction (written before the run): every det1 (contract) cell equals hw/expected.txt, whatever the A100 VLEN is.
# Upstream (det0) cells: no prediction; compare with the X100 hashes and with stock QEMU at the A100's VLEN.
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH --time=03:00:00
#SBATCH -o a100-%j.out
set -u
cd ~/hw-bundle
P=out/a100-probe-$(date -u +%Y%m%dT%H%M%SZ)-$(hostname -s); mkdir -p "$P"
gcc -march=rv64gcv -O2 -x c - -o "$P/vlenb" <<'C'
#include <stdio.h>
int main(){unsigned long v;__asm__ volatile("csrr %0, vlenb":"=r"(v));printf("%lu\n",v*8);return 0;}
C
cpu_of() { awk '{print $39}' /proc/self/stat; }
{
  echo "date: $(date -u +%FT%TZ) host: $(hostname) job: ${SLURM_JOB_ID:-none}"
  echo "--- without wrapper (X100 expected)"
  echo "cpu: $(cpu_of)  vlen: $("$P/vlenb")  allowed: $(grep Cpus_allowed_list /proc/self/status | cut -f2)"
  echo "--- with run_on_ai.sh"
  ./run_on_ai.sh bash -c 'echo "cpu: $(awk "{print \$39}" /proc/self/stat)  allowed: $(grep Cpus_allowed_list /proc/self/status | cut -f2)"'
  echo "wrapper exit: $?"
  echo "vlen: $(./run_on_ai.sh "$P/vlenb")"
  echo "--- perf on A100"
  ./run_on_ai.sh perf stat -e cycles,instructions "$P/vlenb" 2>&1 | tail -8
  echo "--- cpuinfo (all processors)"
  cat /proc/cpuinfo
} > "$P/probe.txt" 2>&1
cat "$P/probe.txt" | head -30
# Part 2 only if the wrapper works and reports a vector length
if ./run_on_ai.sh "$P/vlenb" >/dev/null 2>&1; then
  export WRAP=$PWD/run_on_ai.sh
  CELLS="force:128:1:1:0 force:128:4:1:0 force:1:4:1:0 force:128:4:1:1 0:128:1:0:0 0:128:4:0:0" ./run-native.sh a100-q8
  C="force:128:4:1:0 force:1:4:1:0 force:128:4:1:1 0:128:4:0:0"
  MODEL=$PWD/qwen2.5-0.5b-instruct-q4_0.gguf CELLS="$C" ./run-native.sh a100-q4
  MODEL=$PWD/Llama-3.2-1B-Instruct-Q8_0.gguf CELLS="$C" ./run-native.sh a100-llama
else
  echo "wrapper or vlenb failed under run_on_ai.sh; identity part skipped" | tee -a "$P/probe.txt"
fi
