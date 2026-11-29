#!/usr/bin/env bash
# Diagnostic (2026-11-20) for the X60 1-thread anomaly (JOURNAL 2026-11-20): is 1-thread speed core-dependent (H1),
# FP16-path dependent (H2), or neither? Short runs; perf stat gives cycles, instructions and task-clock per run.
# Usage (compute node, bundle dir):  ./diag-1thread.sh TAG
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
m=$here/qwen2.5-0.5b-instruct-q8_0.gguf
out=$here/out/diag-$(date -u +%Y%m%dT%H%M%SZ)-$(hostname -s)${1:+-$1}
mkdir -p "$out"
exec > >(tee "$out/diag.txt") 2>&1
echo "host $(hostname); cpu $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-)"
echo "--- busiest processes"; top -bn1 | sed -n 7,17p
echo "--- per-core interrupts (total since boot)"; awk 'NR>1{for(i=2;i<=9;i++)s[i]+=$i} END{for(i=2;i<=9;i++)printf "cpu%d %d\n",i-2,s[i]}' /proc/interrupts
echo "--- per-core freq"; for c in 0 1 2 3 4 5 6 7; do printf "cpu$c %s  " "$(cat /sys/devices/system/cpu/cpu$c/cpufreq/scaling_cur_freq 2>/dev/null)"; done; echo
echo "--- perf check"; perf stat -e cycles,instructions true 2>&1 | head -5
PERF=(perf stat -x, -e task-clock,cycles,instructions -o)
if ! perf stat -e cycles true >/dev/null 2>&1; then
  if perf stat -e task-clock true >/dev/null 2>&1; then PERF=(perf stat -x, -e task-clock -o); else PERF=(); fi
fi
echo "perf mode: ${PERF[*]:-none}"
bench() {  # label core envs...
  local label=$1 core=$2; shift 2
  local r
  local p=(); [ ${#PERF[@]} -gt 0 ] && p=("${PERF[@]}" "$out/perf-$label.csv")
  touch "$out/perf-$label.csv"
  r=$(OMP_PROC_BIND=false taskset -c "$core" "${p[@]}" \
      env "$@" "$here/llama-bench" -m "$m" -p 64 -n 8 -ub 128 -t 1 -fa 0 -r 2 -o csv 2>/dev/null \
      | awk -F, 'NR>1{gsub(/"/,""); printf "%s ", $(NF-1)}')
  local cyc ins tc
  tc=$(grep task-clock "$out/perf-$label.csv" | cut -d, -f1); cyc=$(grep ',cycles' "$out/perf-$label.csv" | cut -d, -f1)
  ins=$(grep ',instructions' "$out/perf-$label.csv" | cut -d, -f1)
  echo "$label core=$core tok/s(pp64 tg8)= $r | task-clock_ms=$tc cycles=$cyc instr=$ins GHz=$(awk -v c="$cyc" -v t="$tc" 'BEGIN{if(t>0)printf "%.2f",c/t/1e6}') IPC=$(awk -v c="$cyc" -v i="$ins" 'BEGIN{if(c>0)printf "%.2f",i/c}')"
}
echo "--- H1: upstream (off), 1 thread, pinned to different cores"
for c in 0 3 4 7; do bench off-core$c $c GGML_VLA_Q8=0 GGML_RVV_DET=0; done
echo "--- H2: kernel vs paths, 1 thread, FA0, core 4"
bench kernel-core4 4 GGML_VLA_Q8=force GGML_RVV_DET=0
bench paths-core4 4 GGML_VLA_Q8=force GGML_RVV_SEQK=1
echo "--- reference: off, 4 threads (cores 4-7), same short test"
OMP_PROC_BIND=false taskset -c 4-7 env GGML_VLA_Q8=0 "$here/llama-bench" -m "$m" -p 64 -n 8 -ub 128 -t 4 -fa 0 -r 2 -o csv 2>/dev/null \
  | awk -F, 'NR>1{gsub(/"/,""); printf "%s ", $(NF-1)} END{print ""}'
echo "results: $out"
