#!/usr/bin/env bash
# Diagnostic 3 (2026-11-20): is the X60 1-thread decode slowdown (diag2, H6) caused by KV position or by run duration?
#  Test K (position): tg8 starting at depth 0 vs depth 24 (llama-bench -d fills the KV cache first).
#     KV-position cause  => tg8@d24 much slower than tg8@d0.
#  Test D (duration/thermal): off tg8@d0, then a long off tg64, then tg8@d0 again; temperatures and clocks logged around it.
#     duration cause     => the second tg8@d0 is slower than the first, and/or temperatures rise / clocks drop.
# Usage (compute node, bundle dir):  ./diag3.sh TAG
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
m=$here/qwen2.5-0.5b-instruct-q8_0.gguf
out=$here/out/diag3-$(date -u +%Y%m%dT%H%M%SZ)-$(hostname -s)${1:+-$1}
mkdir -p "$out"
exec > >(tee "$out/diag3.txt") 2>&1
export OMP_PROC_BIND=close OMP_PLACES=cores
echo "host $(hostname); cpu $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-)"
state() { echo "  [$(date -u +%T)] temp_mC: $(cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null | tr '\n' ' ') cpu0_khz: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq 2>/dev/null) hw_khz: $(cat /sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_cur_freq 2>/dev/null)"; }
lb() {  # label envs... -- args...
  local label=$1; shift
  local e=(); while [ "$1" != "--" ]; do e+=("$1"); shift; done; shift
  local s; s=$(date +%s)
  env "${e[@]}" "$here/llama-bench" -m "$m" -ub 128 -o csv "$@" 2>/dev/null \
    | awk -F, -v L="$label" 'NR>1{gsub(/"/,""); printf "%-9s t=%s fa=%s tg=%s depth=%s  tok/s=%s\n", L, $12, $23, $36, $37, $(NF-1)}'
  echo "  (${label}: $(( $(date +%s) - s )) s wall)"
}
OFF=(GGML_VLA_Q8=0 GGML_RVV_DET=0); KER=(GGML_VLA_Q8=force GGML_RVV_DET=0); PAT=(GGML_VLA_Q8=force GGML_RVV_SEQK=1)
echo "--- Test K: tg8 at depth 0 vs 24, 1 thread, FA0"
state
lb off    "${OFF[@]}" -- -p 0 -n 8 -d 0,24 -t 1 -fa 0 -r 2
lb paths  "${PAT[@]}" -- -p 0 -n 8 -d 0,24 -t 1 -fa 0 -r 2
lb kernel "${KER[@]}" -- -p 0 -n 8 -d 0,24 -t 1 -fa 0 -r 2
state
echo "--- Test D: tg8, long tg64, tg8 again (off, 1 thread, FA0)"
state; lb off-1st "${OFF[@]}" -- -p 0 -n 8  -t 1 -fa 0 -r 1
state; lb off-64  "${OFF[@]}" -- -p 0 -n 64 -t 1 -fa 0 -r 1
state; lb off-2nd "${OFF[@]}" -- -p 0 -n 8  -t 1 -fa 0 -r 1
state
echo "results: $out"
