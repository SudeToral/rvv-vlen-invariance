#!/usr/bin/env bash
# Diagnostic 4 (2026-11-20). Key fact from diag2/3: 'kernel' (our Q8_0 matmul + UPSTREAM attention) never slows down, while
# 'off' (upstream Q8_0 matmul + upstream attention) drops 3.3x once KV is long enough => the slow part is tied to the
# upstream weight-matmul path, whose arithmetic does not depend on KV length.
#  H7 (layout/cache aliasing): KV length changes the compute-buffer layout; at some layouts upstream's GEMV conflicts in
#      X60's caches. Prediction: speed vs depth is NOT monotonic (fast/slow islands), or a step at a padding boundary.
#  Part P: find ANY real perf binary (the /usr/bin/perf wrapper refuses kernel 6.6.87) and profile fast vs slow runs.
# Usage (compute node, bundle dir):  ./diag4.sh TAG
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
m=$here/qwen2.5-0.5b-instruct-q8_0.gguf
out=$here/out/diag4-$(date -u +%Y%m%dT%H%M%SZ)-$(hostname -s)${1:+-$1}
mkdir -p "$out"
exec > >(tee "$out/diag4.txt") 2>&1
export OMP_PROC_BIND=close OMP_PLACES=cores
echo "host $(hostname); cpu $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-)"
OFF=(GGML_VLA_Q8=0 GGML_RVV_DET=0); KER=(GGML_VLA_Q8=force GGML_RVV_DET=0)

echo "--- Part P: perf binaries"
P=""
for p in /usr/lib/linux-tools/*/perf /usr/lib/linux-tools-*/perf /usr/libexec/perf* $(command -v perf); do
  [ -x "$p" ] || continue
  r=$("$p" stat -e cycles,instructions true 2>&1 | grep -E "cycles|instructions|not supported|WARNING" | head -3 | tr '\n' ' ')
  echo "  $p -> $r"
  if [ -z "$P" ] && "$p" stat -e task-clock true >/dev/null 2>&1; then P=$p; fi
done
echo "  using: ${P:-none}"
if [ -n "$P" ]; then
  for d in 0 24; do
    echo "--- perf record: off, tg8 at depth $d, 1 thread, FA0"
    taskset -c 4 env "${OFF[@]}" OMP_PROC_BIND=false "$P" record -F 499 -g -o "$out/perf-d$d.data" \
      "$here/llama-bench" -m "$m" -ub 128 -p 0 -n 8 -d $d -t 1 -fa 0 -r 1 -o csv >/dev/null 2>"$out/perf-d$d.err"
    "$P" report -i "$out/perf-d$d.data" --stdio --no-children --sort symbol 2>/dev/null | grep -v '^#' | grep '%' | head -15
  done
fi

echo "--- H7: decode speed vs depth (tg4 after filling depth d), 1 thread, FA0"
D=0,4,8,12,16,20,24,28,32,40,48,64,96,128
echo "off:";    env "${OFF[@]}" "$here/llama-bench" -m "$m" -ub 128 -p 0 -n 4 -d $D -t 1 -fa 0 -r 1 -o csv 2>/dev/null | awk -F, 'NR>1{gsub(/"/,""); printf "  d=%-4s tok/s=%s\n", $37, $(NF-1)}'
echo "kernel:"; env "${KER[@]}" "$here/llama-bench" -m "$m" -ub 128 -p 0 -n 4 -d $D -t 1 -fa 0 -r 1 -o csv 2>/dev/null | awk -F, 'NR>1{gsub(/"/,""); printf "  d=%-4s tok/s=%s\n", $37, $(NF-1)}'
echo "results: $out"
