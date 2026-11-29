#!/usr/bin/env bash
# Diagnostic 2 (2026-11-20), see JOURNAL. Tests two hypotheses for the X60 1-thread anomaly; run on X60 AND X100 (control).
#  H5: upstream repack GEMM forces ONE row chunk when nth==1 (repack.cpp: "if (nth == 1 || ...) nchunk0 = nth"), so at
#      1 thread the weights stream from DRAM for every column tile; at nth>=2 the 4*nth chunks fit in L2.
#      Prediction if true: on X60, pp t2/t1 >> 2 (superlinear already at 2 threads); on X100 about 2.
#  H6: the non-FA attention path (F16 KQ/KQV) gets slower per token as the KV cache grows, at 1 thread on X60.
#      Prediction if true: tok/s for tg32 << tg8 with FA0 (off and paths), not with FA1 and not for 'kernel'.
# Usage (compute node, bundle dir):  ./diag2.sh TAG
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
m=$here/qwen2.5-0.5b-instruct-q8_0.gguf
out=$here/out/diag2-$(date -u +%Y%m%dT%H%M%SZ)-$(hostname -s)${1:+-$1}
mkdir -p "$out"
exec > >(tee "$out/diag2.txt") 2>&1
export OMP_PROC_BIND=close OMP_PLACES=cores
echo "host $(hostname); cpu $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-)"
lb() {  # label envs... -- llama-bench args...
  local label=$1; shift
  local e=(); while [ "$1" != "--" ]; do e+=("$1"); shift; done; shift
  env "${e[@]}" "$here/llama-bench" -m "$m" -ub 128 -r 2 -o csv "$@" 2>/dev/null \
    | awk -F, -v L="$label" 'NR>1{gsub(/"/,""); printf "%-9s t=%s fa=%s pp=%s tg=%s  tok/s=%s\n", L, $12, $23, $35, $36, $(NF-1)}'
}
echo "--- H5: upstream prompt, threads 1,2,4"
lb off GGML_VLA_Q8=0 GGML_RVV_DET=0 -- -p 64 -n 0 -t 1,2,4 -fa 0
lb kernel GGML_VLA_Q8=force GGML_RVV_DET=0 -- -p 64 -n 0 -t 1,2,4 -fa 0
echo "--- H6: decode vs KV length, 1 thread"
for c in off kernel paths; do
  case $c in off) e=(GGML_VLA_Q8=0 GGML_RVV_DET=0);; kernel) e=(GGML_VLA_Q8=force GGML_RVV_DET=0);; paths) e=(GGML_VLA_Q8=force GGML_RVV_SEQK=1);; esac
  lb $c "${e[@]}" -- -p 0 -n 8,32 -t 1 -fa 0,1
done
echo "results: $out"
