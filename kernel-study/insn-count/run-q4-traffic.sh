#!/usr/bin/env bash
# Q4_0 4-thread memory traffic (review M5 / prediction Q4-P5, 2026-11-08): ours q4i (default Q4_0 kernel) vs our Q8_0
# vlax and upstream vec_dot q4_0 (llama.cpp chunking), K1 cluster 4 x L1 32K/4w + shared L2 512K/16w, LRU, seeds 1-3,
# pp512, same pipeline as run-repl.sh. Run in the VM after insn-count/build.sh rv64-default.
set -euo pipefail
cd "$(dirname "$0")/.."
S="sym=vla_gemm_q8_0_q8_0_blocked,sym=vla_slices_m4,sym=vla_gemv_q8_0_q8_0_blocked,sym=ggml_vec_dot_q8_0_q8_0"
S+=",sym=vla_gemm_q4_0_q8_0_blocked,sym=vla_q4_slices_m2,sym=vla_q4_slices_m4,sym=vla_q4_slices16_m2,sym=vla_q4_slices16_m4"
S+=",sym=vla_gemv_q4_0_q8_0_blocked,sym=ggml_vec_dot_q4_0_q8_0,sym=vecdot_store"
cases=()
for shape in "896 896" "896 4864" "2048 2048" "2048 8192"; do
  set -- $shape
  for kn in q4i vlax q4vd; do
    cases+=("$kn-k1-$1-$2-512||$kn $1 $2 512 0x19b4a73d 4 32 128")
  done
done
SYMS=$S HS="k1c16:32:4:512:16@1,k1c16:32:4:512:16@2,k1c16:32:4:512:16@3" bash insn-count/run-repl.sh "${cases[@]}"
