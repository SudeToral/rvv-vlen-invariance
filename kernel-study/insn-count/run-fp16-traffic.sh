#!/usr/bin/env bash
# FP16-scale variant (2026-11-08, predictions FH6): 4-thread memory traffic of the FP16-scale kernels (vlaxh, q4ih) vs the
# FP32-scale ones (vlax, q4i), pp512 and decode (1 token), plus upstream vec_dot (Q8_0, Q4_0) for decode. Same setup as
# run-q4-traffic.sh (M5): K1 cluster 4 x L1 32K/4w + shared L2 512K/16w, LRU, seeds 1-3, run-repl.sh pipeline.
# Run in the VM after insn-count/build.sh rv64-default. Table: python3 insn-count/fp16_traffic_table.py results/repl/<UTC>
set -euo pipefail
cd "$(dirname "$0")/.."
S="sym=vla_gemm_q8_0_q8_0_blocked,sym=vla_slices_m4,sym=vla_gemv_q8_0_q8_0_blocked,sym=ggml_vec_dot_q8_0_q8_0"
S+=",sym=vla_gemm_q4_0_q8_0_blocked,sym=vla_q4_slices16_m2,sym=vla_q4_slices16_m4,sym=vla_gemv_q4_0_q8_0_blocked"
S+=",sym=vla_gemm_q8_0_q8_0_blocked_h,sym=vla_slices_m4_h,sym=vla_gemv_q8_0_q8_0_blocked_h"
S+=",sym=vla_gemm_q4_0_q8_0_blocked_h,sym=vla_q4_slices16_m2_h,sym=vla_q4_slices16_m4_h,sym=vla_gemv_q4_0_q8_0_blocked_h"
S+=",sym=ggml_vec_dot_q4_0_q8_0,sym=vecdot_store"
cases=()
for tokens in ${TOKENS:-1 512}; do
  for shape in "896 896" "896 4864" "2048 2048" "2048 8192"; do
    set -- $shape
    kns="vlax vlaxh q4i q4ih"
    [ "$tokens" = 1 ] && kns+=" vecdot q4vd"
    for kn in $kns; do
      cases+=("$kn-k1-$1-$2-$tokens||$kn $1 $2 $tokens 0x19b4a73d 4 32 128")
    done
  done
done
SYMS=$S HS="k1c16:32:4:512:16@1,k1c16:32:4:512:16@2,k1c16:32:4:512:16@3" bash insn-count/run-repl.sh "${cases[@]}"
