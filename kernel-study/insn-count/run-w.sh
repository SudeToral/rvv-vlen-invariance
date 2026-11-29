#!/usr/bin/env bash
# vlaw (rule 2 + private partial sums, 2026-11-06) runs; predictions JOURNAL 2026-11-06 ~21:00. Run in the VM after
# insn-count/build.sh rv64-default. Each set in two passes (mtsim takes <= 8 hierarchies):
#   pass A: K1 16-way + 512-way (3 seeds each); pass B: K1 8-way + SG2044 (3 seeds each).
#   dev: vlaw only on Qwen2.5-0.5B + Qwen2.5-1.5B shapes (baselines from earlier runs, same driver code paths);
#   held-out: Llama-3.2-1B shapes with vec_dot (upstream + token-chunk sweep), vlav and vlaw.
set -euo pipefail
cd "$(dirname "$0")/.."
H=""; for n in "k1c16:16" "k1c512:512"; do for s in 1 2 3; do H+="${H:+,}${n%%:*}:32:4:512:${n##*:}@$s"; done; done
H8="k1c:32:4:512:8@1,k1c:32:4:512:8@2,k1c:32:4:512:8@3"
run2() {  # SHAPES KERNS ONLY-pass-A ONLY-pass-B (empty = all cases)
  SHAPES="$1" KERNS="$2" HK1="$H" HSG="" ONLY="$3" bash insn-count/run-mt.sh
  SHAPES="$1" KERNS="$2" HK1="$H8" ONLY="$4" bash insn-count/run-mt.sh
}
what=${1:-all}
if [ "$what" = dev ] || [ "$what" = all ]; then
  run2 "896 896;128 896;4864 896;896 4864;1536 1536;256 1536;8960 1536;1536 8960" "vlaw" '^vlaw-k1-' '^vlaw-'
fi
if [ "$what" = heldout ] || [ "$what" = all ]; then
  run2 "2048 2048;512 2048;8192 2048;2048 8192" "vecdott vlav vlaw" '^(vecdot-|vecdott-tc|(vecdott|vlav|vlaw)-k1-)' ''
fi
