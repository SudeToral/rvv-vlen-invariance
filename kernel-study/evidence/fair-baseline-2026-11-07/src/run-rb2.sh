#!/usr/bin/env bash
# Fair-baseline completion (2026-11-07, user approved): vec_dot row block (VECDOT_RB) x token chunk on the remaining
# Llama-3.2-1B and the dev shapes, pp512, small grid chosen from run-rb.sh (k <= 2048: rb 2/4, tc 64-256; large k:
# rb 1/2, tc 24-40), plus a finer tc check on 2048x8192. K1 16-way + 512-way, LRU, seeds 1-3. Run in the VM.
set -euo pipefail
cd "$(dirname "$0")"
H=""; for n in "k1c16:16" "k1c512:512"; do for s in 1 2 3; do H+="${H:+,}${n%%:*}:32:4:512:${n##*:}@$s"; done; done
A=()
add() { A+=("vecdott-tc$1-rb$2-$3-$4-512|VECDOT_TC=$1 VECDOT_RB=$2|vecdott $3 $4 512 0x19b4a73d 4 32 128"); }
for s in "512 2048" "1536 1536" "256 1536" "896 896" "128 896" "4864 896"; do
  for rb in 2 4; do for tc in 64 128 256; do add $tc $rb $s; done; done; done
for s in "8192 2048" "8960 1536"; do for rb in 2 4; do for tc in 128 256; do add $tc $rb $s; done; done; done
for s in "1536 8960" "896 4864"; do for rb in 1 2; do for tc in 24 32 40; do add $tc $rb $s; done; done; done
for tc in 24 40 64; do add $tc 1 2048 8192; done
HS="$H" bash ./run-repl.sh "${A[@]}"
