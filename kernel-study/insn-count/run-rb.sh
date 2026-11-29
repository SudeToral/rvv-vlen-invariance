#!/usr/bin/env bash
# Review question 2 (2026-11-07): vec_dot with fewer rows per block (VECDOT_RB) and a matching token chunk.
# Predictions JOURNAL 2026-11-07. Same pipeline as run-repl.sh (LRU, K1 16-way + 512-way, seeds 1-3). Run in the VM
# after insn-count/build.sh rv64-default.
set -euo pipefail
cd "$(dirname "$0")"
H=""; for n in "k1c16:16" "k1c512:512"; do for s in 1 2 3; do H+="${H:+,}${n%%:*}:32:4:512:${n##*:}@$s"; done; done
A=("vecdott-tc128-rb16-2048-2048-512|VECDOT_TC=128 VECDOT_RB=16|vecdott 2048 2048 512 0x19b4a73d 4 32 128")
for rb in 1 2 4 8; do for tc in 16 32 48; do
  A+=("vecdott-tc$tc-rb$rb-2048-8192-512|VECDOT_TC=$tc VECDOT_RB=$rb|vecdott 2048 8192 512 0x19b4a73d 4 32 128"); done; done
for rb in 1 2 4; do for tc in 32 48; do
  A+=("vecdott-tc$tc-rb$rb-2048-8192-128|VECDOT_TC=$tc VECDOT_RB=$rb|vecdott 2048 8192 128 0x19b4a73d 4 32 128"); done; done
for rb in 1 2 4 8; do for tc in 32 128 512; do
  A+=("vecdott-tc$tc-rb$rb-2048-2048-512|VECDOT_TC=$tc VECDOT_RB=$rb|vecdott 2048 2048 512 0x19b4a73d 4 32 128"); done; done
HS="$H" bash ./run-repl.sh "${A[@]}"
