#!/usr/bin/env bash
# Held-out shapes (Qwen2.5-1.5B, never used for design; predictions JOURNAL 2026-11-06 ~18:00), 4t shared caches.
# Pass A: K1 16-way + 512-way (3 seeds each); pass B: K1 8-way + SG2044 (3 seeds each); mtsim takes <= 8 hierarchies.
# Rule 2 is frozen as pre-registered (vla_q8.c token rule 2). Run in the VM after insn-count/build.sh rv64-default.
set -euo pipefail
cd "$(dirname "$0")/.."
export SHAPES="1536 1536;256 1536;8960 1536;1536 8960" TOKENS="128 512" KERNS="vecdott vlar vlav"
H=""; for n in "k1c16:16" "k1c512:512"; do for s in 1 2 3; do H+="${H:+,}${n%%:*}:32:4:512:${n##*:}@$s"; done; done
HK1="$H" HSG="" ONLY='^(vecdot-|vecdott-tc|vecdott-k1|vlar-k1|vlav-k1)' bash insn-count/run-mt.sh
HK1="k1c:32:4:512:8@1,k1c:32:4:512:8@2,k1c:32:4:512:8@3" bash insn-count/run-mt.sh
