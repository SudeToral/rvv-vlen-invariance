#!/usr/bin/env bash
# rule v2 4t matrix: run 1 = K1 16/512-way + SG2044 (3 seeds each); run 2 = K1 8-way (mtsim max 8 hierarchies)
set -euo pipefail
cd /Users/sudetoral/Projects/riscv-study/kernel-study
H1=""; for n in "k1c16:16" "k1c512:512"; do for s in 1 2 3; do H1+="${H1:+,}${n%%:*}:32:4:512:${n##*:}@$s"; done; done
HK1="$H1" KERNS="vlar vlav" ONLY='^(vlar|vlav)-' bash insn-count/run-mt.sh
HK1="k1c:32:4:512:8@1,k1c:32:4:512:8@2,k1c:32:4:512:8@3" KERNS="vlar vlav" ONLY='^(vlar|vlav)-k1-' bash insn-count/run-mt.sh
