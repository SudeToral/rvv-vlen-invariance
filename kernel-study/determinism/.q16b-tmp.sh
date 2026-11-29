#!/usr/bin/env bash
# q16b (2026-11-13, replaces the rest of q16 after the user chose plan B: ~5-6 h instead of 12-15 h).
# Llama-3.2-1B Q8_0 cost, VLEN 1024, t1, kcount. Drops the 7620-byte prompt. Decode is measured on the 1780-byte prompt:
# per-token decode = (dec1780 N_GEN 128 - pre1780 N_GEN 8) / 120, at ~506-token context (Qwen: ~2015).
# Keeps 2 cells running where possible (VM 5.9 GB: 2 Llama cells fit, 3 do not). temporary
set -u
cd /Users/sudetoral/Projects/riscv-study/kernel-study
src=$PWD/workspace/llama-vla-seqk b=~/build/vla-int-abl
m=workspace/models/llama-3.2-1b-instruct/Llama-3.2-1B-Instruct-Q8_0.gguf
export BUILD=$b FORK=$src PROMPT_SRC=$PWD/workspace/llama-upstream/docs/build.md N_CTX=4096 LOGITS=last
old=results/determinism-cost/20261113T025754Z-lab-pre1780-fa0-seqkonly/summary.txt
# round 1: next to the still-running q16 seqk-only pre1780-fa0 cell
GGML_RVV_SEQK=1 N_GEN=8 FA=1 PROMPT_BYTES=1780 PAR=1 TAG=lab-pre1780-fa1-seqkonly CELLS="1024:force:0" determinism/.cost-seqk-tmp.sh $m
until grep -q "logits sha256" $old 2>/dev/null; do sleep 60; done
echo ROUND1-DONE
# round 2: prefill FA1 off + contract
N_GEN=8 FA=1 PROMPT_BYTES=1780 PAR=2 TAG=lab-pre1780-fa1 CELLS="1024:force:0 1024:force:1" determinism/.cost-seqk-tmp.sh $m
# round 3: decode FA1 off + contract
N_GEN=128 FA=1 PROMPT_BYTES=1780 PAR=2 TAG=lab-dec1780-fa1 CELLS="1024:force:0 1024:force:1" determinism/.cost-seqk-tmp.sh $m
echo TIER1-DONE
# optional (may be stopped): decode paths only
GGML_RVV_SEQK=1 N_GEN=128 FA=1 PROMPT_BYTES=1780 PAR=1 TAG=lab-dec1780-fa1-seqkonly CELLS="1024:force:0" determinism/.cost-seqk-tmp.sh $m
echo ALL-DONE
