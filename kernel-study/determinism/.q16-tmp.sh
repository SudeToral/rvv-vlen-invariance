#!/usr/bin/env bash
# Jury addition 3 (2026-11-12): cost on a second model, Llama-3.2-1B Q8_0, same design as q11/q12 for Qwen:
# off (DET0) / paths only (GGML_RVV_SEQK=1) / contract (DET1), same build ~/build/vla-int-abl, VLEN 1024, t1, kcount.
# Same prompt bytes as Qwen (1780 / 7620 of docs/build.md); Llama's tokenizer gives its own token counts (read from
# tokens.txt). Waits for q15; PAR 2 (a Llama cell is ~1.5-2 GB; VM 5.9 GB). temporary
set -u
until grep -q ALL-DONE /tmp/q15.log; do sleep 60; done
cd /Users/sudetoral/Projects/riscv-study/kernel-study
src=$PWD/workspace/llama-vla-seqk b=~/build/vla-int-abl
m=workspace/models/llama-3.2-1b-instruct/Llama-3.2-1B-Instruct-Q8_0.gguf
export BUILD=$b FORK=$src PROMPT_SRC=$PWD/workspace/llama-upstream/docs/build.md N_CTX=4096 LOGITS=last
# PRIORITY ORDER. Qwen's full set took ~14 h; Llama-1B has ~2.5x the weights, so the full set would take >30 h.
# Tier 1 (the paper claim "rules ~free" on a 2nd model + the FA-on decode price): fixed, prefill 1780 B FA0/FA1,
# decode FA1. Tier 2 (only if time allows; may be stopped): prefill 7620 B, decode FA0.
pair() {  # TAG N_GEN FA PROMPT_BYTES: off+contract (PAR 2), then paths only
  N_GEN=$2 FA=$3 PROMPT_BYTES=$4 PAR=2 TAG=$1 CELLS="1024:force:0 1024:force:1" determinism/.cost-seqk-tmp.sh $m
  [ "$4" = 16 ] || GGML_RVV_SEQK=1 N_GEN=$2 FA=$3 PROMPT_BYTES=$4 PAR=1 TAG=$1-seqkonly CELLS="1024:force:0" determinism/.cost-seqk-tmp.sh $m
}
for g in 1 8; do for fa in 0 1; do pair lab-fixed-g$g-fa$fa $g $fa 16; done; done
pair lab-pre1780-fa0 8 0 1780
pair lab-pre1780-fa1 8 1 1780
pair lab-pre7620-fa1-g8ref 8 1 7620   # decode reference (prompt-only part of the decode-heavy run)
pair lab-dec-fa1 128 1 7620
echo TIER1-DONE
pair lab-pre7620-fa0 8 0 7620
pair lab-dec-fa0 128 0 7620
echo ALL-DONE
