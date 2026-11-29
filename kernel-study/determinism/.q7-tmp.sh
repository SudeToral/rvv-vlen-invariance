#!/usr/bin/env bash
# W1 sweep on the seq-k build (2026-11-11), inside the VM; temporary
set -u
cd /Users/sudetoral/Projects/riscv-study/kernel-study
# runs now, in parallel with q5/q6, from a COPY of cost.sh with BUILD/FORK overrides (cost.sh itself is in use)
m=workspace/models/qwen2.5-0.5b-instruct/qwen2.5-0.5b-instruct-q8_0.gguf
export BUILD=~/build/vla-int-seqk FORK=$PWD/workspace/llama-vla-seqk
export PROMPT_SRC=$PWD/workspace/llama-upstream/docs/build.md N_CTX=4096 LOGITS=last FA=0
PROMPT_BYTES=16 N_GEN=1 PAR=2 TAG=w1s-fixed CELLS="1024:force:1 128:force:1" determinism/.cost-seqk-tmp.sh $m
PROMPT_BYTES=1780 N_GEN=8 PAR=2 TAG=w1s-ctx505 CELLS="1024:force:0 1024:force:1" determinism/.cost-seqk-tmp.sh $m
PROMPT_BYTES=7620 N_GEN=8 PAR=1 TAG=w1s-ctx2015 CELLS="1024:force:1" determinism/.cost-seqk-tmp.sh $m
PROMPT_BYTES=15950 N_GEN=8 PAR=2 TAG=w1s-ctx4042 CELLS="1024:force:1 128:force:1" determinism/.cost-seqk-tmp.sh $m
echo ALL-DONE
