#!/usr/bin/env bash
# det-FA cost at 4042 tokens (2026-11-11), VLEN 1024 and 128, DET1; PAR 2 next to q6b's last two cells; temporary
set -u
cd /Users/sudetoral/Projects/riscv-study/kernel-study
m=workspace/models/qwen2.5-0.5b-instruct/qwen2.5-0.5b-instruct-q8_0.gguf
export BUILD=~/build/vla-int-detfa FORK=$PWD/workspace/llama-vla-seqk PROMPT_SRC=$PWD/workspace/llama-upstream/docs/build.md N_CTX=4096 LOGITS=last FA=1 N_GEN=8
PROMPT_BYTES=15950 PAR=2 TAG=w1dfa-ctx4042 CELLS="1024:force:1 128:force:1" determinism/.cost-seqk-tmp.sh $m
echo ALL-DONE
