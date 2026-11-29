#!/usr/bin/env bash
# W1b flash-attention cost sweep queue (2026-11-10), inside the VM; waits for .q5-tmp.sh; temporary
set -u
cd /Users/sudetoral/Projects/riscv-study/kernel-study
m=workspace/models/qwen2.5-0.5b-instruct/qwen2.5-0.5b-instruct-q8_0.gguf
export PROMPT_SRC=$PWD/workspace/llama-upstream/docs/build.md N_CTX=4096 LOGITS=last FA=1 N_GEN=8
PROMPT_BYTES=1780 PAR=2 TAG=w1fa-ctx505 CELLS="1024:force:0 1024:force:1" determinism/cost.sh $m
PROMPT_BYTES=7620 PAR=2 TAG=w1fa-ctx2015 CELLS="1024:force:0 1024:force:1" determinism/cost.sh $m
PROMPT_BYTES=15950 PAR=4 TAG=w1fa-ctx4042 CELLS="1024:force:0 1024:force:1 128:force:0 128:force:1" determinism/cost.sh $m
echo ALL-DONE
