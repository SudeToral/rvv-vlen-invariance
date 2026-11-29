#!/usr/bin/env bash
# W1 context sweep queue (2026-11-10), run inside the VM; temporary, not part of the toolchain
set -u
cd /Users/sudetoral/Projects/riscv-study/kernel-study
m=workspace/models/qwen2.5-0.5b-instruct/qwen2.5-0.5b-instruct-q8_0.gguf
export PROMPT_SRC=$PWD/workspace/llama-upstream/docs/build.md N_CTX=4096 LOGITS=last
PROMPT_BYTES=16 N_GEN=1 PAR=3 TAG=w1-fixed CELLS="1024:force:0 1024:force:1 128:force:0" determinism/cost.sh $m
PROMPT_BYTES=1780 N_GEN=8 PAR=2 TAG=w1-ctx505 CELLS="1024:force:0 1024:force:1" determinism/cost.sh $m
PROMPT_BYTES=7620 N_GEN=8 PAR=2 TAG=w1-ctx2015 CELLS="1024:force:0 1024:force:1" determinism/cost.sh $m
PROMPT_BYTES=15950 N_GEN=8 PAR=5 TAG=w1-ctx4042 CELLS="1024:force:0 1024:force:1 128:force:0 128:force:1 1024:0:1" determinism/cost.sh $m
echo ALL-DONE
