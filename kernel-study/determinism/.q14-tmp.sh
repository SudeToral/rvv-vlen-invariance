#!/usr/bin/env bash
# Jury addition 2 (2026-11-12): text divergence over 10 prompts x 64 greedy tokens, Qwen2.5-0.5B Q8_0, FA off.
# Upstream dispatch without the contract (mode 0, DET0) at VLEN 128/256/512/1024 vs the contract (ours, DET1) at 128/1024.
# One result dir per prompt (TAG pr-<doc>); temporary
set -u
cd /Users/sudetoral/Projects/riscv-study/kernel-study
export BUILD=~/build/vla-int-abl FORK=$PWD/workspace/llama-vla-seqk N_GEN=64 PAR=4
m=workspace/models/qwen2.5-0.5b-instruct/qwen2.5-0.5b-instruct-q8_0.gguf
for d in android autoparser build-s390x docker function-calling multi-gpu multimodal ops preset speculative; do
  PROMPT_SRC=$PWD/workspace/llama-upstream/docs/$d.md TAG=pr-$d \
    CELLS="128:1:0:128:4:0:0 256:1:0:128:4:0:0 512:1:0:128:4:0:0 1024:1:0:128:4:0:0 128:1:force:128:4:0:1 1024:1:force:128:4:0:1" \
    determinism/run.sh $m
done
echo ALL-DONE
