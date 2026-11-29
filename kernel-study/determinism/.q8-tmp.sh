#!/usr/bin/env bash
# Invariance matrix on the seq-k build (2026-11-11), inside the VM; temporary. Runs alongside .q6b-tmp.sh (PAR 3).
set -u
cd /Users/sudetoral/Projects/riscv-study/kernel-study
export BUILD=~/build/vla-int-seqk FORK=$PWD/workspace/llama-vla-seqk N_GEN=8 PAR=3
mq=workspace/models/qwen2.5-0.5b-instruct/qwen2.5-0.5b-instruct-q8_0.gguf
m4=workspace/models/qwen2.5-0.5b-instruct/qwen2.5-0.5b-instruct-q4_0.gguf
ml=workspace/models/llama-3.2-1b-instruct/Llama-3.2-1B-Instruct-Q8_0.gguf
TAG=sk-qwen8-a CELLS="256:1:force:128:4:0:1 1024:1:0:128:4:0:1 512:1:0:128:4:0:1" determinism/run.sh $mq
QEMU=~/src/qemu-tree/build/qemu-riscv64 TAG=sk-qwen8-tree CELLS="128:1:force:128:4:0:1 1024:1:force:128:4:0:1" determinism/run.sh $mq
FA=1 TAG=sk-qwen8-fa CELLS="128:1:force:128:4:0:1 1024:1:force:128:4:0:1 128:1:force:1:4:0:1" determinism/run.sh $mq
TAG=sk-qwen4 CELLS="128:1:force:128:4:0:1 1024:1:force:128:4:0:1 256:1:0:128:4:0:1 128:1:force:1:4:0:1" determinism/run.sh $m4
TAG=sk-llama8 CELLS="128:1:force:128:4:0:1 1024:1:force:128:4:0:1 256:1:0:128:4:0:1 128:1:force:1:4:0:1" determinism/run.sh $ml
echo ALL-DONE
