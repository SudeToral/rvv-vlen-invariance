#!/usr/bin/env bash
# Jury action (b), 2026-11-12: fill the invariance matrix with the det-FA contract (build ~/build/vla-int-abl, DET1 bits
# = det-FA build per R-1): FA on for Llama Q8_0 and Qwen Q4_0; tree QEMU with FA on; tree at VLEN 256/512; temporary
set -u
cd /Users/sudetoral/Projects/riscv-study/kernel-study
export BUILD=~/build/vla-int-abl FORK=$PWD/workspace/llama-vla-seqk N_GEN=8 PAR=2
mq=workspace/models/qwen2.5-0.5b-instruct/qwen2.5-0.5b-instruct-q8_0.gguf
m4=workspace/models/qwen2.5-0.5b-instruct/qwen2.5-0.5b-instruct-q4_0.gguf
ml=workspace/models/llama-3.2-1b-instruct/Llama-3.2-1B-Instruct-Q8_0.gguf
tq=~/src/qemu-tree/build/qemu-riscv64
FA=1 TAG=dfa-qwen8-tree QEMU=$tq CELLS="128:1:force:128:4:0:1 1024:1:force:128:4:0:1" determinism/run.sh $mq
TAG=sk-qwen8-tree-b QEMU=$tq CELLS="256:1:force:128:4:0:1 512:1:force:128:4:0:1" determinism/run.sh $mq
FA=1 TAG=dfa-qwen4 CELLS="128:1:force:128:4:0:1 1024:1:force:128:4:0:1 256:1:0:128:4:0:1 128:1:force:1:4:0:1" determinism/run.sh $m4
FA=1 TAG=dfa-llama8 CELLS="128:1:force:128:4:0:1 1024:1:force:128:4:0:1 256:1:0:128:4:0:1 128:1:force:1:4:0:1" determinism/run.sh $ml
echo ALL-DONE
