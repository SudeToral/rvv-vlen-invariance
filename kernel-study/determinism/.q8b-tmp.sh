#!/usr/bin/env bash
# Re-run of the two Llama seq-k cells OOM-killed in .q8-tmp.sh (2026-11-11); PAR 1 so it fits next to q6b; temporary
set -u
cd /Users/sudetoral/Projects/riscv-study/kernel-study
export BUILD=~/build/vla-int-seqk FORK=$PWD/workspace/llama-vla-seqk N_GEN=8 PAR=1
ml=workspace/models/llama-3.2-1b-instruct/Llama-3.2-1B-Instruct-Q8_0.gguf
TAG=sk-llama8-rerun CELLS="1024:1:force:128:4:0:1 128:1:force:128:4:0:1" determinism/run.sh $ml
echo ALL-DONE
