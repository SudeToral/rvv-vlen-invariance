#!/usr/bin/env bash
# Jury v6 follow-up (2026-11-13): contract (DET1 force) cells under the LEGAL random tree for seeds 2 and 3,
# completing the 3-seed legal row of tab:val for the contract. Same setup as q-model-legal.sh (C-4).
#   nohup bash conformance/q-model-legal-det1.sh > /tmp/qc5.log 2>&1 &
set -u
cd /Users/sudetoral/Projects/riscv-study/kernel-study
export BUILD=~/build/vla-int-abl FORK=$PWD/workspace/llama-vla-seqk N_GEN=8 PAR=2 FA=0
m=workspace/models/qwen2.5-0.5b-instruct/qwen2.5-0.5b-instruct-q8_0.gguf
env RVV_FUZZ_SEED=2 RVV_FUZZ_LEGAL=1 TAG=legal-s2-det1 CELLS="1024:1:force:128:1:0:1" conformance/run-model-fz.sh $m &
env RVV_FUZZ_SEED=3 RVV_FUZZ_LEGAL=1 TAG=legal-s3-det1 CELLS="1024:1:force:128:1:0:1" conformance/run-model-fz.sh $m &
wait
echo ALL-DONE
