#!/usr/bin/env bash
# C-4 (2026-11-13): model-level cells under the LEGAL random tree (and the wide-precision mode). Run inside the VM:
#   nohup bash conformance/q-model-legal.sh > /tmp/qc4.log 2>&1 &
# Qwen2.5-0.5B Q8_0, 152-token prompt + 8 tokens, 1 thread, FA0. DET0 mode 0 = upstream dispatch; DET1 force = contract.
set -u
cd /Users/sudetoral/Projects/riscv-study/kernel-study
export BUILD=~/build/vla-int-abl FORK=$PWD/workspace/llama-vla-seqk N_GEN=8 PAR=3 FA=0
m=workspace/models/qwen2.5-0.5b-instruct/qwen2.5-0.5b-instruct-q8_0.gguf
up="256:1:0:128:1:0:0 1024:1:0:128:1:0:0"
env RVV_FUZZ_SEED=1 RVV_FUZZ_LEGAL=1 TAG=legal-s1 CELLS="$up 1024:1:force:128:1:0:1" conformance/run-model-fz.sh $m
env RVV_FUZZ_SEED=2 RVV_FUZZ_LEGAL=1 TAG=legal-s2 CELLS="$up" conformance/run-model-fz.sh $m
env RVV_FUZZ_SEED=3 RVV_FUZZ_LEGAL=1 TAG=legal-s3 CELLS="$up" conformance/run-model-fz.sh $m
env RVV_FUZZ_SEED=1 RVV_FUZZ_LEGAL=1 TAG=legal-s1-repeat CELLS="256:1:0:128:1:0:0" conformance/run-model-fz.sh $m &
env RVV_FUZZ_WIDE=1 TAG=wide CELLS="256:1:0:128:1:0:0 1024:1:force:128:1:0:1" conformance/run-model-fz.sh $m
wait
echo ALL-DONE
