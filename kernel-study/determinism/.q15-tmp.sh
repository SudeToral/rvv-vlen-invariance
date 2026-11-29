#!/usr/bin/env bash
# (d) Legal-implementation fuzzing (2026-11-12): the contract under other legal RVV implementations (qemu-fuzz, see
# qemu-fuzz-patch.py): vl = ceil(AVL/2) (RVV_FUZZ_VL), random reduction trees (RVV_FUZZ_SEED), tail/mask-agnostic
# elements all ones (EXTRA_CPU), and all combined. Qwen2.5-0.5B Q8_0, 152-token prompt + 8 tokens, 1 thread (so the
# per-thread random tree is reproducible). DET1 = ours, contract; DET0 = upstream dispatch (mode 0) controls; temporary
set -u
until grep -q ALL-DONE /tmp/q14.log; do sleep 60; done  # VM CPUs are busy with q14 until then
cd /Users/sudetoral/Projects/riscv-study/kernel-study
export BUILD=~/build/vla-int-abl FORK=$PWD/workspace/llama-vla-seqk N_GEN=8 PAR=4 QEMU=~/src/qemu-fuzz/build/qemu-riscv64
m=workspace/models/qwen2.5-0.5b-instruct/qwen2.5-0.5b-instruct-q8_0.gguf
c0="128:1:force:128:1:0:1 1024:1:force:128:1:0:1 256:1:0:128:1:0:1 1024:1:0:128:1:0:0 256:1:0:128:1:0:0"
c1="128:1:force:128:1:0:1 1024:1:force:128:1:0:1 1024:1:0:128:1:0:0"
tama="rvv_ta_all_1s=true,rvv_ma_all_1s=true"
run() {  # TAG, then env assignments
  local tag=$1; shift
  env "$@" FA=0 TAG=fz-$tag-fa0 CELLS="$c0" determinism/run-fz.sh $m
  env "$@" FA=1 TAG=fz-$tag-fa1 CELLS="$c1" determinism/run-fz.sh $m
}
run base
run vl RVV_FUZZ_VL=1
run s1 RVV_FUZZ_SEED=1
run s2 RVV_FUZZ_SEED=2
run s3 RVV_FUZZ_SEED=3
run tama EXTRA_CPU=$tama
run all RVV_FUZZ_VL=1 RVV_FUZZ_SEED=1 EXTRA_CPU=$tama
echo ALL-DONE
