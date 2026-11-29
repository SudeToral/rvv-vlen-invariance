#!/usr/bin/env bash
# Review follow-ups (2026-11-11): wait for q10; build ~/build/vla-int-abl (adds GGML_RVV_SEQK speed-only flag);
# check DET1 bits unchanged; fixed cost on this build; decode-heavy cost (N_GEN 128); speed-only ablation; temporary
set -u
# runs next to q6b's two long 4042 cells (memory: 2 + 2 cells fit, build at -j2 as for detfa)
until grep -q ALL-DONE /tmp/q10.log; do sleep 60; done
cd /Users/sudetoral/Projects/riscv-study/kernel-study
src=$PWD/workspace/llama-vla-seqk b=~/build/vla-int-abl
cmake -S $src -B $b -DCMAKE_TOOLCHAIN_FILE=$PWD/cross/riscv64-gcc14.cmake -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_RVV=ON -DGGML_RV_ZFH=ON -DGGML_RV_ZVFH=ON -DGGML_RV_ZICBOP=ON \
  -DGGML_RV_ZIHINTPAUSE=ON -DGGML_VLA_Q8_DIR=$PWD/vla-kernel -DGGML_OPENMP=ON -DLLAMA_CURL=OFF > $b.configure.log 2>&1 || { echo "configure failed"; exit 1; }
cmake --build $b -j2 --target llama ggml ggml-cpu ggml-base > $b.build.log 2>&1 || { echo "build failed"; exit 1; }
determinism/build.sh $b || { echo "logit-dump build failed"; exit 1; }
echo "BUILD-DONE $(date)"
m=workspace/models/qwen2.5-0.5b-instruct/qwen2.5-0.5b-instruct-q8_0.gguf
# bits unchanged by the flag plumbing: expect 34a04862 (FA0) and cc37083c (FA1)
BUILD=$b FORK=$src N_GEN=8 PAR=2 TAG=abl-bits CELLS="1024:1:force:128:4:0:1" determinism/run.sh $m
BUILD=$b FORK=$src N_GEN=8 FA=1 PAR=2 TAG=abl-bits-fa CELLS="1024:1:force:128:4:0:1" determinism/run.sh $m
export BUILD=$b FORK=$src PROMPT_SRC=$PWD/workspace/llama-upstream/docs/build.md N_CTX=4096 LOGITS=last
# fixed cost on this build (16-byte prompt, N_GEN 1 and 8)
for g in 1 8; do for fa in 0 1; do
  N_GEN=$g FA=$fa PROMPT_BYTES=16 PAR=2 TAG=abl-fixed-g$g-fa$fa CELLS="1024:force:0 1024:force:1" determinism/.cost-seqk-tmp.sh $m
done; done
# decode-heavy: 2015 tokens, N_GEN 128, VLEN 1024
for fa in 1 0; do
  N_GEN=128 FA=$fa PROMPT_BYTES=7620 PAR=2 TAG=abl-dec-fa$fa CELLS="1024:force:0 1024:force:1" determinism/.cost-seqk-tmp.sh $m
  GGML_RVV_SEQK=1 N_GEN=128 FA=$fa PROMPT_BYTES=7620 PAR=1 TAG=abl-dec-fa$fa-seqkonly CELLS="1024:force:0" determinism/.cost-seqk-tmp.sh $m
done
# speed-only ablation, prefill (N_GEN 8): seq-k / always-tiled FA without the reduction rules
for fa in 0 1; do
  GGML_RVV_SEQK=1 N_GEN=8 FA=$fa PROMPT_BYTES=1780 PAR=1 TAG=abl-pre505-fa$fa-seqkonly CELLS="1024:force:0" determinism/.cost-seqk-tmp.sh $m
  GGML_RVV_SEQK=1 N_GEN=8 FA=$fa PROMPT_BYTES=7620 PAR=1 TAG=abl-pre2015-fa$fa-seqkonly CELLS="1024:force:0" determinism/.cost-seqk-tmp.sh $m
done
echo ALL-DONE
