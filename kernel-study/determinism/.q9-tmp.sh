#!/usr/bin/env bash
# det-FA (2026-11-11): wait for q8b, build ~/build/vla-int-detfa from workspace/llama-vla-seqk (ops.cpp det_tiled
# change), validate FA=1 invariance (PAR 2), then FA=1 cost at 505 / 2015 tokens (PAR 1, memory); temporary
set -u
until grep -q ALL-DONE /tmp/q8b.log; do sleep 60; done
cd /Users/sudetoral/Projects/riscv-study/kernel-study
src=$PWD/workspace/llama-vla-seqk b=~/build/vla-int-detfa
cmake -S $src -B $b -DCMAKE_TOOLCHAIN_FILE=$PWD/cross/riscv64-gcc14.cmake -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_RVV=ON -DGGML_RV_ZFH=ON -DGGML_RV_ZVFH=ON -DGGML_RV_ZICBOP=ON \
  -DGGML_RV_ZIHINTPAUSE=ON -DGGML_VLA_Q8_DIR=$PWD/vla-kernel -DGGML_OPENMP=ON -DLLAMA_CURL=OFF > $b.configure.log 2>&1 || { echo "configure failed"; exit 1; }
cmake --build $b -j2 --target llama ggml ggml-cpu ggml-base > $b.build.log 2>&1 || { echo "build failed"; exit 1; }
determinism/build.sh $b || { echo "logit-dump build failed"; exit 1; }
echo "BUILD-DONE $(date)"
m=workspace/models/qwen2.5-0.5b-instruct/qwen2.5-0.5b-instruct-q8_0.gguf
BUILD=$b FORK=$src N_GEN=8 FA=1 PAR=2 TAG=detfa-val CELLS="1024:1:force:128:4:0:1 128:1:force:128:4:0:1 256:1:0:128:4:0:1 128:1:force:1:4:0:1 1024:1:force:7:1:0:1 128:1:0:128:4:0:0" determinism/run.sh $m
export BUILD=$b FORK=$src PROMPT_SRC=$PWD/workspace/llama-upstream/docs/build.md N_CTX=4096 LOGITS=last FA=1 N_GEN=8
PROMPT_BYTES=1780 PAR=1 TAG=w1dfa-ctx505 CELLS="1024:force:0 1024:force:1" determinism/.cost-seqk-tmp.sh $m
PROMPT_BYTES=7620 PAR=1 TAG=w1dfa-ctx2015 CELLS="1024:force:1" determinism/.cost-seqk-tmp.sh $m
echo ALL-DONE
