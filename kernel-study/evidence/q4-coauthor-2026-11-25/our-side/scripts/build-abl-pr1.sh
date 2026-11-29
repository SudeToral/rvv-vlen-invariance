#!/usr/bin/env bash
# 2026-11-25: golden vla-int-abl configuration + PR #1 (f3eab45 vla_kern.inc) only. Run inside the VM.
set -euo pipefail
K=/Users/sudetoral/Projects/riscv-study/kernel-study
B=~/build/vla-int-abl-pr1
cmake -S $K/workspace/llama-vla-seqk -B $B -G "$(grep '^CMAKE_GENERATOR:' ~/build/vla-int-abl/CMakeCache.txt | cut -d= -f2)" \
  -DCMAKE_TOOLCHAIN_FILE=$K/cross/riscv64-gcc14.cmake -DCMAKE_BUILD_TYPE=RelWithDebInfo -DBUILD_SHARED_LIBS=OFF \
  -DGGML_NATIVE=OFF -DGGML_RVV=ON -DGGML_RV_ZFH=ON -DGGML_RV_ZVFH=ON -DGGML_RV_ZICBOP=ON -DGGML_RV_ZIHINTPAUSE=ON \
  -DGGML_RV_ZVFBFWMA=OFF -DGGML_OPENMP=ON -DGGML_CPU_REPACK=ON -DGGML_LLAMAFILE=ON -DGGML_BLAS=OFF -DLLAMA_CURL=OFF \
  -DGGML_VLA_Q8_DIR=$K/workspace/vla-kernel-pr1 > $B.configure.log 2>&1 || { mkdir -p $B; cmake -S $K/workspace/llama-vla-seqk -B $B > $B.configure.log 2>&1; }
# compare effective cache options with the golden build (only GGML_VLA_Q8_DIR may differ)
diff <(grep -E '^(GGML_|LLAMA_|CMAKE_BUILD_TYPE|BUILD_SHARED|CMAKE_TOOLCHAIN|CMAKE_C_FLAGS|CMAKE_CXX_FLAGS)' ~/build/vla-int-abl/CMakeCache.txt | sort) \
     <(grep -E '^(GGML_|LLAMA_|CMAKE_BUILD_TYPE|BUILD_SHARED|CMAKE_TOOLCHAIN|CMAKE_C_FLAGS|CMAKE_CXX_FLAGS)' $B/CMakeCache.txt | sort) > $B.cache-diff.txt || true
cmake --build $B --target llama ggml ggml-cpu ggml-base -j6 > $B.build.log 2>&1
bash $K/determinism/build.sh $B >> $B.build.log 2>&1
sha256sum $B/logit-dump
echo DONE
