#!/usr/bin/env bash
# 2026-11-25 (jury v7, A6): upstream Zvfh-off baseline vs the co-author's select-once row-dot patch, same config
# (copy of ~/build/rv64-nozvfh options), QEMU VLEN 128/256/512/1024, Qwen Q4_0, ub128 t1 FA0, N_GEN 8. Run in the VM.
set -euo pipefail
K=/Users/sudetoral/Projects/riscv-study/kernel-study
B0=~/build/rv64-nozvfh; B1=~/build/rv64-nozvfh-q4sched
opts=$(grep -E '^(GGML_RV[A-Z_]*|GGML_RVV|GGML_NATIVE|GGML_OPENMP|GGML_CPU_REPACK|GGML_LLAMAFILE|GGML_BLAS|CMAKE_BUILD_TYPE|BUILD_SHARED_LIBS|CMAKE_TOOLCHAIN_FILE|LLAMA_CURL):' $B0/CMakeCache.txt | sed -E 's/^([^:]+):[A-Z]+=(.*)$/-D\1=\2/' | tr '\n' ' ')
rm -rf $B1; cmake -S $K/workspace/llama-upstream-q4sched -B $B1 $opts > $B1.configure.log 2>&1
diff <(grep -E '^(GGML_|LLAMA_|CMAKE_BUILD_TYPE|BUILD_SHARED)' $B0/CMakeCache.txt | grep -v -E 'FOUND|_DIR:PATH' | sort) <(grep -E '^(GGML_|LLAMA_|CMAKE_BUILD_TYPE|BUILD_SHARED)' $B1/CMakeCache.txt | grep -v -E 'FOUND|_DIR:PATH' | sort) > $B1.cache-diff.txt || true
cmake --build $B0 --target llama ggml ggml-cpu ggml-base -j6 > $B0.rebuild.log 2>&1
cmake --build $B1 --target llama ggml ggml-cpu ggml-base -j6 > $B1.build.log 2>&1
bash $K/determinism/build.sh $B0 >/dev/null; bash $K/determinism/build.sh $B1 >/dev/null
out=$K/results/determinism/$(date -u +%Y%m%dT%H%M%SZ)-rowdot-q4sched-qemu; mkdir -p $out
cp $K/results/determinism/20261111T083928Z-sk-qwen4/prompt.txt $out/
M=$K/workspace/models/qwen2.5-0.5b-instruct/qwen2.5-0.5b-instruct-q4_0.gguf
Q=~/src/qemu-plugins/qemu-8.2.2+ds/build/qemu-riscv64; export QEMU_LD_PREFIX=/usr/riscv64-linux-gnu
{ echo "baseline $(sha256sum $B0/logit-dump)"; echo "q4sched $(sha256sum $B1/logit-dump)"; echo "cache diff: $(wc -l < $B1.cache-diff.txt) lines"; } > $out/info.txt
run() { v=$1; b=$2; n=$3; mkdir -p $out/$n-vlen$v
  env FA=0 HASH=0 $Q -cpu rv64,v=true,vlen=$v,zfh=true,x-zvfh=false,x-zvfhmin=false $b/logit-dump $M $out/prompt.txt $out/$n-vlen$v 128 1 8 > $out/$n-vlen$v/log 2>&1 || echo "exit $?" >> $out/$n-vlen$v/log
  echo "$n-vlen$v $(sha256sum $out/$n-vlen$v/logits.f32 | cut -c1-16)" | tee -a $out/summary.txt; }
for v in 128 256 512 1024; do run $v $B0 baseline & run $v $B1 q4sched & wait; done
echo "results: $out"
