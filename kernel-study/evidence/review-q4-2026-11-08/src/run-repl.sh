#!/usr/bin/env bash
# Replacement-policy sensitivity (2026-11-06): re-runs chosen 4t cases with LRU, random and tree-PLRU
# shared caches (mtsim SPEC@SEED/rand|/plru). Same pipeline as run-mt.sh, own FIFO dir, own mtsim binary
# (MTSIM, default ~/build/kcount/mtsim), so it can run beside run-mt.sh. Run in the VM.
# usage: insn-count/run-repl.sh "TAG|ENV|driver args" ...   (SYMS: csim sym= list, e.g. for the Q4_0 kernels)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=$here/../results/repl/$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$out/raw"
export QEMU_LD_PREFIX=/usr/riscv64-linux-gnu
Q=~/src/qemu-plugins/qemu-8.2.2+ds/build/qemu-riscv64
B=~/build/kcount
M=${MTSIM:-$B/mtsim}
cpu="rv64,v=true,vlen=256,zfh=true,x-zvfh=true"
syms=${SYMS:-"sym=vla_gemm_q8_0_q8_0_blocked,sym=vla_slices_m4,sym=vla_gemv_q8_0_q8_0_blocked,sym=ggml_vec_dot_q8_0_q8_0,sym=vecdot_store"}
hs=${HS:-k1c16:32:4:512:16@1,k1c16r:32:4:512:16@1/rand,k1c16r:32:4:512:16@2/rand,k1c16r:32:4:512:16@3/rand,k1c16p:32:4:512:16@1/plru,k1c16p:32:4:512:16@2/plru,k1c16p:32:4:512:16@3/plru}
F=/tmp/replfifo; rm -rf $F; mkdir -p $F
for c in "$@"; do
  IFS='|' read -r tag envs args <<< "$c"
  rm -f $F/t* $F/r*
  env $envs DRIVER_RANGES=$F/r.txt DRIVER_RANGES_ONLY=1 $Q -cpu $cpu $B/driver-rv64-default $args > /dev/null 2>&1
  for t in 0 1 2 3; do mkfifo $F/t$t; done
  for t in 0 1 2 3; do
    env $envs DRIVER_THREAD=$t DRIVER_RANGES=$F/r$t.txt $Q -cpu $cpu \
      -plugin $B/libcsim.so,$syms,cache=x:4:1:8:1,trace=$F/t$t -d plugin $B/driver-rv64-default $args \
      2>&1 | grep -E '^driver' > "$out/raw/$tag.t$t" &
  done
  $M $F/r.txt 64 "$hs" $F/t0 $F/t1 $F/t2 $F/t3 > "$out/raw/$tag.mt"
  wait
  for t in 0 1 2 3; do cmp -s $F/r.txt $F/r$t.txt || echo "$tag: ranges differ" | tee "$out/raw/$tag.INVALID"; done
  echo "$tag done"
done
rm -rf $F
echo "results: $out"
