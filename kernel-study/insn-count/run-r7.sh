#!/usr/bin/env bash
# R7: differential test of csim against pysim.py (plain Python LRU) on recorded kernel traces, then
# diagnostics for the R4 capacity-edge outliers (fully associative, kernel-only accesses).
# Run inside the Lima VM after insn-count/build.sh. Writes results/r7/<UTC>/{raw/,r7.csv}.
# Traces go to /tmp (VM disk) and are deleted after each case.
# SET=wb (2026-11-05): the write-back provenance check (mem_wbk, flushk) on small cases and on the
# partial-sum shape 896x4864 pp512 with the 4-thread K1 share (512-way), instead of the default set.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
out=$here/../results/r7/$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$out/raw"
export QEMU_LD_PREFIX=/usr/riscv64-linux-gnu
Q=~/src/qemu-plugins/qemu-8.2.2+ds/build/qemu-riscv64
cp ~/build/kcount/build-info-rv64-default.txt "$out/"
tmp=/tmp/r7-trace.bin

syms="sym=vla_gemm_q8_0_q8_0,sym=vla_gemv_q8_0_q8_0,sym=vla_gemm_q8_0_q8_0_blocked,sym=vla_slices_m4,sym=vla_gemv_q8_0_q8_0_blocked"
syms+=",sym=ggml_vec_dot_q8_0_q8_0,sym=ggml_gemm_q8_0_16x1_q8_0,sym=ggml_gemv_q8_0_16x1_q8_0,sym=vecdot_store"
# as run-traffic.sh (E7): nth 1 and nth 4 hierarchies; k1x = K1 with a 512-way L2 (R4 diagnostic)
c1="k1:32:4:512:8 k1w:32:8:512:16 sg2044:64:2:2048:16:65536:16 sg2044w:64:4:2048:16:65536:16"
c4="k1t4:32:4:128:8 sg2044t4:64:2:512:16:16384:16"
k1x="k1x:32:4:512:512"
k1t4x="k1t4x:32:4:128:512"

case1() {  # tag kernel rows k tokens nth "specs" map seed diag [l1kb l2kb]
  local tag=$1 kn=$2 rows=$3 k=$4 tokens=$5 nth=$6 specs=$7 map=$8 seed=$9 diag=${10}
  shift 10
  local c="" s
  for s in $specs; do c+=",cache=$s"; done
  "$Q" -cpu "rv64,v=true,vlen=256,zfh=true,x-zvfh=true" \
    -plugin ~/build/kcount/libcsim.so,$syms$c,map=$map,seed=$seed,trace=$tmp -d plugin \
    ~/build/kcount/driver-rv64-default "$kn" "$rows" "$k" "$tokens" 0x19b4a73d "$nth" "$@" 2>&1 \
    | grep -E '^(csim|driver)' > "$out/raw/$tag.csim"
  echo "trace_records=$(( $(stat -c %s $tmp) / 8 ))" >> "$out/raw/$tag.csim"
  python3 "$here/pysim.py" $tmp $specs --map "$map" --seed "$seed" > "$out/raw/$tag.py"
  if [ "$diag" = 1 ]; then
    python3 "$here/pysim.py" $tmp $specs --map "$map" --seed "$seed" --full > "$out/raw/$tag.full"
    python3 "$here/pysim.py" $tmp $specs --map "$map" --seed "$seed" --kernel-only > "$out/raw/$tag.konly"
    python3 "$here/pysim.py" $tmp $specs --map "$map" --seed "$seed" --full --kernel-only > "$out/raw/$tag.fullkonly"
  fi
  rm -f $tmp
  if diff <(grep '^csim cache' "$out/raw/$tag.csim") <(sed 's/ cold=[0-9]*//' "$out/raw/$tag.py") > /dev/null; then
    echo "$tag MATCH"
  else
    echo "$tag DIFFER"
  fi
}

if [ "${SET:-}" = wb ]; then
  case1 vecdot-128-896-128      vecdot  128  896 128 1 "$c1" hash 0 0
  case1 x16-128-896-128         x16     128  896 128 1 "$c1" hash 0 0
  case1 vlar-896-896-128        vlar    896  896 128 1 "$c1" hash 0 0 32 512
  case1 vlar-896-896-128-nth4   vlar    896  896 128 4 "$c4" hash 0 0 32 128
  case1 vecdott-896-896-128     vecdott 896  896 128 1 "$c1" hash 0 0 32 512
  case1 w-vlar-896-4864-512-nth4    vlar    896 4864 512 4 "$k1t4x" hash 1 0 32 128
  case1 w-vecdott-896-4864-512-nth4 vecdott 896 4864 512 4 "$k1t4x" hash 1 0 32 128
  echo "results: $out"
  exit 0
fi

# differential set: every kernel family, both maps, another seed, nth 4 shares, a K1 8-way edge
case1 vecdot-128-896-128      vecdot  128  896 128 1 "$c1" hash 0 0
case1 vecdot-128-896-128-virt vecdot  128  896 128 1 "$c1" virt 0 0
case1 x16-128-896-128         x16     128  896 128 1 "$c1" hash 0 0
case1 vla-896-896-128         vla     896  896 128 1 "$c1" hash 0 0
case1 vlar-896-896-128        vlar    896  896 128 1 "$c1" hash 0 0 32 512
case1 vlar-128-896-128-seed3  vlar    128  896 128 1 "$c1" hash 3 0 32 512
case1 vlar-896-896-128-nth4   vlar    896  896 128 4 "$c4" hash 0 0 32 128
case1 vecdott-896-896-128     vecdott 896  896 128 1 "$c1" hash 0 0 32 512
# R4 outliers (K1 512-way L2), with diagnostics
case1 o-vecdot-128-896-512    vecdot  128  896 512 1 "$k1x" hash 0 1
case1 o-vecdott-128-896-512   vecdott 128  896 512 1 "$k1x" hash 0 1 32 512
case1 o-x16-128-896-512       x16     128  896 512 1 "$k1x" hash 0 1
case1 o-vlar-128-896-512      vlar    128  896 512 1 "$k1x" hash 0 1 32 512
case1 o-vlar-4864-896-512     vlar    4864 896 512 1 "$k1x" hash 0 1 32 512
case1 o-vlak-4864-896-512     vlak    4864 896 512 1 "$k1x" hash 0 1 32 512
case1 o-vecdott-4864-896-512  vecdott 4864 896 512 1 "$k1x" hash 0 1 32 512
echo "results: $out"
