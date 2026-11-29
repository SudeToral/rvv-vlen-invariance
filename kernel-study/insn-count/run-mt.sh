#!/usr/bin/env bash
# 4-thread memory traffic with shared caches (method fix after the R7 review, 2026-11-06).
# Each case: a dry run writes the shared buffers' ranges (DRIVER_RANGES_ONLY), then the 4 threads'
# shares run under QEMU (DRIVER_THREAD 0-3, 64-B aligned output) and stream csim traces through FIFOs
# into one mtsim call (private L1s, shared L2/L3, round-robin batches). Run in the VM after build.sh
# and mt-validate.sh. Writes results/mt/<UTC>/raw/; table: mt_table.py.
#
# Hierarchies (JOURNAL 2026-11-06): K1 cluster 4 x L1 32K/4w + L2 512K/8w; SG2044 cluster
# 4 x L1 64K/2w + L2 2M/16w + L3 64M/16w; seeds SEEDS (default 1 2 3), batch BATCH (default 64).
# Kernels: vecdot (upstream), vecdott-tcN (vec_dot, token chunk N), vecdott (L2/2 rule), vlar, vlab,
# vlak; rule-dependent kernels run once per cache group with the per-thread share as told sizes.
# Filters (env): SHAPES ("rows k" list), TOKENS, ONLY (regex on the case tag).
# KERNS (env) replaces the rule-dependent kernel list (default "vecdott vlar vlab vlak").
# HK1 / HSG (env) replace the hierarchy lists (SPEC@SEED,...), e.g. for the K1 associativity check.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=$here/../results/mt/$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$out/raw"
export QEMU_LD_PREFIX=/usr/riscv64-linux-gnu
Q=~/src/qemu-plugins/qemu-8.2.2+ds/build/qemu-riscv64
B=~/build/kcount
cp $B/build-info-rv64-default.txt "$out/"
cpu="rv64,v=true,vlen=256,zfh=true,x-zvfh=true"
syms="sym=vla_gemm_q8_0_q8_0,sym=vla_gemv_q8_0_q8_0,sym=vla_gemm_q8_0_q8_0_blocked,sym=vla_slices_m4,sym=vla_gemv_q8_0_q8_0_blocked"
syms+=",sym=vla_gemm_q8_0_q8_0_sliceouter"
syms+=",sym=ggml_vec_dot_q8_0_q8_0,sym=ggml_gemm_q8_0_16x1_q8_0,sym=ggml_gemv_q8_0_16x1_q8_0,sym=vecdot_store"
batch=${BATCH:-64}
hk1="" hsg=""
for s in ${SEEDS:-1 2 3}; do
  hk1+="${hk1:+,}k1c:32:4:512:8@$s"
  hsg+="${hsg:+,}sg2044c:64:2:2048:16:65536:16@$s"
done
hk1=${HK1:-$hk1} hsg=${HSG-$hsg}
F=${MTFIFO:-/tmp/mtfifo}; rm -rf $F; mkdir -p $F

case1() {  # tag hierarchies "ENV=.. ..." driver-args...
  local tag=$1 hs=$2 envs=$3 t
  shift 3
  [[ -n "${ONLY:-}" && ! "$tag" =~ $ONLY ]] && return 0
  rm -f $F/t* $F/r*
  env $envs DRIVER_RANGES=$F/r.txt DRIVER_RANGES_ONLY=1 $Q -cpu $cpu $B/driver-rv64-default "$@" > /dev/null
  for t in 0 1 2 3; do mkfifo $F/t$t; done
  for t in 0 1 2 3; do
    env $envs DRIVER_THREAD=$t DRIVER_RANGES=$F/r$t.txt $Q -cpu $cpu \
      -plugin $B/libcsim.so,$syms,cache=x:4:1:8:1,trace=$F/t$t -d plugin $B/driver-rv64-default "$@" \
      2>&1 | grep -E '^driver' > "$out/raw/$tag.t$t" &
  done
  $B/mtsim $F/r.txt $batch "$hs" $F/t0 $F/t1 $F/t2 $F/t3 > "$out/raw/$tag.mt"
  wait
  for t in 0 1 2 3; do
    cmp -s $F/r.txt $F/r$t.txt || { echo "$tag: ranges of thread $t differ from the dry run" | tee "$out/raw/$tag.INVALID"; }
  done
  echo "$tag done"
}

shapes=("896 896" "128 896" "4864 896" "896 4864")
[ -n "${SHAPES:-}" ] && { IFS=';' read -r -a shapes <<< "$SHAPES"; }
for shape in "${shapes[@]}"; do
  set -- $shape
  rows=$1 k=$2
  for tokens in ${TOKENS:-128 512}; do
    tcs="32 64 128"; [ "$tokens" = 512 ] && tcs="32 64 128 256 512"
    c="$rows-$k-$tokens"
    case1 "vecdot-$c" "$hk1${hsg:+,$hsg}" "" vecdot $rows $k $tokens 0x19b4a73d 4
    for tc in $tcs; do
      case1 "vecdott-tc$tc-$c" "$hk1${hsg:+,$hsg}" "VECDOT_TC=$tc" vecdott $rows $k $tokens 0x19b4a73d 4 32 128
    done
    for kn in ${KERNS:-vecdott vlar vlab vlak}; do
      case1 "$kn-k1-$c" "$hk1" "" $kn $rows $k $tokens 0x19b4a73d 4 32 128
      case1 "$kn-sg-$c" "$hsg" "" $kn $rows $k $tokens 0x19b4a73d 4 64 512
    done
  done
done
rm -rf $F
echo "results: $out"
