#!/usr/bin/env bash
# Validates mtsim (shared-cache replay) before use (2026-11-06). Run in the VM after build.sh.
#  V1: one trace -> mtsim fills and mem_wb equal csim's exactly; mem_wbk + flushk equal csim's sum.
#  V2: four thread traces, several hierarchies in one mtsim call -> every counter equal to pysim.py --mt
#      (independent Python implementation), batch 1 and 64.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export QEMU_LD_PREFIX=/usr/riscv64-linux-gnu
Q=~/src/qemu-plugins/qemu-8.2.2+ds/build/qemu-riscv64
B=~/build/kcount
S="sym=vla_gemm_q8_0_q8_0_blocked,sym=vla_gemv_q8_0_q8_0_blocked,sym=ggml_vec_dot_q8_0_q8_0,sym=vecdot_store"
M=/tmp/mtv; mkdir -p $M
cpu="rv64,v=true,vlen=256,zfh=true,x-zvfh=true"
k1=k1:32:4:512:8 sg=sg2044:64:2:2048:16:65536:16

fail=0
echo "V1: one trace, vlar 896x896x128"
for sp in $k1 $sg; do
  DRIVER_RANGES=$M/r.txt $Q -cpu $cpu -plugin $B/libcsim.so,$S,cache=$sp,seed=1,trace=$M/t0.bin -d plugin \
    $B/driver-rv64-default vlar 896 896 128 0x19b4a73d 1 32 512 2>&1 | grep '^csim cache' > $M/c.txt
  m=$($B/mtsim $M/r.txt 64 "$sp@1" $M/t0.bin | sed 's/ seed=[0-9]*//')
  sum() { sed 's/.*mem_wbk_lines=\([0-9]*\) flushk_lines=\([0-9]*\).*/\1 \2/' | awk '{print $1 + $2}'; }
  head() { sed 's/ mem_wbk_lines=.*//'; }
  if [ "$(head < $M/c.txt)" = "$(echo "$m" | head)" ] && [ "$(sum < $M/c.txt)" = "$(echo "$m" | sum)" ]; then
    echo "  $sp MATCH: $m"
  else
    echo "  $sp DIFFER: csim $(cat $M/c.txt) | mtsim $m"; fail=1
  fi
done
rm -f $M/t0.bin

echo "V2: four threads (k1 + sg2044 seed 1, k1 seed 2 in one mtsim call)"
for args in "vlar 896 896 128 0x19b4a73d 4 32 128" "vecdott 128 896 128 0x19b4a73d 4 32 128"; do
  for t in 0 1 2 3; do
    DRIVER_THREAD=$t DRIVER_RANGES=$M/r$t.txt $Q -cpu $cpu -plugin $B/libcsim.so,$S,cache=$k1,trace=$M/t$t.bin \
      -d plugin $B/driver-rv64-default $args > /dev/null 2>&1
  done
  for t in 1 2 3; do cmp -s $M/r0.txt $M/r$t.txt || { echo "  shared ranges differ (thread $t)"; fail=1; }; done
  for b in 1 64; do
    m=$($B/mtsim $M/r0.txt $b "$k1@1,$sg@1,$k1@2" $M/t0.bin $M/t1.bin $M/t2.bin $M/t3.bin)
    for spec in "$k1 1" "$sg 1" "$k1 2"; do
      set -- $spec
      p=$(python3 "$here/pysim.py" --mt "$1" $M/r0.txt $b "$2" $M/t0.bin $M/t1.bin $M/t2.bin $M/t3.bin)
      got=$(echo "$m" | grep "cache=${1%%:*} seed=$2 " | sed 's/ seed=[0-9]*//')
      if [ "$got" = "$p" ]; then echo "  ${args%% *} ${1%%:*} seed $2 batch $b MATCH"; else echo "  DIFFER: $got | $p"; fail=1; fi
    done
  done
done
rm -f $M/t*.bin
[ $fail = 0 ] && echo "ALL MATCH" || { echo "MISMATCH"; exit 1; }
