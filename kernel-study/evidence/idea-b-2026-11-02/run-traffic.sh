#!/usr/bin/env bash
# E7: simulated cache traffic per kernel, shape, VLEN and thread share, with the csim plugin.
# Run inside the Lima VM after insn-count/build.sh. Writes results/traffic/<UTC>/traffic.csv.
#
# Caches (JOURNAL 2026-11-01 ~21:40; associativity assumed, two values each):
#   nth=1: k1 32K/4w + 512K/8w, k1w 32K/8w + 512K/16w, sg2044 64K/2w + 2M/16w + 64M/16w, sg2044w (L1 4w)
#   nth=4: thread 0's chunks with 1/4 of each shared level: k1t4 32K/4w + 128K/8w,
#          sg2044t4 64K/2w + 512K/16w + 16M/16w (assumes the 4 threads run in one cluster)
# KERNELS (env) defaults to "vecdot x16 vla vlab". vlab (cache-blocked) is told the simulated cache
# sizes, so it runs once per cache (k1/k1w and sg2044/sg2044w share sizes).
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
out=$here/../results/traffic/$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$out/raw"
export QEMU_LD_PREFIX=/usr/riscv64-linux-gnu
Q=~/src/qemu-plugins/qemu-8.2.2+ds/build/qemu-riscv64
cp ~/build/kcount/build-info-rv64-default.txt "$out/"

syms="sym=vla_gemm_q8_0_q8_0,sym=vla_gemv_q8_0_q8_0,sym=vla_gemm_q8_0_q8_0_blocked,sym=vla_gemv_q8_0_q8_0_blocked"
syms+=",sym=ggml_vec_dot_q8_0_q8_0,sym=ggml_gemm_q8_0_16x1_q8_0,sym=ggml_gemv_q8_0_16x1_q8_0"
c1="cache=k1:32:4:512:8,cache=k1w:32:8:512:16,cache=sg2044:64:2:2048:16:65536:16,cache=sg2044w:64:4:2048:16:65536:16"
c4="cache=k1t4:32:4:128:8,cache=sg2044t4:64:2:512:16:16384:16"
shapes=("896 896" "128 896" "4864 896" "896 4864")
kernels=(${KERNELS:-vecdot x16 vla vlab})

run1() {  # kernel vlen rows k tokens nth caches tag [l1kb l2kb]
  local kn=$1 vlen=$2 rows=$3 k=$4 tokens=$5 nth=$6 c=$7 tag=$8
  shift 8
  "$Q" -cpu "rv64,v=true,vlen=$vlen,zfh=true,x-zvfh=true" -plugin ~/build/kcount/libcsim.so,$syms,$c -d plugin \
    ~/build/kcount/driver-rv64-default "$kn" "$rows" "$k" "$tokens" 0x19b4a73d "$nth" "$@" 2>&1 \
    | grep -v 'vector version' > "$out/raw/$kn-vlen$vlen-$rows-$k-$tokens-nth$nth$tag.txt"
}

run() {  # kernel vlen rows k tokens nth
  if [ "$1" != vlab ]; then
    if [ "$6" = 1 ]; then run1 "$@" "$c1" ""; else run1 "$@" "$c4" ""; fi
  elif [ "$6" = 1 ]; then
    run1 "$@" "cache=k1:32:4:512:8,cache=k1w:32:8:512:16" "-k1" 32 512
    run1 "$@" "cache=sg2044:64:2:2048:16:65536:16,cache=sg2044w:64:4:2048:16:65536:16" "-sg" 64 2048
  else
    run1 "$@" "cache=k1t4:32:4:128:8" "-k1" 32 128
    run1 "$@" "cache=sg2044t4:64:2:512:16:16384:16" "-sg" 64 512
  fi
}

jobs=()
queue() {
  run "$@" &
  jobs+=($!)
  if [ ${#jobs[@]} -ge 5 ]; then wait "${jobs[@]}"; jobs=(); fi
}

for nth in 1 4; do
  for vlen in 128 256; do
    for shape in "${shapes[@]}"; do
      set -- $shape
      for tokens in 128 1; do
        for kn in "${kernels[@]}"; do
          [ "$kn" = x16 ] && [ "$vlen" != 256 ] && continue
          queue "$kn" "$vlen" "$1" "$2" "$tokens" "$nth"
        done
      done
    done
  done
done
wait

# CSV: one row per run and cache level
{
  echo "kernel,vlen,rows,k,tokens,nth,macs,load_bytes,cache,level,miss_lines,bytes_per_mac"
  for f in "$out"/raw/*.txt; do
    awk '
      /^driver/ { for (i = 2; i <= NF; i++) { split($i, kv, "="); d[kv[1]] = kv[2] } }
      /^csim kernel/ { split($4, kv, "="); lb = kv[2] }
      /^csim cache=/ {
        split($2, kv, "="); c = kv[2]
        for (i = 3; i <= NF; i++) {
          split($i, kv, "="); lvl = kv[1]; sub(/_lines$/, "", lvl)
          rows[++n] = c "," lvl "," kv[2]
        }
      }
      END {
        for (j = 1; j <= n; j++) {
          split(rows[j], r, ",")
          printf "%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%.5f\n", d["kernel"], d["vlen"], d["rows"], d["k"], d["tokens"],
            d["nth"], d["macs"], lb, r[1], r[2], r[3], r[3] * 64 / d["macs"]
        }
      }' "$f"
  done | sort -t, -k1,1 -k2,2n -k3,3n -k4,4n -k5,5n -k6,6n
} > "$out/traffic.csv"
echo "results: $out"
