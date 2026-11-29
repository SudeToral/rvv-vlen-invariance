#!/usr/bin/env bash
# E6 (counts): dynamic instructions per kernel, shape and VLEN, with the kcount plugin.
# Run inside the Lima VM. Writes results/insn-count/<UTC>/counts.csv (+ raw logs).
#
# Shapes: Qwen2.5-0.5B matmuls (rows x k) for pp128 (128 tokens) and decode (1 token);
# the 151936-row output matrix is left out (QEMU time). Kernels: vla (C), m2 (C with the
# LMUL 2 gemv), vlab (C cache-blocked, default 32 KiB / 512 KiB sizes), base (E4),
# vecdot (both llama.cpp builds), x16 (Zvfh build, VLEN 256 only, as llama.cpp selects it).
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
out=$here/../results/insn-count/$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$out/raw"
export QEMU_LD_PREFIX=/usr/riscv64-linux-gnu
Q=~/src/qemu-plugins/qemu-8.2.2+ds/build/qemu-riscv64

for build in rv64-default rv64-nozvfh; do
  "$here/build.sh" "$build" > "$out/build-$build.txt"
done

syms="sym=vla_gemm_q8_0_q8_0,sym=vla_gemv_q8_0_q8_0,sym=vla_gemm_q8_0_q8_0_blocked,sym=vla_gemv_q8_0_q8_0_blocked,sym=vla_gemv_q8_0_q8_0_m2,sym=vla_gemm_q8_0_q8_0_base,sym=vla_gemv_q8_0_q8_0_base"
syms+=",sym=ggml_vec_dot_q8_0_q8_0,sym=ggml_gemm_q8_0_16x1_q8_0,sym=ggml_gemv_q8_0_16x1_q8_0"

shapes=("896 896" "128 896" "4864 896" "896 4864")
tokens_list=(128 1)

run() {  # kernel build vlen rows k tokens seed
  local kn=$1 build=$2 vlen=$3 rows=$4 k=$5 tokens=$6 seed=$7 cpu log
  if [ "$build" = rv64-default ]; then
    cpu="rv64,v=true,vlen=$vlen,zfh=true,x-zvfh=true"
  else
    cpu="rv64,v=true,vlen=$vlen,zfh=true,x-zvfh=false,x-zvfhmin=false"
  fi
  log=$out/raw/$kn-$build-vlen$vlen-$rows-$k-$tokens-$seed.txt
  "$Q" -cpu "$cpu" -plugin ~/build/kcount/libkcount.so,$syms -d plugin \
    ~/build/kcount/driver-$build "$kn" "$rows" "$k" "$tokens" "$seed" 2>&1 | grep -v 'vector version' > "$log"
}

jobs=()
queue() {
  run "$@" &
  jobs+=($!)
  if [ ${#jobs[@]} -ge 5 ]; then wait "${jobs[@]}"; jobs=(); fi
}

for vlen in 128 256 512 1024; do
  for shape in "${shapes[@]}"; do
    set -- $shape
    for tokens in "${tokens_list[@]}"; do
      queue vla rv64-default "$vlen" "$1" "$2" "$tokens" 0x19b4a73d
      queue m2 rv64-default "$vlen" "$1" "$2" "$tokens" 0x19b4a73d
      queue vlab rv64-default "$vlen" "$1" "$2" "$tokens" 0x19b4a73d
      queue base rv64-default "$vlen" "$1" "$2" "$tokens" 0x19b4a73d
      queue vecdot rv64-default "$vlen" "$1" "$2" "$tokens" 0x19b4a73d
      queue vecdot rv64-nozvfh "$vlen" "$1" "$2" "$tokens" 0x19b4a73d
      [ "$vlen" = 256 ] && queue x16 rv64-default "$vlen" "$1" "$2" "$tokens" 0x19b4a73d
    done
  done
done
# data independence: same shape, other seeds
for seed in 0x2545f491 0x9e3779b9; do
  for kn in vla m2 base vecdot x16; do queue "$kn" rv64-default 256 896 896 128 "$seed"; done
done
wait

# CSV: one row per run, counts summed over the kernel's symbols (gemm + gemv)
{
  echo "kernel,build,vlen,rows,k,tokens,seed,macs,total,scalar,vsetvl,vmem,vother,insn_per_mac,checksum"
  for f in "$out"/raw/*.txt; do
    awk -v f="$(basename "$f" .txt)" '
      /^driver/ { for (i = 2; i <= NF; i++) { split($i, kv, "="); d[kv[1]] = kv[2] } }
      /^kcount/ { for (i = 3; i <= NF; i++) { split($i, kv, "="); c[kv[1]] += kv[2] } }
      END {
        n = split(f, p, "-"); build = p[2] "-" p[3]
        printf "%s,%s,%s,%s,%s,%s,%s,%s,%d,%d,%d,%d,%d,%.4f,%s\n", d["kernel"], build, d["vlen"], d["rows"], d["k"],
          d["tokens"], p[n], d["macs"], c["total"], c["scalar"], c["vsetvl"], c["vmem"], c["vother"],
          c["total"] / d["macs"], d["checksum"]
      }' "$f"
  done | sort -t, -k1,1 -k2,2 -k3,3n -k4,4n -k5,5n -k6,6n
} > "$out/counts.csv"
echo "results: $out"
