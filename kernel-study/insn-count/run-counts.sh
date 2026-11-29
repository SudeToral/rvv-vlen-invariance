#!/usr/bin/env bash
# E6 (counts): dynamic instructions per kernel, shape and VLEN, with the kcount plugin.
# Run inside the Lima VM. Writes results/insn-count/<UTC>/counts.csv (+ raw logs).
#
# Shapes: Qwen2.5-0.5B matmuls (rows x k) for pp128 (128 tokens) and decode (1 token);
# the 151936-row output matrix is left out (QEMU time). Kernels: vla (C), m2 (C with the
# LMUL 2 gemv), vlab (C cache-blocked, always token-block, E7b), vlar (C cache-blocked, cost rule =
# kernel default since 2026-11-02), vlap (vlar with the int16-pair gemv, R2), all at default
# 32 KiB / 512 KiB sizes, base (E4),
# vecdot (both llama.cpp builds), x16 (Zvfh build, VLEN 256 only, as llama.cpp selects it).
# PLUGIN=kdp (R2): same matrix with the kdp plugin on QEMU 10.1.2 -> results/datapath/<UTC>/datapath.csv
# (kcount's columns + datapath bits, occupancy and beats per DLEN; kdp.c).
# Q4X16=1 (2026-11-08) also runs upstream's 16x1 q4_0 at VLEN 256. KERNS (env, 2026-11-08) replaces the kernel list (vecdot nozvfh and x16 runs stay). QEMU / EXTRA_CPU: another
# qemu-riscv64 and extra -cpu properties, e.g. the Zvqdotq builds ~/src/qemu-zvq (kcount, QEMU 8.2.2) or
# ~/src/qemu-zvq10/qemu-10.1.2 (kdp) with EXTRA_CPU=x-zvqdotq=true.
# DEFAULT_BUILD=rv64-clang: the Zvfh-build runs use the clang 19 build (llama.cpp, kernel, driver)
# and the no-Zvfh build is skipped (compiler sensitivity, R2 review M2).
# DEFAULT_BUILD=rv64-pr20723: llama.cpp with PR #20723 (Zvfh), for its per-VLEN Nx1 kernels (prq8, q4pr).
# KMIX=1 (2026-11-09, jury review): kcount also prints per-mnemonic counts (kmix lines in raw/*.txt; mix_table.py).
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
plugin=${PLUGIN:-kcount}
dflt=${DEFAULT_BUILD:-rv64-default}
builds="$dflt"
[ "$dflt" = rv64-default ] && builds="rv64-default rv64-nozvfh"
export QEMU_LD_PREFIX=/usr/riscv64-linux-gnu
if [ "$plugin" = kdp ]; then
  out=$here/../results/datapath/$(date -u +%Y%m%dT%H%M%SZ)
  Q=${QEMU:-~/src/qemu-new/qemu-10.1.2/build/qemu-riscv64}
  zvfh_on="zvfh=true${EXTRA_CPU:+,$EXTRA_CPU}" zvfh_off="zvfh=false,zvfhmin=false${EXTRA_CPU:+,$EXTRA_CPU}"   # x- prefix dropped after 8.2
  csv=datapath.csv
else
  out=$here/../results/insn-count/$(date -u +%Y%m%dT%H%M%SZ)
  Q=${QEMU:-~/src/qemu-plugins/qemu-8.2.2+ds/build/qemu-riscv64}
  zvfh_on="x-zvfh=true${EXTRA_CPU:+,$EXTRA_CPU}" zvfh_off="x-zvfh=false,x-zvfhmin=false${EXTRA_CPU:+,$EXTRA_CPU}"
  csv=counts.csv
fi
mkdir -p "$out/raw"
{  # provenance (review m3, 2026-11-08): which QEMU actually ran
  echo "qemu: $Q"; "$Q" --version | head -1; echo "qemu_sha256: $(sha256sum "$Q" | cut -d' ' -f1)"
  echo "extra_cpu: ${EXTRA_CPU:-none}"; echo "apply-qemu.py_sha256: $(sha256sum "$here/../zvqdotq/apply-qemu.py" | cut -d' ' -f1)"
} > "$out/qemu-info.txt"

for build in $builds; do
  "$here/build.sh" "$build" > "$out/build-$build.txt"
done

syms="sym=vla_gemm_q8_0_q8_0,sym=vla_gemv_q8_0_q8_0,sym=vla_gemm_q8_0_q8_0_blocked,sym=vla_slices_m4,sym=vla_gemv_q8_0_q8_0_dot,sym=vla_gemv_q8_0_q8_0_blocked,sym=vla_gemv_q8_0_q8_0_m2,sym=vla_gemv_q8_0_q8_0_pair,sym=vla_gemm_q8_0_q8_0_sliceouter,sym=vla_gemm_q8_0_q8_0_base,sym=vla_gemv_q8_0_q8_0_base"
syms+=",sym=ggml_vec_dot_q8_0_q8_0,sym=ggml_gemm_q8_0_16x1_q8_0,sym=ggml_gemv_q8_0_16x1_q8_0"
# Q4_0 (2026-11-08)
syms+=",sym=vla_gemm_q4_0_q8_0_blocked,sym=vla_gemv_q4_0_q8_0_blocked,sym=vla_q4_slices_m2,sym=vla_q4_slices_m4,sym=vla_q4_slices16_m2,sym=vla_q4_slices16_m4"
syms+=",sym=ggml_vec_dot_q4_0_q8_0,sym=ggml_gemm_q4_0_16x1_q8_0,sym=ggml_gemv_q4_0_16x1_q8_0"
# FP16-scale kernels (2026-11-08; driver vlaxh, q4ih): 30 of MAX_SYMS 32
syms+=",sym=vla_gemm_q8_0_q8_0_blocked_h,sym=vla_gemv_q8_0_q8_0_blocked_h,sym=vla_slices_m4_h"
syms+=",sym=vla_gemm_q4_0_q8_0_blocked_h,sym=vla_gemv_q4_0_q8_0_blocked_h,sym=vla_q4_slices16_m2_h,sym=vla_q4_slices16_m4_h"
# FP16-scale Zvqdotq (2026-11-09; driver vlaqh): 32 of MAX_SYMS 32
syms+=",sym=vla_gemm_q8_0_q8_0_blocked_hd,sym=vla_gemv_q8_0_q8_0_dot_h"
# llama.cpp PR #20723 Nx1 kernels (2026-11-09; driver prq8 / q4pr, DEFAULT_BUILD=rv64-pr20723): 48 of MAX_SYMS 48
for q in q8_0 q4_0; do for nn in 8 32 64; do syms+=",sym=ggml_gemm_${q}_${nn}x1_q8_0,sym=ggml_gemv_${q}_${nn}x1_q8_0"; done; done

shapes=("896 896" "128 896" "4864 896" "896 4864")
tokens_list=(128 1)

run() {  # kernel build vlen rows k tokens seed
  local kn=$1 build=$2 vlen=$3 rows=$4 k=$5 tokens=$6 seed=$7 cpu log
  if [ "$build" != rv64-nozvfh ]; then
    cpu="rv64,v=true,vlen=$vlen,zfh=true,$zvfh_on"
  else
    cpu="rv64,v=true,vlen=$vlen,zfh=true,$zvfh_off"
  fi
  log=$out/raw/$kn-$build-vlen$vlen-$rows-$k-$tokens-$seed.txt
  "$Q" -cpu "$cpu" -plugin ~/build/kcount/lib$plugin.so,$syms${KMIX:+,mix=1} -d plugin \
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
      for kn in ${KERNS:-vla m2 vlab vlar vlap vlao base vecdot}; do
        queue "$kn" "$dflt" "$vlen" "$1" "$2" "$tokens" 0x19b4a73d
      done
      [ "$dflt" = rv64-default ] && queue vecdot rv64-nozvfh "$vlen" "$1" "$2" "$tokens" 0x19b4a73d
      [ "$vlen" = 256 ] && queue x16 "$dflt" "$vlen" "$1" "$2" "$tokens" 0x19b4a73d
      [ "$vlen" = 256 ] && [ -n "${Q4X16:-}" ] && queue q4x16 "$dflt" "$vlen" "$1" "$2" "$tokens" 0x19b4a73d
    done
  done
done
# data independence: same shape, other seeds
for seed in 0x2545f491 0x9e3779b9; do
  for kn in vla m2 base vecdot x16; do queue "$kn" "$dflt" 256 896 896 128 "$seed"; done
done
wait

# CSV: one row per run, counts summed over the kernel's symbols (gemm + gemv)
dp_cols=""
[ "$plugin" = kdp ] && dp_cols=",bits,occ,b64,b128,b256,b512,o64,o128,o256,o512,vl0,unk,mbits,m64,m128,m256,m512,wbits,w64,w128,w256,w512,bits_per_mac,occ_per_mac"
{
  echo "kernel,build,vlen,rows,k,tokens,seed,macs,total,scalar,vsetvl,vmem,vother,insn_per_mac,checksum$dp_cols"
  for f in "$out"/raw/*.txt; do
    awk -v f="$(basename "$f" .txt)" -v kdp="$dp_cols" '
      /^driver/ { for (i = 2; i <= NF; i++) { split($i, kv, "="); d[kv[1]] = kv[2] } }
      /^(kcount|kdp) / { for (i = 3; i <= NF; i++) { split($i, kv, "="); c[kv[1]] += kv[2] } }
      END {
        n = split(f, p, "-"); build = p[2] "-" p[3]
        printf "%s,%s,%s,%s,%s,%s,%s,%s,%d,%d,%d,%d,%d,%.4f,%s", d["kernel"], build, d["vlen"], d["rows"], d["k"],
          d["tokens"], p[n], d["macs"], c["total"], c["scalar"], c["vsetvl"], c["vmem"], c["vother"],
          c["total"] / d["macs"], d["checksum"]
        if (kdp != "") {
          m = split("bits occ b64 b128 b256 b512 o64 o128 o256 o512 vl0 unk mbits m64 m128 m256 m512 wbits w64 w128 w256 w512", k, " ")
          for (j = 1; j <= m; j++) printf ",%.0f", c[k[j]]
          printf ",%.3f,%.3f", c["bits"] / d["macs"], c["occ"] / d["macs"]
        }
        printf "\n"
      }' "$f"
  done | sort -t, -k1,1 -k2,2 -k3,3n -k4,4n -k5,5n -k6,6n
} > "$out/$csv"
echo "results: $out"
