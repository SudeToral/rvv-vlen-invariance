#!/usr/bin/env bash
# C-3 (2026-11-13): the instruction price of rule R1 (lane cap) + R2 (ordered final sum) at the kernel level.
# Each workload of conformance/cases-r1/ runs alone in the harness under stock QEMU 8.2.2 + the kcount plugin (dynamic
# instructions per function symbol, exact for 1 thread), with GGML_RVV_DET=0 and 1, at each VLEN. Inside the VM:
#   conformance/r1price.sh     -> results/conformance/<UTC>-r1price/{<workload>/v<VLEN>-det<d>.kcount.txt, r1price.csv}
# csv columns: workload, vlen, det, calls, kernel_insns (sum over the kernel's symbols), total_insns (whole program),
#              exact (1 = output equals the scalar reference bit for bit)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
bin=~/build/conformance
out=$here/../results/conformance/$(date -u +%Y%m%dT%H%M%SZ)-r1price
mkdir -p "$out"
Q=~/src/qemu-plugins/qemu-8.2.2+ds/build/qemu-riscv64
P=~/build/kcount/libkcount.so
cp "$bin/build-info.txt" "$out/"
echo "libkcount sha256: $(sha256sum $P | cut -d' ' -f1); qemu $Q" >> "$out/build-info.txt"
# kernel symbols: the two dot products and every llamafile tinyBLAS_RVV function of the F32 instantiation
syms='*,sym=ggml_vec_dot_f32,sym=ggml_vec_dot_f16'
for s in $(riscv64-linux-gnu-nm "$bin/harness" | awk '/tinyBLAS_RVVIu17__rvv_float32m4_tS1_fff/ {print $3}' | sort -u); do syms="$syms,sym=$s"; done
echo "workload,vlen,det,calls,kernel_insns,total_insns,exact" > "$out/r1price.csv"
for c in "$here"/cases-r1/*.txt; do
  w=$(basename "$c" .txt)
  mkdir -p "$out/$w"
  $Q -cpu rv64,v=false "$bin/cref" "$c" "$out/$w/ref.bin" 2> /dev/null
  read -r kind _ _ _ p0 p1 _ < "$c"
  calls=$p1; [ "$kind" != f32mm ] || calls=1
  for vlen in ${VLENS:-128 256 512 1024}; do
    for det in 0 1; do
      f=$out/$w/v$vlen-det$det
      env GGML_RVV_DET=$det GGML_VLA_Q8=force $Q -cpu "rv64,v=true,vlen=$vlen,zfh=true,x-zvfh=true" \
        -plugin "$P,sym=$syms" -d plugin -D "$f.kcount.txt" "$bin/harness" "$c" "$f.bin" > "$f.log" 2>&1
      exact=0; cmp -s "$f.bin" "$out/$w/ref.bin" && exact=1
      total=$(awk '/sym=\* / { sub("total=", "", $3); print $3 }' "$f.kcount.txt")
      kern=$(awk '/^kcount sym=/ && !/sym=\* / { sub("total=", "", $3); s += $3 } END { printf "%d", s }' "$f.kcount.txt")
      echo "$w,$vlen,$det,$calls,$kern,$total,$exact" >> "$out/r1price.csv"
      rm -f "$f.bin"
    done
  done
done
column -s, -t "$out/r1price.csv"
echo "results: $out"
