#!/usr/bin/env bash
# seq-k prototype (2026-11-10): build, then for every VLEN x variant x shape x N print the output hashes, the error vs
# FP64 and the kernel's dynamic instruction count (kcount, sym = the variant's function). Run inside the VM.
# usage: det-attn/run.sh > results/det-attn/<UTC>/out.txt
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export QEMU_LD_PREFIX=/usr/riscv64-linux-gnu
Q=~/src/qemu-plugins/qemu-8.2.2+ds/build/qemu-riscv64
P=~/build/kcount/libkcount.so
bin=~/build/det-attn/seqk
mkdir -p "$(dirname "$bin")"
riscv64-linux-gnu-gcc-14 -O2 -march=rv64gcv_zfh_zvfh -mabi=lp64d -Wall -Wextra "$here/seqk.c" -o "$bin" -lm -static
echo "seqk.c sha256 $(sha256sum "$here/seqk.c" | cut -c1-16), binary $(sha256sum "$bin" | cut -c1-16), $(riscv64-linux-gnu-gcc-14 --version | head -1)"
for vlen in 128 256 512 1024; do
  for shape in kq kqv; do
    for n in 1 128; do
      for var in ref seqk seqk_auto cap16 uncap; do
        [ "$var" = ref ] && [ "$vlen" != 128 ] && continue  # scalar: VLEN-independent
        k=$(mktemp)
        line=$("$Q" -cpu "rv64,v=true,vlen=$vlen,zfh=true,x-zvfh=true" -plugin "$P,sym=gemm_$var,sym=gemm_seqk,sym=gemm_seqk_n" -d plugin -D "$k" \
               "$bin" "$var" "$shape" "$n")
        echo "vlen $vlen | $line | $(grep -o 'sym=gemm_[a-z0-9_]* total=[0-9]*' "$k" | grep -v 'total=0$' | tr '\n' ' ' || true)"
        rm -f "$k"
      done
    done
  done
done
