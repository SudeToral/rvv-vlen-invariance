#!/usr/bin/env bash
# Activation quantization instruction counts (2026-11-08): qcount.c (static, so libm's roundf is inside the binary and
# counted) under kcount, per path, k, VLEN. Run in the VM. Writes results/qcount/<UTC>/.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=$here/../results/qcount/$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$out"
export QEMU_LD_PREFIX=/usr/riscv64-linux-gnu
Q=~/src/qemu-plugins/qemu-8.2.2+ds/build/qemu-riscv64
B=~/build/vla-int-nozvfh
riscv64-linux-gnu-gcc-14 -O2 -march=rv64gcv_zfh -mabi=lp64d -Wall -Wextra -Werror -static -I"$here/../workspace/llama-vla/ggml/include" \
  "$here/qcount.c" -o ~/build/kcount/qcount-static "$B/ggml/src/libggml-cpu.a" "$B/ggml/src/libggml-base.a" -lstdc++ -fopenmp -lm -lpthread
for s in ggml_quantize_mat_q8_0_4x1 ggml_quantize_mat_q8_0_4x4 quantize_row_q8_0 roundf __roundf; do
  d=$(riscv64-linux-gnu-objdump -d --no-show-raw-insn --disassemble=$s ~/build/kcount/qcount-static)
  echo "$s insns=$(echo "$d" | grep -cE '^ +[0-9a-f]+:') calls: $(echo "$d" | grep -E '\s(jal|jalr|call|tail)\s' | grep -oE '<[^>]+>' | sort -u | tr '\n' ' ')"
done > "$out/static-calls.txt"
echo "lib: $B ($(sha256sum "$B/ggml/src/libggml-cpu.a" | cut -d' ' -f1))" > "$out/info.txt"
syms=sym=ggml_quantize_mat_q8_0_4x1,sym=ggml_quantize_mat_q8_0_4x4,sym=quantize_row_q8_0,sym=roundf,sym=__roundf
for vlen in 128 256; do
  for k in 896 4864; do
    for t in 128 1; do
      for m in repack vecdot repack44; do
        $Q -cpu rv64,v=true,vlen=$vlen,zfh=true,x-zvfh=false,x-zvfhmin=false -plugin ~/build/kcount/libkcount.so,$syms -d plugin \
          ~/build/kcount/qcount-static $m $k $t 2>&1 | grep -v 'vector version' > "$out/$m-vlen$vlen-$k-$t.txt" &
      done
      wait
    done
  done
done
echo "mode,vlen,k,tokens,values,total,scalar,vector,per_value" > "$out/qcount.csv"
for f in "$out"/*-vlen*.txt; do
  awk '/^qcount/ { for (i = 2; i <= NF; i++) { split($i, kv, "="); d[kv[1]] = kv[2] } }
       /^kcount/ { for (i = 3; i <= NF; i++) { split($i, kv, "="); c[kv[1]] += kv[2] } }
       END { printf "%s,%s,%s,%s,%s,%d,%d,%d,%.3f\n", d["mode"], v, d["k"], d["tokens"], d["values"], c["total"], c["scalar"],
             c["vmem"] + c["vother"] + c["vsetvl"], c["total"] / d["values"] }' v="$(basename "$f" | sed -E 's/.*-vlen([0-9]+)-.*/\1/')" "$f"
done | sort >> "$out/qcount.csv"
cat "$out/static-calls.txt" "$out/qcount.csv"
echo "results: $out"
