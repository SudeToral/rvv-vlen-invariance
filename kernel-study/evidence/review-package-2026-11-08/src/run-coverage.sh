#!/usr/bin/env bash
# E8 coverage (2026-11-07): which Q8_0 matmul kernel the integration fork selects at runtime in each of the 8
# configurations of E2 (VLEN 128/256/512/1024 x Zvfh build+CPU or not), via vla-kernel/int-test quick
# (one MUL_MAT through the CPU backend, debug log of the repack choice). Run in the VM after building
# ~/build/vla-int-nozvfh and ~/build/vla-int-default and their int-test (vla-kernel/int-test.sh).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=$here/../results/e8/$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$out"
Q=~/src/qemu-plugins/qemu-8.2.2+ds/build/qemu-riscv64
export QEMU_LD_PREFIX=/usr/riscv64-linux-gnu GGML_LOG_LEVEL=debug
# TYPES (2026-11-08, review M4): weight types to check, default "q8_0 q4_0" (int-test quick / quick4)
echo "type,vlen,zvfh,mode,selected,int_test" > "$out/coverage.csv"
{ echo "fork libs:"; sha256sum ~/build/vla-int-*/ggml/src/libggml-cpu.a; echo "VLA_Q8_SCALES=${VLA_Q8_SCALES:-} (unset = fp16)"; } > "$out/info.txt"
for ty in ${TYPES:-q8_0 q4_0}; do
for vlen in 128 256 512 1024; do
  for z in 0 1; do
    if [ $z = 1 ]; then b=~/build/vla-int-default; cpu="rv64,v=true,vlen=$vlen,zfh=true,x-zvfh=true"
    else b=~/build/vla-int-nozvfh; cpu="rv64,v=true,vlen=$vlen,zfh=true,x-zvfh=false,x-zvfhmin=false"; fi
    for mode in default force; do
      [ $mode = force ] && [ $z = 0 ] && continue
      log=$out/$ty-vlen$vlen-zvfh$z-$mode.txt
      qa=quick; [ $ty = q4_0 ] && qa=quick4
      v=1; [ $mode = force ] && v=force
      GGML_VLA_Q8=$v $Q -cpu "$cpu" "$b/int-test" $qa > "$log" 2>&1 || true
      sel=$(grep -o "with ${ty}_[0-9x]*" "$log" | head -1 | cut -d' ' -f2)
      res=$(grep -oE '^(PASS|FAIL)' "$log" | head -1)
      echo "$ty,$vlen,$z,$mode,${sel:-none},${res:-error}" | tee -a "$out/coverage.csv"
    done
  done
done
done
echo "results: $out"
