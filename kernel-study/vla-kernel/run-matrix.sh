#!/usr/bin/env bash
# Build the harness against both pinned llama.cpp builds and run it at VLEN 128..1024.
# Run inside the Lima VM. Writes results/vla-kernel/<UTC>/.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
out=$here/../results/vla-kernel/$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$out"
export QEMU_LD_PREFIX=/usr/riscv64-linux-gnu

for build in rv64-default rv64-nozvfh; do
  "$here/build.sh" "$build" > "$out/build-$build.txt"
  cp ~/build/vla-$build/vla_q8.dis "$out/vla_q8-$build.dis"
done

# Zfh/Zvfh-freedom is guaranteed by -march=rv64gcv (the assembler rejects them) and shown by
# the runs below on a CPU without Zvfh/Zvfhmin; this grep is only a quick extra look.
if grep -E '\b(flh|fsh|fcvt\.[a-z]+\.h|fcvt\.h\.[a-z]+|vfwcvt\.f\.f\.v|vfncvt\.f\.f\.w)\b' "$out/vla_q8-rv64-default.dis"; then
  echo "FP16 instruction found in kernel object" | tee "$out/fp16-check.txt"
else
  echo "no scalar FP16 or FP16<->FP32 vector conversion instructions in vla_q8.o" | tee "$out/fp16-check.txt"
fi

status=0
for vlen in 128 256 512 1024; do
  for build in rv64-default rv64-nozvfh; do
    if [ "$build" = rv64-default ]; then
      cpu="rv64,v=true,vlen=$vlen,zfh=true,x-zvfh=true"
    else
      cpu="rv64,v=true,vlen=$vlen,zfh=true,x-zvfh=false,x-zvfhmin=false"
    fi
    log=$out/vlen$vlen-$build.txt
    echo "qemu_cpu: $cpu" > "$log"
    if qemu-riscv64 -cpu "$cpu" ~/build/vla-$build/harness 2>&1 | grep -v 'vector version' >> "$log"; then
      r=PASS
    else
      r=FAIL; status=1
    fi
    printf '%-5s VLEN=%-5s %-13s %s\n' "$r" "$vlen" "$build" "$(grep -E 'vla_q8 \(new\)' "$log" | sed 's/  */ /g')" | tee -a "$out/summary.txt"
  done
done
echo "results: $out"
exit $status
