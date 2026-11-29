#!/usr/bin/env bash
# E5: build the quantizer range test against both pinned llama.cpp builds and run all parts at
# VLEN 128..1024, four runs in parallel. Run inside the Lima VM. Writes results/quant-range/<UTC>/.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
out=$here/../results/quant-range/$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$out"
export QEMU_LD_PREFIX=/usr/riscv64-linux-gnu

for build in rv64-default rv64-nozvfh; do
  "$here/build.sh" "$build" > "$out/build-$build.txt"
done

run() {
  local vlen=$1 build=$2 cpu log
  if [ "$build" = rv64-default ]; then
    cpu="rv64,v=true,vlen=$vlen,zfh=true,x-zvfh=true"
  else
    cpu="rv64,v=true,vlen=$vlen,zfh=true,x-zvfh=false,x-zvfhmin=false"
  fi
  log=$out/vlen$vlen-$build.txt
  echo "qemu_cpu: $cpu" > "$log"
  if qemu-riscv64 -cpu "$cpu" ~/build/qrange-$build/quant_range 2>&1 | grep -v 'vector version' >> "$log"; then
    echo "PASS  VLEN=$vlen $build" >> "$out/summary.txt"
  else
    echo "FAIL  VLEN=$vlen $build" >> "$out/summary.txt"
  fi
}

jobs=()
for vlen in 128 256 512 1024; do
  for build in rv64-default rv64-nozvfh; do
    run "$vlen" "$build" &
    jobs+=($!)
    if [ ${#jobs[@]} -ge 4 ]; then wait "${jobs[@]}"; jobs=(); fi
  done
done
wait
sort -o "$out/summary.txt" "$out/summary.txt"
cat "$out/summary.txt"
echo "results: $out"
! grep -q FAIL "$out/summary.txt"
