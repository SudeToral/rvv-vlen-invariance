#!/usr/bin/env bash
# Run the dispatch probe over the build × QEMU CPU × model × phase matrix.
# Run inside the Lima VM from kernel-study/. Writes results/dispatch/<UTC timestamp>/.
#
# usage: dispatch-probe/run-matrix.sh [PARALLEL]     (default 4 concurrent QEMU runs)
set -euo pipefail

parallel=${1:-4}
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/.." && pwd)
models=$root/workspace/models/qwen2.5-0.5b-instruct
out=$root/results/dispatch/$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$out"

zvfh=zfh=true,x-zvfh=true
# cell name | build dir | QEMU CPU | extra llama-bench args
cat > "$out/cells.txt" <<EOF
default-v256zvfh|rv64-default|rv64,v=true,vlen=256,$zvfh|
default-v128zvfh|rv64-default|rv64,v=true,vlen=128,$zvfh|
default-v512zvfh|rv64-default|rv64,v=true,vlen=512,$zvfh|
default-v256zvfh-repack0|rv64-default|rv64,v=true,vlen=256,$zvfh|--repack 0
nozvfh-v256|rv64-nozvfh|rv64,v=true,vlen=256,zfh=true|
norepack-v256zvfh|rv64-norepack|rv64,v=true,vlen=256,$zvfh|
EOF

# phase | llama-bench args; prompt = one 128-token batch, decode = one token
phases="pp128|-p 128 -n 0
tg1|-p 0 -n 1"

jobs=$out/jobs.txt
: > "$jobs"
while IFS='|' read -r cell build cpu extra; do
  for quant in q4_0 q8_0; do
    printf '%s\n' "$phases" | while IFS='|' read -r phase pargs; do
      name=$quant-$cell-$phase
      echo "$name|$build|$cpu|-m $models/qwen2.5-0.5b-instruct-$quant.gguf -t 1 -r 1 --no-warmup -b 128 -ub 128 $pargs $extra" >> "$jobs"
    done
  done
done < "$out/cells.txt"

{
  echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "qemu: $(qemu-riscv64 --version | head -1)"
  echo "gdb: $(gdb-multiarch --version | head -1)"
  echo "source: $(git -C "$root/workspace/llama-upstream" rev-parse HEAD)"
  for b in rv64-default rv64-nozvfh rv64-norepack; do
    echo "$b: $(sha256sum ~/build/$b/bin/llama-bench | cut -d' ' -f1)"
    grep -E '^(GGML_CPU_REPACK|GGML_RV_ZVFH|GGML_RV_ZFH|GGML_LLAMAFILE|CMAKE_BUILD_TYPE):' ~/build/$b/CMakeCache.txt | sed 's/^/  /'
  done
  (cd "$models" && sha256sum ./*.gguf)
} > "$out/environment.txt"

run_one() {
  IFS='|' read -r name build cpu args <<EOF
$1
EOF
  start=$(date +%s)
  # shellcheck disable=SC2086
  "$here/run-probe.sh" "$out/$name.jsonl" "$cpu" 1000 ~/build/$build/bin/llama-bench $args \
    > "$out/$name.log" 2>&1 || true
  echo "$name done in $(( $(date +%s) - start ))s: $(grep -h 'probe:' "$out/$name.log" || echo 'NO PROBE OUTPUT')"
}
export out here
export -f run_one
tr '\n' '\0' < "$jobs" | xargs -0 -P "$parallel" -I{} bash -c 'run_one "$1"' _ {}

python3 "$here/summarize.py" "$out"/*.jsonl --csv "$out/summary.csv" > "$out/summary.tsv"
echo "results: $out"
