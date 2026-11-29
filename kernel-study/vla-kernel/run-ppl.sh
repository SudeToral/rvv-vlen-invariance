#!/usr/bin/env bash
# Q4_0 / Q8_0 perplexity through the integration fork with full logs (review M2, 2026-11-08): saves the exact command,
# model sha256, the full debug log (GGML_LOG_LEVEL=debug prints one "repack tensor <name> with <type>_<layout>" line per
# repacked tensor; llama-perplexity also needs -v to pass debug lines), repack counts per layout and the model buffer sizes. Run inside the VM.
# usage: vla-kernel/run-ppl.sh MODEL   (env CELLS, default "128:0:1 128:0:0 256:1:force 256:1:1" = VLEN:ZVFH:GGML_VLA_Q8)
#        VLA_Q8_SCALES=fp32: FP32-scale layouts (default since 2026-11-08: FP16 scales)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
model=$1
out=$here/../results/vla-ppl/$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$out"
Q=~/src/qemu-plugins/qemu-8.2.2+ds/build/qemu-riscv64
export QEMU_LD_PREFIX=/usr/riscv64-linux-gnu
# text: the first 6000 B of the pinned upstream README (as in evidence/integration-2026-11-07)
head -c 6000 "$here/../workspace/llama-upstream/README.md" > "$out/input.txt"
{
  echo "model: $model"
  echo "model sha256: $(sha256sum "$model" | cut -d' ' -f1)"
  echo "input sha256: $(sha256sum "$out/input.txt" | cut -d' ' -f1)"
  echo "fork: $(git -C "$here/../workspace/llama-vla" rev-parse HEAD), dirty files: $(git -C "$here/../workspace/llama-vla" status --short | wc -l)"
  echo "qemu: $Q"
} > "$out/info.txt"
git -C "$here/../workspace/llama-vla" diff > "$out/fork.diff"
for cell in ${CELLS:-128:0:1 128:0:0 256:1:force 256:1:1}; do
  IFS=: read -r vlen z mode <<< "$cell"
  if [ "$z" = 1 ]; then b=~/build/vla-int-default; cpu="rv64,v=true,vlen=$vlen,zfh=true,x-zvfh=true"
  else b=~/build/vla-int-nozvfh; cpu="rv64,v=true,vlen=$vlen,zfh=true,x-zvfh=false,x-zvfhmin=false"; fi
  name=vlen$vlen-zvfh$z-mode$mode
  cmd=(env GGML_LOG_LEVEL=debug GGML_VLA_Q8=$mode VLA_Q8_SCALES=${VLA_Q8_SCALES:-} "$Q" -cpu "$cpu" "$b/bin/llama-perplexity" -m "$model" -f "$out/input.txt" -c 128 --chunks 2 -t 4 -v)
  printf '%q ' "${cmd[@]}" > "$out/$name.cmd"; echo >> "$out/$name.cmd"
  echo "libggml-cpu.a sha256: $(sha256sum "$b/ggml/src/libggml-cpu.a" | cut -d' ' -f1)" >> "$out/$name.cmd"
  "${cmd[@]}" > "$out/$name.log" 2>&1 || echo "exit $?" >> "$out/$name.log"
  {
    echo "== $name"
    echo "repacked tensors per layout:"; { grep -o 'repack tensor [^ ]* with [a-z0-9_]*' "$out/$name.log" || true; } | awk '{print $NF}' | sort | uniq -c
    echo "tensor types in the model file:"; grep -E 'llama_model_loader: - type' "$out/$name.log" || true
    grep -E 'model buffer size|REPACK' "$out/$name.log" | grep -v 'repack tensor' || true
    grep -E 'Final estimate' "$out/$name.log" || echo "no PPL"
  } | tee -a "$out/summary.txt"
done
echo "results: $out"
