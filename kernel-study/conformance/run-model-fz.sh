#!/usr/bin/env bash
# LEGAL-FUZZ VARIANT of determinism/run-fz.sh (2026-11-13, conformance worker): also records RVV_FUZZ_LEGAL / RVV_FUZZ_WIDE,
# default QEMU = the fuzz QEMU v2, results go to results/conformance/<UTC>-model-<TAG>.
# adds EXTRA_CPU (appended to -cpu, e.g. rvv_ta_all_1s=true,rvv_ma_all_1s=true) and records RVV_FUZZ_VL/RVV_FUZZ_SEED.
# Determinism audit runs (2026-11-09): one logit-dump run per cell, then bitwise comparison (compare.py).
# usage: determinism/run.sh MODEL   (inside the VM); then on the host: python3 -I determinism/compare.py RESULT_DIR
# env CELLS (default below) = space-separated VLEN:ZVFH:GGML_VLA_Q8:N_UBATCH:THREADS:HASH[:GGML_RVV_DET], N_GEN (default 16),
#     PROMPT_BYTES (default 500), PROMPT_SRC (prompt file, default the pinned upstream README; added 2026-11-12), FA (default 0), TAG (suffix of the result dir),
#     PAR (cells run concurrently, default 1; results do not depend on it), QEMU (qemu-riscv64 binary; default stock 8.2.2),
#     N_CTX (passed through to logit-dump, default 512), BUILD (Zvfh build dir, default ~/build/vla-int-default),
#     FORK (source tree recorded in info.txt, default workspace/llama-vla)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
model=$1
out=$here/../results/conformance/$(date -u +%Y%m%dT%H%M%SZ)-model${TAG:+-$TAG}
mkdir -p "$out"
Q=${QEMU:-~/src/qemu-fuzz/build/qemu-riscv64}
export QEMU_LD_PREFIX=/usr/riscv64-linux-gnu
head -c "${PROMPT_BYTES:-500}" "${PROMPT_SRC:-$here/../workspace/llama-upstream/README.md}" > "$out/prompt.txt"
{
  echo "model: $model"
  echo "model sha256: $(sha256sum "$model" | cut -d' ' -f1)"
  echo "prompt sha256: $(sha256sum "$out/prompt.txt" | cut -d' ' -f1)"
  echo "fork: ${FORK:-$here/../workspace/llama-vla} $(git -C "${FORK:-$here/../workspace/llama-vla}" rev-parse HEAD), dirty files: $(git -C "${FORK:-$here/../workspace/llama-vla}" status --short | wc -l), rvv-det.h sha256 $(sha256sum "${FORK:-$here/../workspace/llama-vla}/ggml/src/ggml-cpu/rvv-det.h" | cut -c1-16)"
  echo "fuzz: RVV_FUZZ_VL=${RVV_FUZZ_VL:-} RVV_FUZZ_SEED=${RVV_FUZZ_SEED:-} RVV_FUZZ_LEGAL=${RVV_FUZZ_LEGAL:-} RVV_FUZZ_WIDE=${RVV_FUZZ_WIDE:-} EXTRA_CPU=${EXTRA_CPU:-}"
  echo "qemu: $Q (sha256 $(sha256sum "$Q" | cut -c1-16)); N_CTX=${N_CTX:-512}; N_GEN=${N_GEN:-16} FA=${FA:-0}"
} > "$out/info.txt"
git -C "${FORK:-$here/../workspace/llama-vla}" diff > "$out/fork.diff"
run_cell() {
  IFS=: read -r vlen z mode ub th hash det <<< "$1"
  if [ "$z" = 1 ]; then b=${BUILD:-~/build/vla-int-default}; cpu="rv64,v=true,vlen=$vlen,zfh=true,x-zvfh=true"
  else b=~/build/vla-int-nozvfh; cpu="rv64,v=true,vlen=$vlen,zfh=true,x-zvfh=false,x-zvfhmin=false"; fi
  cpu="$cpu${EXTRA_CPU:+,$EXTRA_CPU}"
  name=vlen$vlen-zvfh$z-mode$mode-ub$ub-t$th-h$hash${det:+-det$det}
  mkdir -p "$out/$name"
  cmd=(env GGML_VLA_Q8=$mode GGML_RVV_DET=${det:-0} FA=${FA:-0} HASH=$hash "$Q" -cpu "$cpu" "$b/logit-dump" "$model" "$out/prompt.txt" "$out/$name" "$ub" "$th" "${N_GEN:-16}")
  printf '%q ' "${cmd[@]}" > "$out/$name/cmd"; echo >> "$out/$name/cmd"
  echo "logit-dump sha256: $(sha256sum "$b/logit-dump" | cut -d' ' -f1)" >> "$out/$name/cmd"
  s=$(date +%s)
  "${cmd[@]}" > "$out/$name/log" 2>&1 || echo "exit $?" >> "$out/$name/log"
  echo "$name: $(( $(date +%s) - s )) s, logits sha256 $(sha256sum "$out/$name/logits.f32" 2>/dev/null | cut -c1-16)" | tee -a "$out/summary.txt"
}
for cell in ${CELLS:-128:0:0:128:4:0 256:0:0:128:4:0 128:0:force:128:4:0 256:0:force:128:4:0}; do
  while [ "$(jobs -rp | wc -l)" -ge "${PAR:-1}" ]; do wait -n; done
  run_cell "$cell" &
done
wait
echo "results: $out"
