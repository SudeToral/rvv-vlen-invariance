#!/usr/bin/env bash
# Accuracy oracle runs (2026-11-12, plan item (e)): one logit-dump-oracle run per cell with DUMP_LAYERS/DUMP_CALLS,
# then on the host: python3 -I determinism/oracle.py MODEL OUT.csv RESULT_DIR/*/
# usage: determinism/oracle.sh MODEL   (inside the VM)
# env CELLS = space-separated VLEN:GGML_VLA_Q8:GGML_RVV_DET:FA (Zvfh, ub 128, t 1), DUMP_LAYERS (default 0,11,23),
#     DUMP_CALLS (default 0,2 = first 128-token prompt chunk and the first decode step of the 152-token prompt),
#     N_GEN (default 1), PROMPT_BYTES (default 500, pinned README), PAR (default 2), TAG
#     BUILD (default ~/build/vla-int-abl; needs BUILD/logit-dump-oracle, built from logit-dump.cpp with DUMP support)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
model=$1
out=$here/../results/oracle/$(date -u +%Y%m%dT%H%M%SZ)${TAG:+-$TAG}
mkdir -p "$out"
Q=~/src/qemu-plugins/qemu-8.2.2+ds/build/qemu-riscv64
b=${BUILD:-~/build/vla-int-abl}
export QEMU_LD_PREFIX=/usr/riscv64-linux-gnu
head -c "${PROMPT_BYTES:-500}" "$here/../workspace/llama-upstream/README.md" > "$out/prompt.txt"
{
  echo "model sha256: $(sha256sum "$model" | cut -d' ' -f1)"
  echo "logit-dump-oracle sha256: $(sha256sum "$b/logit-dump-oracle" | cut -d' ' -f1); logit-dump.cpp sha256: $(sha256sum "$here/logit-dump.cpp" | cut -c1-16)"
  echo "fork: $(git -C "${FORK:-$here/../workspace/llama-vla-seqk}" rev-parse HEAD), dirty files: $(git -C "${FORK:-$here/../workspace/llama-vla-seqk}" status --short | wc -l)"
  echo "qemu: $Q; ub 128; t 1; N_GEN=${N_GEN:-1}; DUMP_LAYERS=${DUMP_LAYERS:-0,11,23}; DUMP_CALLS=${DUMP_CALLS:-0,2}"
} > "$out/info.txt"
run_cell() {
  IFS=: read -r vlen mode det fa <<< "$1"
  name=vlen$vlen-mode$mode-det$det-fa$fa
  mkdir -p "$out/$name"
  cmd=(env GGML_VLA_Q8=$mode GGML_RVV_DET=$det FA=$fa DUMP_LAYERS=${DUMP_LAYERS:-0,11,23} DUMP_CALLS=${DUMP_CALLS:-0,2}
       "$Q" -cpu "rv64,v=true,vlen=$vlen,zfh=true,x-zvfh=true" "$b/logit-dump-oracle" "$model" "$out/prompt.txt" "$out/$name" 128 1 "${N_GEN:-1}")
  printf '%q ' "${cmd[@]}" > "$out/$name/cmd"; echo >> "$out/$name/cmd"
  s=$(date +%s)
  "${cmd[@]}" > "$out/$name/log" 2>&1 || echo "exit $?" >> "$out/$name/log"
  echo "$name: $(( $(date +%s) - s )) s, logits sha256 $(sha256sum "$out/$name/logits.f32" 2>/dev/null | cut -c1-16), dump $(du -sh "$out/$name/dump" | cut -f1)" | tee -a "$out/summary.txt"
}
for cell in ${CELLS:-128:0:0:0 1024:force:1:0}; do
  while [ "$(jobs -rp | wc -l)" -ge "${PAR:-2}" ]; do wait -n; done
  run_cell "$cell" &
done
wait
echo "results: $out"
