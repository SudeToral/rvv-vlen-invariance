#!/usr/bin/env bash
# Run-time audit of the reproducibility contract (2026-11-12): every executed RVV FP sum reduction, per function, under
# QEMU 10.1.2 with the rvvaudit plugin (see rvvaudit.c). One logit-dump run per cell, ub 128, 1 thread, same prompt and
# settings as run.sh, so the logit hash is comparable with the invariance runs.
# usage: determinism/audit.sh MODEL   (inside the VM; plugin: ~/build/kcount/librvvaudit.so)
# env CELLS = space-separated VLEN:GGML_VLA_Q8:GGML_RVV_DET:FA, N_GEN (default 8), PAR (default 1), BUILD, FORK, TAG
# Output: results/determinism-audit/<UTC>[-TAG]/<cell>/{cmd,log,audit.txt,logits.f32,tokens.txt}, summary.txt
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
model=$1
out=$here/../results/determinism-audit/$(date -u +%Y%m%dT%H%M%SZ)${TAG:+-$TAG}
mkdir -p "$out"
Q=~/src/qemu-new/qemu-10.1.2/build/qemu-riscv64
P=~/build/kcount/librvvaudit.so
b=${BUILD:-~/build/vla-int-abl}
export QEMU_LD_PREFIX=/usr/riscv64-linux-gnu
head -c "${PROMPT_BYTES:-500}" "$here/../workspace/llama-upstream/README.md" > "$out/prompt.txt"
{
  echo "model sha256: $(sha256sum "$model" | cut -d' ' -f1)"
  echo "fork: $(git -C "${FORK:-$here/../workspace/llama-vla-seqk}" rev-parse HEAD), dirty files: $(git -C "${FORK:-$here/../workspace/llama-vla-seqk}" status --short | wc -l)"
  echo "logit-dump sha256: $(sha256sum "$b/logit-dump" | cut -d' ' -f1)"
  echo "librvvaudit sha256: $(sha256sum "$P" | cut -d' ' -f1); rvvaudit.c sha256: $(sha256sum "$here/rvvaudit.c" | cut -d' ' -f1)"
  echo "qemu: $("$Q" --version | head -1); N_GEN=${N_GEN:-8}; ub 128; t 1; N_CTX=${N_CTX:-512}"
  echo "prompt sha256: $(sha256sum "$out/prompt.txt" | cut -d' ' -f1)"
} > "$out/info.txt"
cp "$here/rvvaudit.c" "$out/"
run_cell() {
  IFS=: read -r vlen mode det fa <<< "$1"
  name=vlen$vlen-mode$mode-det$det-fa$fa
  mkdir -p "$out/$name"
  cmd=(env GGML_VLA_Q8=$mode GGML_RVV_DET=$det FA=$fa HASH=0 "$Q" -cpu "rv64,v=true,vlen=$vlen,zfh=true,zvfh=true"
       -plugin "$P" -d plugin -D "$out/$name/audit.txt"
       "$b/logit-dump" "$model" "$out/prompt.txt" "$out/$name" 128 1 "${N_GEN:-8}")
  printf '%q ' "${cmd[@]}" > "$out/$name/cmd"; echo >> "$out/$name/cmd"
  "${cmd[@]}" > "$out/$name/log" 2>&1 || echo "exit $?" >> "$out/$name/log"
  echo "$name: logits sha256 $(sha256sum "$out/$name/logits.f32" 2>/dev/null | cut -c1-16) $(grep summary "$out/$name/audit.txt")" | tee -a "$out/summary.txt"
}
for cell in ${CELLS:-1024:force:1:0 1024:force:0:0}; do
  while [ "$(jobs -rp | wc -l)" -ge "${PAR:-1}" ]; do wait -n; done
  run_cell "$cell" &
done
wait
echo "results: $out"
