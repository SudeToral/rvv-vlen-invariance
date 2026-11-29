#!/usr/bin/env bash
# Cost of the reproducibility contract (2026-11-10, gate G2): dynamic instruction counts (kcount plugin) of one
# logit-dump run per cell, single thread (kcount's inline counters are exact only for one thread).
# usage: determinism/cost.sh MODEL   (inside the VM, after insn-count/build.sh or a kcount.c rebuild)
# env CELLS = space-separated VLEN:GGML_VLA_Q8:GGML_RVV_DET (Zvfh build, ub 128, t 1), N_GEN (default 8),
#     PROMPT_BYTES (default 500), PROMPT_SRC (default the pinned upstream README), N_CTX and LOGITS (passed through to
#     logit-dump; defaults 512, all), PAR (default 1), TAG
# Output: results/determinism-cost/<UTC>[-TAG]/<cell>/{cmd,log,kcount.txt,logits.f32,tokens.txt}, summary.txt
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
model=$1
out=$here/../results/determinism-cost/$(date -u +%Y%m%dT%H%M%SZ)${TAG:+-$TAG}
mkdir -p "$out"
Q=~/src/qemu-plugins/qemu-8.2.2+ds/build/qemu-riscv64
P=~/build/kcount/libkcount.so
b=${BUILD:-~/build/vla-int-default}
export QEMU_LD_PREFIX=/usr/riscv64-linux-gnu
head -c "${PROMPT_BYTES:-500}" "${PROMPT_SRC:-$here/../workspace/llama-upstream/README.md}" > "$out/prompt.txt"
# whole program + the functions whose code the contract changes + every vla_* and tinyBLAS_RVV function (matmul)
syms='*'
for s in ggml_vec_dot_f16 ggml_vec_dot_f32 ggml_vec_soft_max_f32 ggml_vec_cvar_f32 quantize_row_q8_0 \
  ggml_quantize_mat_q8_0_4x1 ggml_vec_dot_q8_0_q8_0 \
  $(riscv64-linux-gnu-nm "$b/logit-dump" | awk '/tinyBLAS_RVV/ || ($2 ~ /^[tT]$/ && $3 ~ /^vla_(gem[mv]_q8_0_q8_0|slices_m4|q8_ggml_gem|half|fp16_to_fp32)/) {print $3}'); do syms="$syms,sym=$s"; done
{
  echo "model sha256: $(sha256sum "$model" | cut -d' ' -f1)"
  echo "fork: $(git -C "${FORK:-$here/../workspace/llama-vla}" rev-parse HEAD), dirty files: $(git -C "${FORK:-$here/../workspace/llama-vla}" status --short | wc -l)"
  echo "logit-dump sha256: $(sha256sum "$b/logit-dump" | cut -d' ' -f1)"
  echo "libkcount sha256: $(sha256sum "$P" | cut -d' ' -f1)"
  echo "qemu: $Q; N_GEN=${N_GEN:-8}; ub 128; t 1; FA=${FA:-0}; N_CTX=${N_CTX:-512}; LOGITS=${LOGITS:-all}"
  echo "prompt: ${PROMPT_SRC:-README.md}, ${PROMPT_BYTES:-500} bytes, sha256 $(sha256sum "$out/prompt.txt" | cut -d' ' -f1)"
} > "$out/info.txt"
git -C "${FORK:-$here/../workspace/llama-vla}" diff > "$out/fork.diff"
run_cell() {
  IFS=: read -r vlen mode det <<< "$1"
  name=vlen$vlen-mode$mode-det$det
  mkdir -p "$out/$name"
  cmd=(env GGML_VLA_Q8=$mode GGML_RVV_DET=$det FA=${FA:-0} HASH=0 "$Q" -cpu "rv64,v=true,vlen=$vlen,zfh=true,x-zvfh=true"
       -plugin "$P,sym=$syms" -d plugin -D "$out/$name/kcount.txt"
       "$b/logit-dump" "$model" "$out/prompt.txt" "$out/$name" 128 1 "${N_GEN:-8}")
  printf '%q ' "${cmd[@]}" > "$out/$name/cmd"; echo >> "$out/$name/cmd"
  "${cmd[@]}" > "$out/$name/log" 2>&1 || echo "exit $?" >> "$out/$name/log"
  echo "$name: logits sha256 $(sha256sum "$out/$name/logits.f32" 2>/dev/null | cut -c1-16) $(grep 'sym=\* ' "$out/$name/kcount.txt")" | tee -a "$out/summary.txt"
}
for cell in ${CELLS:-128:force:0 128:force:1}; do
  while [ "$(jobs -rp | wc -l)" -ge "${PAR:-1}" ]; do wait -n; done
  run_cell "$cell" &
done
wait
echo "results: $out"
