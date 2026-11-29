#!/usr/bin/env bash
# Phase 2 (2026-11-19): native timing on the BSC HCA RISC-V nodes with llama-bench, built in the SAME build dir
# (~/build/vla-int-abl) as the golden logit-dump; libggml-cpu.a / libllama.a were not rebuilt (timestamps 2026-11-11).
# Configurations (env read once in ggml_cpu_init; see ARCHITECTURE.md):
#   off       GGML_VLA_Q8=0     GGML_RVV_DET=0                   upstream llama.cpp paths
#   kernel    GGML_VLA_Q8=force GGML_RVV_DET=0                   our integer-exact matrix kernel only, no contract
#   paths     GGML_VLA_Q8=force GGML_RVV_SEQK=1                  + R3/R5 paths, without R1/R2/R4 (cost ablation)
#   contract  GGML_VLA_Q8=force GGML_RVV_DET=1                   full contract
# Usage (on a compute node, in the bundle dir):  ./bench-native.sh TAG
# env CONFIGS (default "off kernel paths contract"), PP (512), TG (64), UB (n_ubatch, 128 as in the golden runs), REPS (5), THREADS ("1,4"), FA ("0,1"),
#     MODEL (./qwen2.5-0.5b-instruct-q8_0.gguf), ORDER=interleave|blocked (default interleave: round-robin over configs per rep
#     so slow drift such as thermal state hits all configs alike)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
model=${MODEL:-$here/qwen2.5-0.5b-instruct-q8_0.gguf}
bin=$here/llama-bench
out=$here/out/bench-$(date -u +%Y%m%dT%H%M%SZ)-$(hostname -s)${1:+-$1}
mkdir -p "$out"
export OMP_PROC_BIND=close OMP_PLACES=cores
{
  echo "host: $(hostname) ; date: $(date -u +%FT%TZ)"
  echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-)"
  echo "kernel: $(uname -r) ; affinity: $(taskset -pc $$ | cut -d: -f2-)"
  echo "slurm: job=${SLURM_JOB_ID:-none} partition=${SLURM_JOB_PARTITION:-none}"
  echo "governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo n/a) ; cur_freq_khz: $(cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq 2>/dev/null | sort -u | tr '\n' ' ')"
  echo "llama-bench sha256: $(sha256sum "$bin" | cut -d' ' -f1)"
  echo "model: $(basename "$model") sha256: $(sha256sum "$model" | cut -d' ' -f1)"
  echo "PP=${PP:-512} TG=${TG:-64} UB=${UB:-128} REPS=${REPS:-5} THREADS=${THREADS:-1,4} FA=${FA:-0,1} ORDER=${ORDER:-interleave} OMP_PROC_BIND=$OMP_PROC_BIND OMP_PLACES=$OMP_PLACES"
  echo "ldd:"; ldd "$bin" | sed 's/^/  /'
} > "$out/info.txt"
cat "$out/info.txt"
envs() {
  case $1 in
    off)      echo "GGML_VLA_Q8=0 GGML_RVV_DET=0 GGML_RVV_SEQK=0" ;;
    kernel)   echo "GGML_VLA_Q8=force GGML_RVV_DET=0 GGML_RVV_SEQK=0" ;;
    paths)    echo "GGML_VLA_Q8=force GGML_RVV_DET=0 GGML_RVV_SEQK=1" ;;
    contract) echo "GGML_VLA_Q8=force GGML_RVV_DET=1 GGML_RVV_SEQK=0" ;;
    *) echo "unknown config $1" >&2; exit 2 ;;
  esac
}
run() {  # config rep
  local c=$1 r=$2
  # shellcheck disable=SC2046
  env $(envs "$c") "$bin" -m "$model" -p "${PP:-512}" -n "${TG:-64}" -ub "${UB:-128}" -t "${THREADS:-1,4}" -fa "${FA:-0,1}" -r 1 \
      -o jsonl >> "$out/$c.jsonl" 2>> "$out/$c.err"
  echo "$(date -u +%T) $c rep $r done" | tee -a "$out/progress.txt"
}
cfgs=${CONFIGS:-off kernel paths contract}
if [ "${ORDER:-interleave}" = interleave ]; then
  for r in $(seq 1 "${REPS:-5}"); do for c in $cfgs; do run "$c" "$r"; done; done
else
  for c in $cfgs; do for r in $(seq 1 "${REPS:-5}"); do run "$c" "$r"; done; done
fi
echo "results: $out"
