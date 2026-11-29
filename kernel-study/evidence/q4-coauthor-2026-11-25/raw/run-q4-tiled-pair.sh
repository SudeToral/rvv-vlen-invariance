#!/usr/bin/env bash
# Run from the prepared silicon bundle on an allocated Linux RVV node.
set -euo pipefail

mode=${1:?usage: run-q4-tiled-pair.sh identity|all MODEL OUTPUT CPU}
case "$mode" in
    identity|all) ;;
    *) echo "Expected identity or all" >&2; exit 2 ;;
esac
model=$(realpath "${2:?missing model}")
out=$(realpath -m "${3:?missing output directory}")
cpu=${4:?missing CPU number}
[[ "$cpu" =~ ^[0-9]+$ ]] || { echo "Specify a single CPU number" >&2; exit 2; }
cd "$(dirname -- "${BASH_SOURCE[0]}")"
sha256sum --check SHA256SUMS
echo "7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed  $model" | sha256sum --check -
taskset -c "$cpu" true
mkdir "$out"
{
    uname -a
    lscpu -e
    taskset -pc $$
    echo "CPU=$cpu SLURM_JOB_ID=${SLURM_JOB_ID:-none}"
    cat "/sys/devices/system/cpu/cpu$cpu/cpufreq/scaling_governor" 2>/dev/null || true
} > "$out/info.txt"
exec 3>"$out/commands.sh"
run() {
    local cmd=(taskset -c "$cpu" env -u HASH -u DUMP_LAYERS -u DUMP_CALLS -u LOGITS -u N_CTX
        -u VLA_Q8_CACHE -u VLA_Q8_WIDE -u VLA_Q8_PSUM
        GGML_VLA_Q8=force GGML_RVV_DET=0 GGML_RVV_SEQK=0 VLA_Q4_ACC16=1 VLA_Q8_SCALES=fp16 FA=0 "$@")
    printf '%q ' "${cmd[@]}" >&3
    printf '\n' >&3
    "${cmd[@]}"
}

variants=(baseline candidate)
for ubatch in 128 1; do
    for rep in 1 2; do
        for variant in "${variants[@]}"; do
            cell="$out/identity-ub$ubatch-$variant-$rep"
            mkdir "$cell"
            run "./$variant/logit-dump" "$model" prompt.txt "$cell" "$ubatch" 1 8 \
                > "$cell/stdout.txt" 2> "$cell/stderr.txt"
            grep -q 'with q4_0_64x1' "$cell/stderr.txt"
            read -r _ n_prompt _ n_gen _ n_vocab _ < "$cell/tokens.txt"
            [[ "$n_prompt" -gt 0 && "$n_gen" -eq 8 && "$n_vocab" -gt 0 ]]
            [[ $(wc -c < "$cell/logits.f32") -eq $(( 4 * (n_prompt + n_gen) * n_vocab )) ]]
            reference="$out/identity-ub$ubatch-baseline-1"
            cmp "$reference/tokens.txt" "$cell/tokens.txt"
            cmp "$reference/logits.f32" "$cell/logits.f32"
        done
    done
done
sha256sum "$out"/identity-*/{tokens.txt,logits.f32} > "$out/identity.sha256"
echo "Identity passed at ubatch 128 and 1. Results in $out"
[[ "$mode" == all ]] || exit 0

for variant in "${variants[@]}"; do
    run "./$variant/llama-bench" -m "$model" -p 0 -n 1 -d 0 -t 1 -ub 128 \
        -fa 0 -ngl 0 -r 1 -o jsonl --verbose > "$out/$variant-route.jsonl" 2> "$out/$variant-route.stderr"
    grep -q 'with q4_0_64x1' "$out/$variant-route.stderr"
done

for pair in {1..12}; do
    if (( pair % 2 )); then
        order=(baseline candidate)
    else
        order=(candidate baseline)
    fi
    for variant in "${order[@]}"; do
        sample="$out/pair-$pair-$variant"
        run "./$variant/llama-bench" -m "$model" -p 0 -n 64 -d 0 -t 1 -ub 128 \
            -fa 0 -ngl 0 -r 1 -o jsonl > "$sample.jsonl" 2> "$sample.stderr"
        python3 - "$sample.jsonl" <<'PY'
import json
from pathlib import Path
import sys

record = json.loads(Path(sys.argv[1]).read_text())
expected = dict(n_prompt=0, n_gen=64, n_depth=0, n_threads=1, n_ubatch=128,
                flash_attn=0, n_gpu_layers=0)
if any(record.get(key) != value for key, value in expected.items()):
    raise SystemExit(f"Unexpected workload in {sys.argv[1]}")
if record["samples_ns"] != [record["avg_ns"]] or record["avg_ns"] <= 0:
    raise SystemExit(f"Expected one positive timing sample in {sys.argv[1]}")
PY
        cat "$sample.jsonl" >> "$out/$variant.jsonl"
    done
    echo "Pair $pair complete"
done
python3 -I paired-bench.py "$out/baseline.jsonl" "$out/candidate.jsonl" --csv "$out/paired.csv"
