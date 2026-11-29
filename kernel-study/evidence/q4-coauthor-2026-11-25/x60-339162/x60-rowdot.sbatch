#!/usr/bin/env bash
#SBATCH --job-name=q4-x60-tg64
#SBATCH --partition=bananaf3
#SBATCH --nodelist=bananaf3-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --exclusive
#SBATCH --time=01:00:00
#SBATCH --output=slurm-x60-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
model=$(realpath "$1")
case "$2" in
    full) variants=(q4sched) ;;
    schedule) variants=(S) ;;
    both) variants=(q4sched S) ;;
    *) printf 'Usage: sbatch x60-rowdot.sbatch MODEL full|schedule|both\n' >&2; exit 2 ;;
esac
cpu=0
out="$PWD/out-X60-$SLURM_JOB_ID"
mkdir "$out"
exec 3>"$out/commands.sh"

record_cpu() {
    printf '\nUTC %s\n' "$(date -u +%FT%TZ)"
    hostname
    uname -a
    taskset -pc $$
    lscpu -e
    for key in topology/cluster_id topology/cluster_cpus_list cpufreq/scaling_governor cpufreq/scaling_cur_freq; do
        path="/sys/devices/system/cpu/cpu$cpu/$key"
        if [[ -r "$path" ]]; then printf '%s %s\n' "$path" "$(cat "$path")"; fi
    done
}

record_cpu > "$out/info-before.txt"
test "$(hostname -s)" = bananaf3-1
test "$(uname -m)" = riscv64
taskset -c "$cpu" true

manifest=SHA256SUMS.338895
awk '$2 == "run-silicon.py" || $2 == "paired-bench.py"' "$manifest" > "$out/runner.sha256"
test "$(wc -l < "$out/runner.sha256")" -eq 2
sha256sum -c "$out/runner.sha256"

for variant in "${variants[@]}"; do
    label=full
    candidate_manifest="$manifest"
    if [[ "$variant" = S ]]; then
        label=schedule
        candidate_manifest=SHA256SUMS.ablation
    fi

    inputs="$out/input-$label"
    mkdir -p "$inputs/baseline" "$inputs/q4sched"
    ln -s "$PWD/baseline/llama-bench" "$inputs/baseline/llama-bench"
    ln -s "$PWD/$variant/llama-bench" "$inputs/q4sched/llama-bench"
    ln -s "$PWD/paired-bench.py" "$inputs/paired-bench.py"

    {
        awk '$2 == "baseline/llama-bench" || $2 == "paired-bench.py"' "$manifest"
        awk -v binary="$variant/llama-bench" '$2 == binary {print $1 "  q4sched/llama-bench"}' "$candidate_manifest"
    } > "$inputs/SHA256SUMS"
    test "$(wc -l < "$inputs/SHA256SUMS")" -eq 3
    (cd "$inputs" && sha256sum -c SHA256SUMS)
    cp "$inputs/SHA256SUMS" "$out/$label-inputs.sha256"

    command=(python3 "$PWD/run-silicon.py" timing "$inputs" "$model"
        "$out/timing-$label" --cpu "$cpu" --pairs 12 --threads 1 --prompt 0 --gen 64 --depth 0)
    printf '%q ' "${command[@]}" >&3
    printf '\n' >&3
    "${command[@]}"
    record_cpu > "$out/info-after-$label.txt"
done
