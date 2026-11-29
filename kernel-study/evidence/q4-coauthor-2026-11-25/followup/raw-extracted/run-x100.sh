#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
mode=${1:?usage: run-x100.sh A|B MODEL OUT [338903_BUNDLE]}
model=$(realpath "${2:?missing model}")
out=$(realpath -m "${3:?missing output directory}")
test "$(uname -m)" = riscv64
: "${SLURM_JOB_ID:?Run inside an X100 Slurm allocation}"
mkdir "$out"
exec > >(tee "$out/run.log") 2>&1
exec 3>"$out/commands.sh"

record() {
    printf '%q ' "$@" >&3
}

check_original() {
    local manifest=$1 directory=$2 file=$3
    local checksum
    checksum=$(awk -v file="$file" '$2 == file { print $1 }' "$manifest")
    test -n "$checksum"
    printf '%s  %s\n' "$checksum" "$directory/$file" | sha256sum --check
}

{
    hostname
    uname -a
    lscpu
    lscpu -e
    taskset -pc $$
    printf 'SLURM_JOB_ID=%s\n' "$SLURM_JOB_ID"
    for cpu in 0 1 2 3; do
        for attribute in topology/cluster_id topology/cluster_cpus_list cpufreq/scaling_governor cpufreq/scaling_cur_freq; do
            path="/sys/devices/system/cpu/cpu$cpu/$attribute"
            if [[ -r $path ]]; then
                printf '%s %s\n' "$path" "$(cat "$path")"
            fi
        done
    done
} > "$out/info.txt"
printf '%s  %s\n' 7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed "$model" | sha256sum --check
taskset -c 0 true
printf 'run\tsha256_prefix\tsha256\texpected\tresult\n' > "$out/identity.tsv"

identity() {
    local destination=$out/$1 expected=$2
    shift 2
    mkdir "$destination"
    record "$@"
    printf ' >%q 2>%q\n' "$destination/stdout.txt" "$destination/stderr.txt" >&3
    "$@" > "$destination/stdout.txt" 2> "$destination/stderr.txt"
    local checksum verdict=match
    checksum=$(sha256sum "$destination/logits.f32")
    checksum=${checksum%% *}
    if [[ $checksum != "$expected"* ]]; then
        verdict=mismatch
    fi
    printf '%s\t%s\t%s\t%s\t%s\n' "${destination##*/}" "${checksum:0:16}" "$checksum" "$expected" "$verdict" | tee -a "$out/identity.tsv"
    if [[ $verdict = mismatch ]]; then
        return 42
    fi
}

case "$mode" in
    A)
        tiled=$(realpath "${4:?missing 338903 bundle}")
        taskset -c 0-3 python3 -c 'import os; assert os.sched_getaffinity(0) == {0, 1, 2, 3}'
        python3 -c 'from pathlib import Path; ids = [Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/cluster_id") for cpu in range(4)]; assert not all(p.is_file() for p in ids) or len({p.read_text() for p in ids}) == 1'
        for file in prompt.txt baseline/logit-dump candidate/logit-dump; do
            check_original "$here/SHA256SUMS.338903" "$tiled" "$file"
        done
        for cell in '128 4 0 debace8829e781b6' '1 4 0 debace8829e781b6' '128 4 1 667cce30ffbeb2bb' '128 1 0 debace8829e781b6'; do
            read -r ub threads fa expected <<< "$cell"
            cpus=0-3
            if [[ $threads = 1 ]]; then cpus=0; fi
            for build in baseline candidate; do
                run=$ub-$threads-$fa-$build
                identity "$run" "$expected" taskset -c "$cpus" env \
                    -u VLA_Q4_ACC16 -u VLA_Q8_SCALES -u GGML_RVV_SEQK \
                    GGML_VLA_Q8=force GGML_RVV_DET=1 FA="$fa" HASH=0 \
                    "$tiled/$build/logit-dump" "$model" "$tiled/prompt.txt" "$out/$run" "$ub" "$threads" 8
            done
        done
        ;;
    B)
        for file in prompt.txt baseline/llama-bench q4sched/llama-bench q4sched/logit-dump; do
            check_original "$here/SHA256SUMS.338895" "$here" "$file"
        done
        (cd "$here" && sha256sum --check SHA256SUMS.ablation)
        variants=(L S)
        if [[ ${4:-} = full ]]; then variants+=(q4sched); fi
        for build in "${variants[@]}"; do
            for rep in 1 2; do
                run=128-1-0-$build-$rep
                identity "$run" 277aa1b001f44cab2093a2b3e304704ba35e111949e017ccc131140b830e72cc \
                    taskset -c 0 env -u GGML_VLA_Q8 -u GGML_RVV_DET -u GGML_RVV_SEQK -u HASH \
                    -u DUMP_LAYERS -u DUMP_CALLS -u LOGITS -u N_CTX FA=0 \
                    "$here/$build/logit-dump" "$model" "$here/prompt.txt" "$out/$run" 128 1 8
            done
            bundle="$out/timing-input-$build"
            mkdir "$bundle"
            ln -s "$here/baseline" "$bundle/baseline"
            ln -s "$here/$build" "$bundle/q4sched"
            ln -s "$here/prompt.txt" "$here/paired-bench.py" "$bundle/"
            (cd "$bundle" && sha256sum baseline/llama-bench q4sched/llama-bench paired-bench.py prompt.txt > SHA256SUMS)
            command=(python3 "$here/run-silicon.py" timing "$bundle" "$model" "$out/timing-$build" --cpu 0)
            record "${command[@]}"
            printf '\n' >&3
            "${command[@]}"
        done
        ;;
    *)
        exit 2
        ;;
esac
