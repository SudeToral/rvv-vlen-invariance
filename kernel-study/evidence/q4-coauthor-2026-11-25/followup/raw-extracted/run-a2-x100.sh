#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
model=$(realpath "${1:?usage: run-a2-x100.sh MODEL OUT 338903_BUNDLE}")
out=$(realpath -m "${2:?missing output directory}")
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

tiled=$(realpath "${3:?missing 338903 bundle}")
taskset -c 0-3 python3 -c 'import os; assert os.sched_getaffinity(0) == {0, 1, 2, 3}'
python3 -c 'from pathlib import Path; ids = [Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/cluster_id") for cpu in range(4)]; assert not all(p.is_file() for p in ids) or len({p.read_text() for p in ids}) == 1'
for file in prompt.txt baseline/logit-dump candidate/logit-dump; do
    check_original "$here/SHA256SUMS.338903" "$tiled" "$file"
done

printf 'cell\tbaseline_prefix\tcandidate_prefix\tbaseline_sha256\tcandidate_sha256\tresult\n' > "$out/identity.tsv"
printf 'run\tsha256\n' > "$out/run-hashes.tsv"

failed=0
for cell in '128 4 0' '1 4 0' '128 4 1' '128 1 0'; do
    read -r ub threads fa <<< "$cell"
    cpus=0-3
    if [[ $threads = 1 ]]; then cpus=0; fi
    hashes=()
    for build in baseline candidate; do
        destination="$out/$ub-$threads-$fa-$build"
        mkdir "$destination"
        command=(taskset -c "$cpus" env
            -u VLA_Q4_ACC16 -u VLA_Q8_SCALES -u GGML_RVV_SEQK
            GGML_VLA_Q8=force GGML_RVV_DET=1 FA="$fa" HASH=0
            "$tiled/$build/logit-dump" "$model" "$tiled/prompt.txt" "$destination" "$ub" "$threads" 8)
        record "${command[@]}"
        printf ' >%q 2>%q\n' "$destination/stdout.txt" "$destination/stderr.txt" >&3
        "${command[@]}" > "$destination/stdout.txt" 2> "$destination/stderr.txt"
        test -s "$destination/logits.f32"
        checksum=$(sha256sum "$destination/logits.f32")
        checksum=${checksum%% *}
        hashes+=("$checksum")
        printf '%s\t%s\n' "${destination##*/}" "$checksum" >> "$out/run-hashes.tsv"
    done
    verdict=match
    if [[ ${hashes[0]} != "${hashes[1]}" ]]; then
        verdict=mismatch
        failed=1
    fi
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$ub-$threads-$fa" "${hashes[0]:0:16}" "${hashes[1]:0:16}" "${hashes[0]}" "${hashes[1]}" "$verdict" | tee -a "$out/identity.tsv"
done
if (( failed )); then exit 42; fi
