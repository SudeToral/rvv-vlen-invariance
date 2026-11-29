#!/bin/bash
# Run on one allowed X100 CPU inside a single exclusive Slurm job.
set -euo pipefail
model=${1:?usage: run-p2.sh MODEL [CPU]}
cpu=${2:-0}
sha256sum -c SHA256SUMS
printf '%s  %s\n' 7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed "$model" | sha256sum -c
out=out-p2-${SLURM_JOB_ID:-$(date -u +%Y%m%dT%H%M%SZ)}
mkdir "$out"
{
    hostname
    taskset -pc $$
    uname -a
} > "$out/info.txt"
for pair in 1 2 3; do
    order=(baseline q4sched)
    if (( pair % 2 == 0 )); then
        order=(q4sched baseline)
    fi
    for build in "${order[@]}"; do
        printf '%s %s\n' "$pair" "$build" >> "$out/pair-order.txt"
        taskset -c "$cpu" "./$build/decode-instructions" "$model" prompt.txt \
            > "$out/$pair-$build.json" 2> "$out/$pair-$build.stderr"
    done
done
python3 - "$out" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
print("pair,baseline_instructions,candidate_instructions,change_pct")
for pair in range(1, 4):
    baseline = json.loads((root / f"{pair}-baseline.json").read_text())
    candidate = json.loads((root / f"{pair}-q4sched.json").read_text())
    for field in ("prompt_tokens", "warmup_steps", "decode_steps"):
        if baseline[field] != candidate[field]:
            raise ValueError(f"Pair {pair} has different {field}")
    b, c = baseline["instructions"], candidate["instructions"]
    print(f"{pair},{b},{c},{100 * (c / b - 1):.4f}")
PY
