# Frozen silicon evidence (2026-11-24), for paper v7 sec:silicon, the abstract and the limitations

The raw logits.f32 files (~97 MB each) are NOT included. Their sha256 is in LOGITS-SHA256SUMS (paths relative to
kernel-study/results/). The full raw data stays in kernel-study/results/ (git-ignored) on the author's machine.

| Folder | What | Job / date |
|---|---|---|
| hw/20261119-phase1-identity | Qwen Q8 identity, X60 + X100 (VLEN 256), contract 10/10 | 337752 / 337757, 2026-11-19 |
| hw/bench | X100 llama-bench timing (Table V), 5 reps interleaved; summary-x100.csv | 2026-11-19/20 |
| hw/20261121-models2-identity | Qwen Q4 + Llama Q8 identity, X60 + X100, contract 12/12 | 2026-11-20 |
| hw/20261124-a100 | K3 A100 (VLEN 1024) probe + identity, contract 10/10 | 338870, 2026-11-24 |
| hw/20261124-a100-threads | per-thread placement under run_on_ai.sh (all on CPUs 8-15) + repeat hashes | 338873, 2026-11-24 |
| qemu-refs/*stock-vlen256* | stock QEMU 8.2.2 upstream references at VLEN 256 (3 models) | 2026-11-19/20 |
| qemu-refs/*stock-vlen1024* | stock QEMU 8.2.2 upstream at VLEN 1024 (3 models); differs from the A100 | 2026-11-24 |

Binary for all identity cells: logit-dump sha256 bad9a33ddad116c2... Prompt 02c6d746...
Predictions: kernel-study/hw/expected.txt and the a100.sbatch header (both written before the runs).
Scripts: kernel-study/hw/ (run-native.sh, a100.sbatch, threads-a100.sbatch, run_on_ai.sh, bench-native.sh,
summarize-bench.py, paired-bench.py) and kernel-study/conformance/run-model-fz.sh + q-stock-vlen1024.sh.
