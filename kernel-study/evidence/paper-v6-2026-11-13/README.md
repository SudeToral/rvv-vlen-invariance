# Evidence freeze for paper v6 (2026-11-13)

This folder freezes the evidence behind `paper/main.tex` as of 2026-11-13. That version is the jury-v5 fixes plus the
conformance suite; copies of the source and PDF are in `paper/`.

The raw result folders total about 25 GB, so they are **not** copied:
- `cited-result-dirs.txt` lists the 99 result folders the paper's comments cite.
- `RESULTS-SHA256SUMS` holds the SHA-256 of every file in them (6040 files, paths relative to `kernel-study/`).

Copied here:
- `raw/`: their small summary files (summary*, info.txt, *.csv, runs.txt, prompt.txt, fork.diff, log.txt) at the same relative paths;
- `paper/data/`: the CSVs behind the tables and figures;
- `src/`: the tools and the contract source.

Check the raw data with `cd kernel-study && shasum -a 256 -c evidence/paper-v6-2026-11-13/RESULTS-SHA256SUMS`.

## Claims -> evidence (paper section: data; JOURNAL entry)

**Invariance (V-A)**
- Table tab:inv:
  - results/determinism/20261110T190933Z-seqk-val, 20261111T080657Z-sk-qwen8-a, *-sk-qwen8-tree*;
  - 20261111T105200Z-detfa-val and the q13 cells (20261112T10*);
  - upstream: 20261109T190055Z-pilot2-zvfh, 20261109T214632Z-b0-batch-det, 20261110T115700Z-rqd5-tree, 20261110T13*-base-*.
- Other models: results/determinism/*-sk-qwen4, *-sk-llama8*, 20261112T104417Z-dfa-qwen4, 20261112T105012Z-dfa-llama8.
- Text divergence, 10 prompts: paper/data/prompts.csv; results/determinism/20261112T*-pr-* (q14; JOURNAL 2026-11-12 ~21:40).
- Accuracy oracle: paper/data/oracle.csv; results/oracle/20261112T141420Z-q17, 20261112T194510Z-q17b-fa (JOURNAL 2026-11-12 ~21:05, 2026-11-13 01:35).
- **Validation table tab:val:**
  - pairwise QEMU: the tree cells above;
  - fuzz, per-execution tree: results/determinism/*-fz-* (q15; JOURNAL 2026-11-13 04:15);
  - fuzz, legal tree and wide nodes: results/conformance/*-model-legal-*, *-model-wide (C-4; JOURNAL 2026-11-13 17:45);
  - audit: results/determinism-audit/20261112T111654Z-a1 and *-a2-vlwin;
  - conformance suite: results/conformance/20261113T131518Z (summary.csv, mutants.csv, audit/; C-2);
  - numpy spec: results/spec/*.csv (JOURNAL 2026-11-13 ~10:50);
  - cross-ISA: JOURNAL 2026-11-13 16:20.

**Price (V-B)**
- Qwen cost and ablation: results/determinism-cost/*-w1*, *-abl-* (q11/q12).
- Llama cost: paper/data/cost-llama.csv; results/determinism-cost/20261113T*-lab-* (q16/q16b).
- R1 price: results/conformance/20261113T131705Z-r1price/r1price.csv (C-3).

**Limitations**
- R5 with DV % 4 != 0: JOURNAL 2026-11-13 16:15.
- The +-0 FA corner: results/conformance/20261113T132235Z-fa-zero-probe (C-5).
- The discarded vfredusum in F32 sgemm: JOURNAL 2026-11-13 16:46.

## Sources (src/)
- **determinism/:** logit-dump.cpp, run.sh, run-fz.sh, oracle.{sh,py}, spec.py, rvvaudit.c, qemu-fuzz-patch.py, prompts_table.py.
- **conformance/:** the suite (see its NOTES.md).
- **fork/:** rvv-det.h, fork.diff (the diff of the fork against BASE_COMMIT) and the VLA kernel sources.

## Versions
- Fork base: llama.cpp 31385c9c (fork.diff on top).
- Compiler: riscv64-linux-gnu-gcc/g++ 14.2.
- QEMU:
  - 8.2.2 tree, with the plugins;
  - 10.1.2;
  - fuzz QEMU (patched 8.2.2; v2 sha 0af243ce).
- The SHA-256 of each binary is recorded in the info.txt of each run.
