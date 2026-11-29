# From Batch Invariance to Vector-Length Invariance: Bit-Reproducible LLM Inference on RISC-V Vectors

Artifact repository for the HiPEAC Student Challenge 2027 (Option C) report by Sude Toral, Duygu Başeğmez and
İlker Uluseri (Izmir Institute of Technology).

The report is `paper/main.pdf` (source `paper/main.tex`). The code changes are collected in [`code/`](code/README.md),
with a table that maps each design rule to the code that implements it. The rest of the repository holds the
measurement scripts and frozen copies of the evidence behind every number in the report.

## Overview

**Goal.** One reference logit file per model and input that every RVV 1.0 core reproduces, without giving up vector
parallelism (report Sec. I).

**Problem.** With FP16 vector arithmetic (Zvfh), the same upstream llama.cpp binary produced different logits at each
of VLEN 128, 256, 512 and 1024, and different greedy text for eight of ten prompts (Fig. 1). We traced this to
floating-point addition order, activation rounding and kernel selection (Sec. III, Table I).

**Method.** Fix each output's arithmetic order and vectorize across independent outputs, so that wider vectors compute
more outputs at once without changing any output's sums. Five rules (R1 to R5) implement this in llama.cpp behind
`GGML_RVV_DET=1`, and a VLEN-agnostic tiled weight kernel keeps matrix products fast (Sec. IV; [`code/`](code/README.md)).

**Obstacles and how we handled them.**
- Legal RVV implementations may choose different reduction trees and vector lengths. We built an alternate-tree QEMU
  and a fuzzing QEMU to exercise those choices, and a kernel conformance suite with deliberately broken mutants
  (Sec. V-B, Table III).
- Our first designs were too slow: capping attention at VLEN-128 lanes added 47% instructions, and always taking the
  per-query attention route added 238%. One FMA chain per output (R3) and the tiled attention path (R5) replaced them
  (Sec. V-C, Table IV).
- We started with emulators only. The expected logit hashes were written down before the runs on SpacemiT X60, X100
  (VLEN 256) and A100 (VLEN 1024) cores at the Barcelona Supercomputing Center (Sec. V-E).
- Decode speed on the X60 changed 3.2x with the context size in upstream's kernel, so X100 is the timing platform
  (Sec. V-E).
- To show that speed-ups keep the output bits, each schedule change was timed in paired AB/BA runs and its logits
  were compared bit for bit with its baseline and, for the tiled kernel, with the contract's reference files (Sec. V-F).

**Why it works.**
- The same binary produced one logit file per flash-attention setting across VLEN 128 to 1024 in QEMU, batch sizes,
  thread counts, kernels and reduction trees; three physical cores reproduced it (Sec. V-A, V-E).
- The ordering rules added at most 0.015% dynamic instructions on the same kernel paths (Sec. V-C).
- Recomputed in FP64, operation errors were comparable to upstream's (0.54 to 1.23x per product), and in
  flash-attention decode at most 4e-6 versus upstream's 5e-4 to 3e-3 (Sec. V-A).
- On X100 the contract build had 46 to 48% lower prefill latency than upstream, mostly from the tiled kernel, and 7 to
  11% higher four-thread decode latency (Table V).
- Rescheduling exact integer work cut single-thread Q4_0 decode latency by 8.0% (tiled kernel) and 20.8% (upstream
  row dot) with matching logits (Table VI).

**Relation to other work.** GPU batch invariance fixes the order across batch sizes; we apply the idea to vector
length on RVV and keep vector parallelism. Order-independent summation (ReproBLAS, ExBLAS) gives a stronger
guarantee than a fixed order (Sec. VI).

## Layout

| Path | Contents |
|---|---|
| `paper/` | Report source, PDF, TikZ figures, and the CSV data behind tables and figures (`paper/data/`). |
| `code/` | All code changes: the llama.cpp patch with the contract and kernel integration, and the four Q4_0 scheduling patches; `code/README.md` maps rules to code. |
| `kernel-study/vla-kernel/` | The VLEN-agnostic Q8_0/Q4_0 tiled weight kernel (`vla_q8.c`, `vla_q8_ggml.c`, `vla_kern.inc`), with its standalone harness and tests. |
| `kernel-study/determinism/` | `logit-dump.cpp` (the driver that writes FP32 logits), the run, cost, audit, fuzz and oracle scripts, and the table scripts. |
| `kernel-study/conformance/` | Kernel conformance suite: generated cases, C reference, NumPy specification, mutants. |
| `kernel-study/insn-count/` | QEMU plugins and scripts for dynamic instruction counts. |
| `kernel-study/hw/` | Silicon scripts for the SpacemiT X60, X100 and A100 runs (Slurm jobs), pre-registered expected hashes, and the paired timing analyzer `paired-bench.py`. |
| `kernel-study/rqd5/`, `kernel-study/det-attn/`, `kernel-study/dispatch-probe/`, `kernel-study/quant-range/` | Alternate-reduction-tree QEMU patch, attention sequential-sum prototype, dispatch probe, and quantizer range test. |
| `kernel-study/cross/` | CMake toolchain files for the RV64 cross builds. |
| `kernel-study/docs/` | Cross-build/QEMU setup, the native timing protocol, and the pre-registered Q4_0 silicon protocol. |
| `kernel-study/evidence/` | Frozen evidence, one dated folder per experiment, each with a README. |

## Where each result comes from

| Report item | Evidence |
|---|---|
| Fig. 1 and the ten-prompt text divergence (Sec. V-A) | `kernel-study/evidence/teaser-q14-2026-11-12/`, `paper/data/teaser.csv`, `paper/data/prompts.csv` |
| Table II and the invariance cells, including the two additional models (Sec. V-A) | `kernel-study/evidence/paper-v6-2026-11-13/` (its README maps each claim to result folders) |
| Numerical accuracy against FP64 recomputation (Sec. V-A) | `paper/data/oracle.csv`; `paper-v6-2026-11-13/raw/results/oracle/` |
| Table III validation: alternate tree, fuzzing QEMU, reduction audit, conformance, NumPy spec (Sec. V-B) | `paper-v6-2026-11-13/` (`raw/results/conformance`, `raw/results/determinism*`, `src/conformance`) |
| Table IV and the instruction-cost text (Sec. V-C) | `paper-v6-2026-11-13/raw/results/determinism-cost/`; `paper/data/cost-llama.csv` |
| Fig. 4 and the matrix-kernel counts (Sec. V-D) | `paper/data/prompt_instr_per_mac.csv`; its `source` column names the evidence file for each point (`fp16-scales-2026-11-08`, `q4_0-2026-11-08`, `zvqdotq-2026-11-08`, and `jury-response-2026-11-09/raw/insn-count/`) |
| Silicon identity on X60, X100, A100 and Table V (Sec. V-E) | `kernel-study/evidence/silicon-2026-11-24/` (README lists jobs and folders) |
| Table VI and the Q4_0 scheduling results (Sec. V-F) | `kernel-study/evidence/q4-coauthor-2026-11-25/`: `raw/`, `followup/REPORT.md`, `our-side/`, `x60-339162/` |

Source comments next to many numbers in `paper/main.tex` give the exact folder or job.

The remaining folders in `kernel-study/evidence/` are earlier kernel-development steps (correctness, memory traffic,
ablations, datapath model). They are kept for provenance and are not the primary source of any report number.

## Quick checks (no RISC-V toolchain needed)

Build the report (any TeX distribution with IEEEtran and TikZ, or Overleaf):

    cd paper && pdflatex main.tex && pdflatex main.tex

Regenerate the Fig. 1 data (byte-identical to `paper/data/teaser.csv`):

    python3 -I kernel-study/determinism/teaser_data.py /tmp/teaser.csv kernel-study/evidence/teaser-q14-2026-11-12/20261112T*-pr-*
    cmp /tmp/teaser.csv paper/data/teaser.csv

Recompute a paired silicon timing result from raw records (X60 row-dot, full patch; prints -14.888 [-15.141, -14.633]):

    E=kernel-study/evidence/q4-coauthor-2026-11-25/x60-339162/out-X60-339162/timing-full
    python3 -I kernel-study/hw/paired-bench.py $E/baseline.jsonl $E/q4sched.jsonl

Verify a frozen folder against its checksums, for example:

    cd kernel-study/evidence/paper-v6-2026-11-13 && shasum -a 256 -c SHA256SUMS

## Rebuilding the measured binaries

Requirements: Ubuntu 24.04 (a VM on macOS), `riscv64-linux-gnu` GCC 14.2, QEMU 8.2.2 user mode (10.1.2 for the
reduction audit). `kernel-study/docs/riscv-cross-setup/README.md` describes the setup.

1. Check out llama.cpp at `31385c9cebf9e5271a38e14c26e5df6dd93718b1`, apply `code/llama.cpp-contract/fork.diff`,
   and copy `code/llama.cpp-contract/rvv-det.h` to `ggml/src/ggml-cpu/rvv-det.h` (see `code/README.md`).
2. Configure with `-DCMAKE_TOOLCHAIN_FILE=kernel-study/cross/riscv64-gcc14.cmake -DCMAKE_BUILD_TYPE=RelWithDebInfo
   -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_RVV=ON -DGGML_RV_ZFH=ON -DGGML_RV_ZVFH=ON -DGGML_RV_ZICBOP=ON
   -DGGML_RV_ZIHINTPAUSE=ON -DGGML_OPENMP=ON -DGGML_CPU_REPACK=ON -DGGML_LLAMAFILE=ON -DGGML_VLA_Q8_DIR=<absolute path to kernel-study/vla-kernel>`.
   This is the configuration of the main identity binary; the full option set is in
   `kernel-study/evidence/q4-coauthor-2026-11-25/our-side/scripts/build-abl-pr1.sh`.
3. Build the static libraries and `logit-dump` with `kernel-study/determinism/build.sh BUILD_DIR`.
4. Runtime switches: `GGML_RVV_DET=1` enables the contract; `GGML_VLA_Q8=force` routes Q8_0/Q4_0 matrix products to
   the tiled kernel.

Models: Qwen2.5-0.5B-Instruct GGUF Q8_0 and Q4_0 (`kernel-study/download-models.sh` downloads them and checks
SHA-256) and Llama-3.2-1B-Instruct Q8_0 (SHA-256 `432f310a77f4650a88d0fd59ecdd7cebed8d684bafea53cbff0473542964f0c3`).
Each run folder's `info.txt` records the model, prompt and binary hashes. The identity binary is `logit-dump`
SHA-256 `bad9a33ddad116c2...`.

Expected reference hashes (first 16 hex digits of the SHA-256 of the FP32 logit file, Qwen2.5-0.5B Q8_0, the pinned
prompt, 8 generated tokens): `34a04862ab2a7be1` with flash attention off and `cc37083cca94f213` with it on. These are
the same at every tested VLEN, batch size, thread count and core. `kernel-study/hw/expected.txt` lists all of them.

## Notes

- The raw FP32 logit files (about 97 MB each) and the binaries are not included. Their SHA-256 values are in the
  `LOGITS-SHA256SUMS`, `RESULTS-SHA256SUMS` and `info.txt` files of each evidence folder.
- Superseded drafts of the report (`paper/main.tex` and `paper/main.pdf` inside `paper-v6-2026-11-13` and
  `jury-response-2026-11-09`) were removed from those frozen folders, together with their lines in `SHA256SUMS`;
  the CSV data next to them is unchanged. The final report is `paper/`.
- Comments of the form "JOURNAL <date>", and mentions of `ARCHITECTURE.md`, `STATE.md` or `PAPER_NOTES.md`, refer to the
  authors' working notes, which are not part of this repository.
- Folder names such as `jury-response-*` and `review-*` refer to the authors' internal review rounds during the
  work. They are not related to the HiPEAC jury.
- Silicon runs used the RISC-V cluster at the Barcelona Supercomputing Center (SpacemiT X60, X100 and A100 cores).
- The contract and kernel are research code in a private llama.cpp fork; nothing here has been submitted upstream.
