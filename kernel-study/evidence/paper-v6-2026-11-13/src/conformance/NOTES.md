# Contract conformance suite (2026-11-13)
Built by a Fable worker subagent (brief: BRIEF.md) and finished by the main session after the worker was stopped.
Details, predictions C-1..C-5 and results are in JOURNAL.md 2026-11-13 15:55-17:30.

## Pieces
- **Fuzz QEMU v2:** determinism/qemu-fuzz-patch.py, VM ~/src/qemu-fuzz. Modes:
  - RVV_FUZZ_LEGAL=1: the tree is a function of (seed, vtype, vl);
  - RVV_FUZZ_WIDE=1: wider tree nodes;
  - plus the old per-execution tree, RVV_FUZZ_VL and ta/ma.

  Self-test: fuzz-selftest.sh / fuzz-selftest2.c.
- **Harness:** harness.cpp. Static riscv64; calls the fork's kernels through ggml (real dispatch).
- **Shared code:** conf_common.h.
- **Cases:** gen_cases.py -> cases.txt, 1624 cases, 10 kinds.
- **Scalar C reference:** cref.c. Rules written out; run with V off. Mirrored in pyspec.py, which equals determinism/spec.py.
- **Run and compare:** run.sh, compare.py. Mutants of the reference are checked in compare.py.
- **Build:** build.sh.
- **R1 price:** r1price.sh, cases-r1/.
- **FA +-0 probe:** fa-zero-probe.{cpp,sh}.
- **Model level, legal tree:** run-model-fz.sh, q-model-legal.sh.

## Results of record
- **Suite:** results/conformance/20261113T131518Z (summary.csv, mutants.csv, audit/, runs.txt).
  - 96 runs = 4 VLEN x 12 QEMU modes x DET 0/1.
  - Contract: one file (f54ad258) = reference; 77,952 case-runs bit-exact.
  - Control: 9-79% exact per kind.
  - Mutants: 22/22 detected.
- **R1 price:** results/conformance/20261113T131705Z-r1price/r1price.csv.
- **+-0 corner:** results/conformance/20261113T132235Z-fa-zero-probe.
- **Model legal tree:** results/conformance/*-model-legal-*, *-wide.

## Findings
1. **R5 and head size:** R5 takes the tiled path only for DV % 4 == 0; otherwise a per-query path, also fixed.
2. **The +-0 corner:** the sign of an exactly-zero FA output depends on threads/batch (tile-level can_skip).
3. **Discarded unordered sum:** GCC computes vfredusum in the F32 sgemm path and discards it (bits correct; the instruction executes).
4. **R1 price:** R1 costs 3-21x (F32 dot) and 5.5x (F32 matmul) at VLEN 1024.
5. **Cross-ISA:** cref.c gives the same file on AArch64 Linux. On macOS, FA differs (expf).

## Rerun
- **In the VM** (from kernel-study/): `bash conformance/build.sh`, then `conformance/run.sh`. The environment variables are VLENS, MODES, DETS, PAR, TAG and AUDIT; see the header of run.sh.
- **On the host:**
  - `python3 -I conformance/compare.py results/conformance/<dir>`
  - `python3 -I conformance/pyspec.py results/conformance/<dir>`
- **Modes:** fz-s1..s3 in the suite are legal trees, a pure function of (seed, vtype, vl). fz-old1 is the per-execution tree.
