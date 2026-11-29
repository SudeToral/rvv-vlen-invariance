# Brief: contract conformance suite + legal fuzz (Fable worker, 2026-11-13)

You reviewed paper v5 as a jury: see kernel-study/evidence/jury-v5-2026-11-13/REVIEW-SUMMARY.md.
The user now asks you to implement your idea 1, the **contract conformance suite**, including the legal-fuzz fix and
an exercise of R1. You are an implementer now, not a reviewer.

## Goal
Turn "the contract holds by construction" into a tested property for both realizations:
- (i) across outputs: R3 seq-k F16 gemm, R5 tiled FA, the VLA Q8_0 gemm/gemv;
- (ii) pinned lane shape plus ordered combine: the R1 vl cap with the R2 ordered reduction, i.e. the ggml_rvv_vsetvl_* / ggml_rvv_redsum_* helpers in rvv-det.h and the loops that use them, such as vec_dot_f16/f32 under DET and the norms.

The suite must test them at VLEN 128/256/512/1024, on shapes where AVL falls in the RVV vl window
(VLMAX < AVL < 2*VLMAX), with output counts and K not multiples of VLMAX and with tails. It compares every output
**bit for bit** with an independent scalar spec. Extend kernel-study/determinism/spec.py, or write a C scalar
reference that implements the same rules; keep the two consistent.

## Required pieces
1. **Legal fuzz QEMU.** The RVV spec (v-spec.adoc, around line 4022) says: "The reduction tree structure must be
   deterministic for a given value in vtype and vl." Our fuzz QEMU (kernel-study/determinism/qemu-fuzz-patch.py,
   VM ~/src/qemu-fuzz) redraws the tree on every execution. Add a legal mode in which the tree is a pure function of
   (seed, vtype, vl), and keep the old mode available. The spec also allows "a different floating-point range and
   precision ... for the result of each operator"; add a wider-intermediate-precision mode if it is cheap.
   Rebuild at -j2. Self-test with determinism/fuzz-selftest.c:
   - the same (vtype, vl) must give the same sum every time;
   - a different seed must give a different tree.
2. **A kernel-level harness** (static riscv64 binary, cross-compiled in the VM like determinism/build.sh does). It calls
   the contract kernels from the fork build (~/build/vla-int-abl static libs, or the sources under
   kernel-study/workspace/llama-vla-seqk) with GGML_RVV_DET=1, on randomized shapes and seeds:
   - random data including subnormals and mixed magnitudes;
   - output counts and K values that put AVL in the vl window at each VLEN;
   - head sizes not divisible by 4;
   - n_kv tails.

   It writes the outputs to files that a host script compares bit for bit with the scalar spec. Run it under:
   - stock QEMU 8.2.2;
   - the fuzz QEMU with RVV_FUZZ_VL=1, the legal tree seeds and ta/ma all-ones;
   - VLEN 128-1024.

   Upstream mode (DET0) serves as the control and should fail.
3. **Exercise R1** in at least one path that really runs it, e.g. vec_dot_f32 / vec_dot_f16 with DET, or the RMSNorm
   sum. Also report its instruction-count price at VLEN 1024 vs DET0 at the kernel level (QEMU plugin kcount exists:
   ~/build/kcount/libkcount.so; see determinism/cost.sh).
4. **Optionally, if time allows,** rerun the model-level fuzz cells (determinism/run-fz.sh) with the legal tree mode for
   upstream VLEN 256/1024 FA0 (two or three seeds) to see whether "upstream changes per seed" survives under a legal
   implementation.

## Rules of this project (must follow)
- Read CLAUDE.md and METHODOLOGY.md first. Read STATE.md and the end of JOURNAL.md for context.
- **Before each experiment,** append a JOURNAL.md entry with predictions (IDs C-1, C-2, ...). After it, append the
  result. JOURNAL is append-only. Use the VM clock (`limactl shell riscv -- date`) for timestamps.
- **Do NOT edit** paper/main.tex, PAPER_NOTES.md, STATE.md or ARCHITECTURE.md. The main session owns them. Put your
  notes in kernel-study/conformance/NOTES.md, your code in kernel-study/conformance/ (or determinism/ for the QEMU
  patch), and your results in kernel-study/results/conformance/<UTC>-<tag>/.
- **Do NOT modify** anything under kernel-study/evidence/ (frozen). Do not edit the fork sources unless a contract bug is
  found; if one is, stop and report it instead of fixing it silently.
- **VM:** Lima VM `riscv` (`limactl shell riscv -- ...`), 5.9 GB RAM, 6 CPUs.
  - Nothing else is running now. Keep parallel QEMU jobs modest and check `free -m`.
  - Never edit a bash script while it runs.
  - QEMU 8.2 needs `x-zvfh`; QEMU 10 needs `zvfh`.
  - Cross compiler: riscv64-linux-gnu-gcc-14 / g++-14, -march=rv64gcv_zfh (add zvfh where needed), static linking.
- **Host Python:** `python3 -I`.
- **No git commits.** No upstream llama.cpp PRs or comments. Never claim speed is hardware-independent.
- **Honesty:** report negative results plainly. A mismatch is a finding: trace it, do not hide it.
- The user's email is private; never put it in any request.

## Deliverable (your final message)
- What you built (files).
- The exact commands to rerun it.
- A results table: kernel x VLEN x QEMU mode -> bit-exact yes/no (counts), and the control.
- The R1 price.
- Whether the legal-fuzz model-level result changed.
- Your predictions vs the outcomes.
- Limitations.
- Two or three sentences suggested for the paper; the main session decides what goes in.

Budget: aim for about one working day of effort. If something big blocks you, report it rather than spending days.
