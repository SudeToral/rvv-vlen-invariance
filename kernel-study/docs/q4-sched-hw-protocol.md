# Q4_0 row-dot scheduling patch on BSC silicon: run protocol (v2, 2026-11-24)

v2 includes the review by the co-author's agent. The review claims we checked against the pinned source at `31385c9c`
are: llamafile Q4_0 returns false on RISC-V (sgemm.cpp:4078-4112); the repack route needs compiled-in Zvfh plus
VLEN 256 plus `ne[1] % 16 == 0` (repack.cpp:4995-5004); llama-bench tg runs 1-token decodes from depth 0 (default `-d 0`).
VectorWeaver re-read: its Width Expansion uses a LARGER LMUL so it can load several blocks at once. The patch's mechanism
(2-block unroll, separate reductions, smaller LMUL) is closer to VectorWeaver's loop unrolling / ILP strategy.

Purpose: one paper paragraph and one table row. The claim to test:
"On X100, the Q4_0 row-dot scheduling patch changes decode latency by x% (paired 95% CI), and in the tested cells its
logits are bit-identical to the unpatched build on the same board."
We will NOT claim that it adds to our q4_0_64x1 kernel: our fork routes every Q4_0 MUL_MAT to q4_0_64x1, so the
patched row-dot is never called there.

Deadline: raw results back by **Thu 27 Nov**.
- **Primary:** audited X100 t1 tg64 comparison, plus identity on both boards.
- **Secondary:** pp512 and t4.

## 1. Pre-registered predictions (written before any silicon run)
- **P1 (identity, the gate):** on each board, for every tested cell, the baseline and candidate raw FP32 logits hash
  equal, and each cell reproduces in at least 2 runs. A reproducible baseline-vs-candidate mismatch on the same board blocks
  the identity-preserving claim.
  - Additional checks, not the gate: X60 == X100 and QEMU == silicon.
  - Builds agree on each board but the boards differ: report the cross-board discrepancy and investigate it.
- **P2 (instructions, decode window):** the candidate retires fewer instructions in a fixed t1 decode window.
  gem5 prior for the controlled select-once decode: -4.05% instructions, -2.865% cycles.
  (Note added 2026-11-29, after the runs: source of the gem5 prior is the co-author's Q4_0 compatibility note, 2026-11-15, README section on the controlled
  study; not in this repo. Uncalibrated gem5 RiscvO3CPU, VLEN 256, one run per cell. Not used as a result in the paper.)
  If only process-wide counts are available, they are labeled as process-wide and P2 stays unresolved.
- **P3 (time, X100 t1 tg64):** latency drops by 2-4% (gem5 prior above). If the paired 95% CI spans 0%, we report
  "inconclusive" with the estimate and the interval. (The -6.08% gem5 result was an 8-token all-logit scoring batch, so
  it is not a prior for tg64.)

## 2. Builds (both from the same tree with the same flags; only the patch differs)
- llama.cpp `31385c9cebf9e5271a38e14c26e5df6dd93718b1`, exported with `git archive`.
- **Freeze the select-once patch as an explicit deliverable.** Both archived q4.patch copies are the per-call variant;
  the select-once result came from a separate dispatcher and fixed-layout diagnostic build.
  - Produce the full-engine select-once diff and record its sha256.
  - Inspect the linked candidate (objdump) to verify that the public `ggml_vec_dot_q4_0_q8_0` entry uses the
    startup-selected function pointer.
- GCC/G++ 14.2.0 cross (it reproduces our code generation), `-march=rv64gcv -mabi=lp64d -O3 -DNDEBUG`.
  - Fully static executables: check with `file` / `readelf -d` (no NEEDED entries). The board libraries then do not matter.
- **`GGML_RV_ZVFH=OFF`.** With Zvfh compiled in and VLEN 256, Q4_0 tensors with `ne[1] % 16 == 0` take the
  `q4_0_16x1` repack route and bypass the patched row-dot.
- Other flags as in `baseline-configure.command.json` (RVV ON, ZFH OFF, NATIVE OFF, OPENMP OFF, BLAS OFF, REPACK ON,
  LLAMAFILE ON), **but with `LLAMA_BUILD_TOOLS=ON` and `LLAMA_BUILD_COMMON=ON`** so llama-bench builds.
  - Check the effective compile flags of quants.c in `compile_commands.json`.
- Targets per build: `llama-bench` and `logit-dump` (our `kernel-study/determinism/logit-dump.cpp`; public llama API
  only; see `kernel-study/determinism/build.sh`). Record the sha256 of all four binaries.

## 3. Dispatch audit and dry run (QEMU, before the BSC slot)
1. Dispatch audit on the actual workloads (llama-bench pp512 and tg64, `-ub 128`), in an audit build that is never timed:
   - count `ggml_vec_dot_q4_0_q8_0` calls by phase;
   - confirm that the candidate reaches the scheduled loop.
2. QEMU 8.2.2 VLEN 256: logit-dump from both builds on the identity cells. Equal hashes are P1 on QEMU and become the
   recorded expectations for silicon.
3. Dry run of our tooling: pack, run-native.sh, logit serialization, the perf wrapper and the summary script.
   - We send `kernel-study/hw/` and `kernel-study/determinism/` to the co-author; they were not in their checkout.

## 4. Silicon runs (BSC HCA)
Model `qwen2.5-0.5b-instruct-q4_0.gguf`, sha256 `7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed`.

**Identity (X60 and X100):**
- logit-dump with `prompt.txt` (fixed token IDs; save the token IDs, output positions and raw logits.f32).
- Cells: ub128-t1, ub128-t4, ub1-t4, ub128-t4-FA1.
- At least 2 runs per cell and build.

**Instructions and cycles (X100, untimed runs, t1):**
- First check that the PMU counts `cycles` and `instructions` in user mode.
- Decode window by difference: `perf stat -e cycles,instructions` on logit-dump with N_GEN=8 and N_GEN=72
  (same prompt, so the same prefill). The difference covers 64 decode steps after the same prefill and warmup.
- 3 repetitions each.

**Timing (X100 only; X60 had unexplained timing anomalies):**
- Reserve one quiet node.
- Pinning: read the cluster topology on the node (`/sys/devices/system/cpu/cpu*/topology/cluster_id` or
  `lscpu -e`) and pin with `taskset`:
  - t1 to one allowed X100 core;
  - t4 to the 4 cores of one X100 cluster.
- Primary command: `llama-bench -m MODEL -p 0 -n 64 -t 1 -ub 128 -fa 0 -ngl 0 -r 1 -o jsonl`.
  - This is tg64 from empty context, with generated token IDs; it does not use prompt.txt.
  - Use matched warmup.
  - Run **12 pairs** in alternating order AB, BA, AB, ... so each build runs first equally often.
- Secondary (if the slot allows):
  - pp512 (`-p 512 -n 0`) at t1/t4;
  - tg64 at t4;
  - decode after a prompt (`-p 0 -n 64 -d 512`).
- Save the raw `samples_ns`, the pair order, the governor and the frequencies.

## 5. Analysis and what to send back
- **Send back:** all raw outputs, the binary and patch hashes, the exact configure/build commands, the objdump excerpt
  of the dispatch, and the topology/pinning used.
- **Analysis (paired):** per pair, log(t_candidate / t_baseline). Report the mean and the 95% t-interval, converted to %.
  - `hw/summarize-bench.py` needs a paired mode for this. Our side adds it before the results arrive.

## 6. How it enters the paper (only if P1 holds)
- **IV-D:** one paragraph. **Table V:** one row with the measured X100 t1 tg64 latency change and its paired 95% CI.
  - Bit identity is scoped to the tested cells.
  - The row is labeled as a separate upstream configuration (Zvfh OFF baseline), not compared with our kernel's column.
- **Related work:** VectorWeaver also optimizes llama.cpp's RVV row-dot kernels. Its loop unrolling / ILP strategy is
  the nearest mechanism; its Width Expansion (larger LMUL, multi-block loads) is different. We do not present the
  2-block schedule as novel.
