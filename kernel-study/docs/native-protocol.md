# Native measurement protocol (E10), prepared before hardware exists

Written 2026-11-01 so that a board (own or remote, e.g. Cloud-V) can be used immediately and the
numbers are paper-grade. Nothing here has been run yet. Follow it in order; do not skip the checks.

## 0. Check the board is usable

- RVV **1.0** required. Boards with RVV 0.7.1 / `xtheadvector` (e.g. TH1520/C910-based) are not
  usable for this kernel.
- Record: board, SoC, core type, clock, VLEN (`vlenb` CSR or `/proc/cpuinfo` isa string), Zvfh /
  Zvfhmin present?, L1/L2/L3 sizes (`/sys/devices/system/cpu/cpu0/cache/index*/size`), RAM,
  kernel version, compiler version, CPU governor, other users on the machine (remote boards!).
- The VLEN + Zvfh pair decides the comparison (E2): VLEN 256 + Zvfh -> compare against llama.cpp's
  16x1 kernel too; anything else -> llama.cpp uses vec_dot, our kernel replaces it.

## 1. Build natively, same source

- llama.cpp at `31385c9cebf9e5271a38e14c26e5df6dd93718b1` (pinned) plus our kernel integration:
  private fork `kernel-study/workspace/llama-vla`, branch `vla-q8-integration` (built and tested under QEMU
  2026-11-07, JOURNAL). Configure with `-DGGML_VLA_Q8_DIR=<repo>/kernel-study/vla-kernel` (add
  `-DGGML_RV_ZVFH=OFF` on boards without Zvfh). One binary does both arms of the comparison:
  `GGML_VLA_Q8=0` = upstream behaviour (vec_dot, or 16x1 at VLEN 256 + Zvfh), unset = ours where upstream
  has no tiled Q8_0 kernel, `GGML_VLA_Q8=force` = ours instead of 16x1 too. `VLA_Q8_PSUM=0` = ablation
  without private partial sums; `VLA_Q8_CACHE=L1KB,L2KB` overrides the sysfs cache sizes (the init line
  `vla_q8: L1 .. KiB, L2 share .. KiB` on stderr shows what was used - record it).
  Before timing on the board, run `vla-kernel/int-test.sh` natively (must PASS, 0 unexplained).
- Builds: baseline (unchanged), ours, ours with ablations (A off/on, B off/on, FP16-scale variant
  if the board has Zvfhmin). Release + `-g`, static, single configuration per directory. Save
  CMakeCache.txt, compiler version, binary sha256.

## 2. Correctness on the board first

- `vla-kernel/harness` built natively must PASS (bit-identical) before any timing.
- Re-run the dispatch check (dispatch-probe, or a symbol breakpoint) to confirm which kernel each
  build actually uses on this board.

## 3. Timing

- Model: Qwen2.5-0.5B-Instruct Q8_0 (and Q4_0 later), hashes as in the inference baseline docs.
- `llama-bench -m MODEL -p 128,512 -n 0` and `-p 0 -n 128`, `-t 1` first, then all cores;
  `-r 21` repetitions, default warm-up, JSON output. Pin threads (`taskset`); fix the governor
  (`performance`) if allowed; note if not.
- At least 2 independent sessions (reboot or different time of day for remote boards). Report
  median and 95% CI; never a single run.
- Kernel microbenchmark: harness-style timing of one matmul per Qwen shape (k 896/4864, rows
  128/896/4864/151936, tokens 4/16/128), reused vs streaming (cache-flushed) buffers.

## 4. Counters (if `perf` works on the board)

- cycles, instructions, cache misses (L1D, LL), for one llama-bench pp512 run per build; compare
  measured instructions with E7's QEMU counts (validates the board-free model).

## 5. Decision rules (fixed in advance)

- Prompt: improvement only if the 95% CIs of baseline and ours do not overlap in both sessions.
- Decode: must not be slower than baseline by more than the weight-size growth (5.9% Q8_0);
  otherwise test the FP16-scale variant.
- Report every configuration measured, including losses (e.g. VLEN 128 if it loses).

## 6. Store

- `kernel-study/results/native/<UTC>-<board>/`: environment file, raw JSON, perf output, harness
  log; reviewed copy with SHA256SUMS in `kernel-study/evidence/native-<date>-<board>/`.

## 7. Pre-registered predictions (written 2026-11-07, before any hardware run)

Basis: board-free results (STATE.md table, JOURNAL). They are ranges, not point estimates, because the
time model is unknown; each says what would falsify which board-free claim.

Assumptions (to be checked with `perf` on the board): Q8_0 MUL_MAT is 80-90% of prompt time for
Qwen2.5-0.5B on CPU; llama-bench pp computes logits only for the last token, so the 151936-row output
matmul (vec_dot either way: tied embeddings stay in a plain buffer for GET_ROWS) is negligible there.

| ID | Configuration | Metric | Prediction (ours / upstream) | Basis | Falsifies if outside |
|---|---|---|---|---|---|
| H1 | VLEN 128, no Zvfh, -t 1 | pp512 tokens/s | 1.15-1.45x | instr/MAC 0.452 vs 0.604 (GCC, -25%); datapath beats -14%; 1t memory traffic about equal | instruction/datapath counts predict time |
| H2 | VLEN 128, no Zvfh, all cores of one cluster | pp512 tokens/s | 1.2-1.8x | as H1 + upstream vec_dot (16-token chunks) moves 28-80% more memory at 4 threads (E7-MT) | shared-cache traffic matters at 4 threads |
| H3 | same, kernel microbenchmark per shape | time per MAC | largest gain on the down projection (896x4864) | E7-V2: vec_dot 16-row block thrashes the shared L2 at large k | the large-k mechanism |
| H4 | VLEN 128, -t 1 and all cores | tg128 tokens/s | 0.93-1.05x (no clear gain) | decode: instr -18% but datapath bits +26% and +5.9% weight bytes (FP32 scales); bandwidth-bound | decode cost model; if < 0.93x -> FP16-scale variant (option B) |
| H5 | VLEN 256 + Zvfh (if the board has it), GGML_VLA_Q8=force vs unset | pp512 tokens/s vs upstream 16x1 | 1.1-1.5x | instr/MAC 0.220 vs 0.360 (-39%); datapath bits -50% (GCC) | same as H1 for the 16x1 baseline |
| H6 | any | int-test.sh + llama-perplexity (ours vs upstream, same binary) | int-test PASS; PPL within the run's own noise, identical to 16x1 where both quantize alike | int-test 130/130 under QEMU; quantizer ties explain all mismatches | integration correctness |

Decision rules stay as in section 5. Report every row, including misses; a miss is a finding about the
board-free model, not something to tune away.

### 7b. Added 2026-11-08 (before any hardware run), after the wide-slice kernel became the integration default

H1-H6 above were written for vlaw (the kernel at that time). It is now the ablation arm `VLA_Q8_WIDE=0`; the default
is vlax (wide gemm slices below VLEN 1024). H1-H6 stay as written and are judged with `VLA_Q8_WIDE=0`.

| ID | Configuration | Metric | Prediction | Basis | Falsifies if outside |
|---|---|---|---|---|---|
| H1b | VLEN 128, no Zvfh, -t 1, default (vlax) vs GGML_VLA_Q8=0 | pp512 tokens/s | 1.2-2.2x | instr/MAC 0.232 vs 0.604 (-62%); datapath bits 45.0 vs 49.1 (-8%): between datapath-bound (~1.1x) and issue-bound (~2.6x) | which bound applies on the board |
| H7 | same, default vs VLA_Q8_WIDE=0 | pp512 tokens/s | 1.0-1.5x | instr -48%, datapath +5%: gains only if the core is issue/scalar-bound (in-order cores more likely) | the RAVE "53% scalar" diagnosis matters for time |
| H8 | any | Zvqdotq | not measurable unless the board implements Zvqdotq / Zvdot4a8i (we know of none; not checked systematically); report as simulation only | - | - |
Note (review 2026-11-08, m7): H1b and H7 are derived from kernel-only instruction / datapath counts; non-matmul time
(attention, norms, activation quantization, framework overhead) is not modelled, so the end-to-end ratio is expected
toward the lower end of each band (Amdahl). The kernel microbenchmark (section 3) is the cleaner test of these bands.
