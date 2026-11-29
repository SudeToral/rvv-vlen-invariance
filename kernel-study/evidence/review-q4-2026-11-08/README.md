# Q4_0 review measurements M1, M2, m4, M5 (2026-11-08)

Open items from the independent review of the Q4_0 milestone (JOURNAL 2026-11-08 "Independent review of the Q4_0
milestone"). Expectations were recorded in JOURNAL.md before the runs (file order; see the method note there).
Kernel object unchanged from evidence/q4_0-2026-11-08 (src/vla_q8.c is a copy for reference).

## M1 - the harness can see FP order (raw/harness-m1)
- **Change (src/harness.c):** new data pattern P_HIGHSUM and `check_q4_fporder()`. They run after all old cases, so
  the old cases keep their data and counts.
- **High-|sum| data:**
  - |a| is in [100, 127], with one sign per (block, position) shared by all tokens.
  - Weight nibbles are 7 / -8 with the same sign; 1 in 8 is random.
- **Two references:**
  - vec_dot order: `fma(cvt(s)*d_w, d_a)`.
  - 16x1 order: `fma(cvt(s), d_w*d_a)`.
- **Result:** all 8 configurations PASS (VLEN 128-1024 x Zvfh build / no-Zvfh).

  | | random data | high-sum data |
  |---|---|---|
  | the two references differ | 0 / 10240 outputs | 2210 / 10240 (21.6%) |
  | ours (8 variants x 3 caches, 240 cases), vec_dot q4_0 vs vec_dot-order ref | 0 | 0 |
  | upstream 16x1 q4_0 (VLEN 256 + Zvfh) vs 16x1-order ref | 0 | 0 |
  | upstream 16x1 q4_0 vs vec_dot-order ref | 0 | 2210 |

- **Reading:**
  - Ours equals vec_dot q4_0 bit for bit, also where FP order matters.
  - Upstream's two Q4_0 kernels are not bit-identical to each other.
  - The harness fails if the high-sum references stop differing.

## M2 - Q4_0 perplexity with routing logs (raw/ppl-*)
- **Setup:** `src/run-ppl.sh`.
  - Qwen2.5-0.5B-Instruct Q4_0; model sha256 is in info.txt.
  - Input: the first 6000 B of the pinned upstream README.
  - Flags: `-c 128 --chunks 2 -t 4 -v`. The `-v` flag is needed: without it llama-perplexity drops ggml debug lines.
  - The exact commands are in *.cmd.

| cell | repacked | CPU_REPACK | PPL |
|---|---|---|---|
| VLEN 128 no Zvfh, ours | 168 q4_0_64x1 + 1 q8_0_64x1 | 359.34 MiB | 2.4324 +/- 0.49202 |
| VLEN 128 no Zvfh, vec_dot | none | - | 2.4179 +/- 0.48564 |
| VLEN 256 + Zvfh, ours (force) | 168 q4_0_64x1 + 1 q8_0_64x1 | 359.34 MiB | 2.4324 |
| VLEN 256 + Zvfh, upstream 16x1 | 168 q4_0_16x1 + 1 q8_0_16x1 | 329.90 MiB | 2.4324 |

- **Routing:** the model has 169 Q4_0 tensors. The only one not repacked is token_embd (GET_ROWS).
- **Buffer size:** 359.34 MiB is exactly the value predicted from the GGUF tensor sizes (Q4_0 x 20/18, Q8_0 x 36/34).
  That is +8.9% over 16x1.
- **Not claimed:** "PPL equal despite different FP order" is not a claim, because 4 decimals cannot show last-bit
  differences.

## m4 - strict int-test (raw/int-test-strict)
- **Change (src/int-test.cpp):** the repack output is now also compared with vec_dot fed with the repack path's own
  activations:
  - 4x1 quantizer for full 4-token groups (4x4 in the dot mode);
  - from_float for the remaining tokens.
- **PASS rule:** requires 0 such mismatches.
- **Result:** 210/210 PASS.
  - 17 cases differ from the plain vec_dot path because of quantizer ties. All 17 have 0 strict mismatches.

## M5 - Q4_0 4-thread memory traffic (raw/traffic-q4, table-q4.txt)
- **Setup:** `src/run-q4-traffic.sh` (via run-repl.sh with a SYMS override).
  - K1 cluster: 4 x L1 32 KiB / 4-way, shared L2 512 KiB / 16-way, LRU.
  - 4 threads, pp512, seeds 1-3.
  - Memory = (l2_miss + mem_wbk + flushk) x 64 / MACs of all threads.
- **Check:** vlax reproduces results/repl/20261108T094714Z (P-L5).

| shape | q4i | vlax (Q8_0) | q4i / vlax | upstream vec_dot q4_0 (untuned chunking) | q4i / vec_dot |
|---|---|---|---|---|---|
| 896x896 | 0.0224 | 0.0238 | 0.94 | 0.0304 | 0.74 |
| 896x4864 | 0.0205 | 0.0246 | 0.83 | 0.0415 | 0.49 |
| 2048x2048 | 0.0182 | 0.0223 | 0.82 | 0.0396 | 0.46 |
| 2048x8192 | 0.0175 | 0.0224 | 0.78 | 0.0570 | 0.31 |

- **Spread:** seed spread for ours is <= 0.5%; vec_dot spreads up to 12%.
- **Prediction Q4-P5 failed:** it predicted 0.55-0.75x of vlax; the result is 0.78-0.83x. With blocking, weight bytes
  are a small part of pp512 traffic, and activations, partial sums and write-backs do not shrink with 4-bit weights.
- **Baseline caveat:** the vec_dot q4_0 baseline is upstream's untuned chunking, not the per-shape tuned vec_dot of
  fair-baseline-2026-11-07.
- **L2 traffic (L1 misses) at k = 896:** q4i 0.260 vs vec_dot 0.075. Ours is 3.5x higher here; this is the known
  rule-2 Case-A flaw.
- **Not simulated:** decode traffic. It is weight-dominated, so the analytic estimate is +11% bytes (20 vs 18 B per
  32 values).

Files: SHA256SUMS (verify with `shasum -a 256 -c SHA256SUMS`).
