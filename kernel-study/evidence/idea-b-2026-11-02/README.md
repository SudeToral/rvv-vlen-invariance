# E7b: idea B, cache-blocked gemm/gemv (token blocking + k-blocking), 2026-11-02

What: vla_gemm_q8_0_q8_0_blocked / vla_gemv_q8_0_q8_0_blocked (vla_q8.c). gemm loop order:
token blocks (activations <= L2/2; converted scales <= 64 KiB stack) -> 64-row groups -> k-chunks
(one group's weights + one token group's activations <= L1/4) -> token groups -> slices (VLEN/16
rows). Partial FP32 sums wait in the output between k-chunks; each output gets the same operations
in the same order as the unblocked kernel. gemv: groups -> k-chunks -> slices (LMUL 4). Cache
sizes per thread from vla_q8_set_cache(l1, l2); the driver passes the simulated sizes.

## Correctness (correctness/, `vla-kernel/run-matrix.sh`)
8/8 PASS (VLEN 128..1024 x 2 builds). Blocked kernels run under 3 cache settings per case (default;
tiny: 1 k-block per chunk, 1 token group per block; 'middle' was sized for L1/2 and now equals
tiny for k-chunks - review R6): 0/896,064
mismatches. Mutants that drop the partial sums at chunk boundaries (run on the L1/2 version,
JOURNAL 2026-11-02 ~07:00): gemm 695,669 and gemv 86,902 mismatches -> caught.

## Traffic (traffic-vlab.csv; baselines in evidence/traffic-baseline-2026-11-01/traffic.csv)
Miss bytes per MAC, MAC-weighted over the 4 Qwen2.5-0.5B shapes, simulated (csim):

Prompt 128 tokens:
| Cache | Level | vec_dot | 16x1 (V256) | ours unblocked (V256 / V128) | **ours blocked (V256 / V128)** |
|---|---|---|---|---|---|
| K1, 1 thread | memory | 0.067 | 0.266 | 0.354 / 0.441 | **0.026 / 0.026** |
| K1, 1 thread | L1 refill | 0.596 | 0.302 | 1.136 / 2.231 | **0.087 / 0.087** |
| K1, 4 threads | memory | 0.161 | 0.262 | 0.669 / 1.192 | **0.078 / 0.078** |
| SG2044, 1 thread | L2 miss | 0.061 | 0.245 | 0.259 / 0.259 | **0.016 / 0.016** |
| SG2044, 1 thread | memory | 0.008 | 0.011 | 0.012 / 0.012 | 0.012 / 0.012 |
| SG2044, 1 thread | L1 refill (2-way) | 0.492 | 0.297 | 0.944 / 1.786 | **0.105 / 0.144** |

Decode 1 token, memory: vec_dot 1.063, 16x1 1.066, unblocked 1.128-1.328, **blocked 1.130**
(= FP32 scale overhead, +6.3%); K1 L1 refill 4.28 -> 1.145 (VLEN 128).

## Instructions per MAC (counts.csv; vlab at default 32 KiB / 512 KiB sizes)
Prompt: blocked 0.452 / 0.227 / 0.115 / 0.059 at VLEN 128/256/512/1024 (+2.8% / +3.3% / +4.2% /
+6.1% over unblocked; vec_dot 0.604). Decode: 0.515 / 0.261 / 0.134 / 0.134 (+4.0% to +8.1%).
Overhead: partial-sum reload/store per k-chunk and loop overhead (smaller chunks at L1/4).

## Development history (both in JOURNAL)
1. First version (L1/2 chunks, scales converted per row group): +2.7% to +18% instructions; SG2044
   2-way L1 0.49 B/MAC (conflict misses). 2. Scales hoisted per token block. 3. L1 budget 1/4 chosen
   on the dev shape 896x896 (sensitivity 1/2..1/16, both caches); other shapes not used for tuning.

## Notes
- Model (traffic_model.blocked; written before the first E7b sweep, then edited for the L1/4 change)
  vs simulation: memory/L2 0.018 vs 0.026 aggregate on K1 (44% relative), per shape up to ~90%
  (SG2044 L2 896x4864). Part is a model bug: it omits the 64 KiB stack cap on the token block
  (k = 4864 -> 2 blocks, not 1). The K1 k = 4864 gap is unexplained (likely conflict evictions).
  Cold output misses (4/k B/MAC) are too small to explain it (review R4, 2026-11-02). SG2044 L1 is 2.8-6.8x
  the model (conflict misses in a 2-way L1; the model is fully associative).
- vec_dot's outputs are written by llama.cpp's memcpy (driver, not a kernel symbol), so its output
  misses (<= 4/k B/MAC) are not attributed; our kernels store outputs themselves. Favors vec_dot slightly
  (explains SG2044 memory 0.008 vs 0.012).
- Counts are not time; prefetchers not simulated; associativity assumed (two values each).

## Erratum (2026-11-02 ~11:00, added after freezing)

vec_dot's output stores (llama.cpp's memcpy) were outside the measured symbols, so every vec_dot
number here is too low by about 4/k B/MAC (0.0045 at k = 896). Corrected numbers:
../ablation-r1-2026-11-02/ (driver.c vecdot_store). The blocked kernel here also had a 64 KiB stack
cap that split k = 4864 into two token blocks; removed since.

## Re-hash note (2026-11-08)
This README was edited after freezing: the 2026-11-02 wording fixes (review R4) and the erratum above
(JOURNAL 2026-11-02 ~09:00 and ~11:45). Its SHA256SUMS line was re-hashed on 2026-11-08 after the fresh-eyes review
found the mismatch. No data file changed.
