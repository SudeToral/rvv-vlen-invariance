# Fair vec_dot baseline: row block + token chunk tuned per shape and cache (2026-11-07)

This answers review question 2 on E7-V2: was the -94% headline a weak baseline? Predictions P-RB1..P-RB6 were written
to JOURNAL.md (2026-11-07) before the runs.

## Setup
- **What changed:** driver.c has a `VECDOT_RB` variable (vecdott only; not upstream behaviour). It sets the rows per row
  chunk and per block; upstream uses 16. Same pipeline, metric and caches as evidence/blocking-v2-2026-11-06 (src/run-repl.sh).
- **Caches and runs:** K1 cluster, 4 threads, shared 512 KiB L2 at 16-way (main) and 512-way, LRU, seeds 1-3, pp512
  (plus pp128 on 2048x8192).
- **raw/rb-sweep-1** (src/run-rb.sh, 31 cases):
  - 2048x8192: rb {1,2,4,8} x tc {16,32,48};
  - 2048x2048: rb {1,2,4,8} x tc {32,128,512};
  - an rb-16 check cell. It reproduces the earlier vecdott-tc128 cell exactly.
- **raw/rb-sweep-2** (src/run-rb2.sh, 59 cases):
  - all other Llama-3.2-1B and Qwen dev shapes;
  - k <= 2048: rb {2,4} x tc {64,128,256};
  - large k: rb {1,2} x tc {24,32,40};
  - 2048x8192: tc {24,40,64} at rb 1.
- **Tables** (they reproduce byte for byte from the frozen inputs):
  - table-fair-llama.txt and table-fair-dev.txt: `MT_SHAPES=... MT_TOKENS=512 python3 src/mt_table.py <dirs>`. The exact
    command lines are in JOURNAL 2026-11-07 ~17:00. The inputs are ../blocking-v2-2026-11-06/raw/*,
    ../mt-shared-2026-11-06/* and raw/*.
  - l2-traffic-fair.txt: `python3 src/l2_fair.py`.
- **Oracle row:** "best vec_dot (oracle tc)" now picks the best (rb, tc) per shape and cache from the grid.
  "best vec_dot (tc, rb 16)" is the old oracle, which tuned the token chunk only.

## Results: memory B/MAC, pp512, 3-seed mean (all orderings robust in 3/3 seeds)

| set | cache | tuned vec_dot | vlaw | vlaw vs tuned |
|---|---|---|---|---|
| Llama-3.2-1B (held-out) | K1 16-way | 0.0251 | 0.0214 | -14% |
| | K1 512-way | 0.0176 | 0.0200 | +14% |
| Qwen 0.5B + 1.5B (dev) | K1 16-way | 0.0277 | 0.0244 | -12% |
| | K1 512-way | 0.0195 | 0.0239 | +23% |

Per shape:
- **Large-k down projections:** ours wins. On 16-way: 0.52x (1536x8960), 0.57x (2048x8192), 0.82x (896x4864). On
  512-way: 0.77-0.88x, except 896x4864 at 1.21x.
- **Every other shape:** ours loses, 1.14-1.82x on 16-way and up to 2.2x on 512-way.

Upstream's 16-row block collapses at large k. rb 1-2 with a token chunk of 32-48 removes the collapse (0.74 -> 0.039
B/MAC on 2048x8192).

## L2 traffic (L1 misses x 64 / MAC), 16-way pp512, same best-memory vec_dot variant vs vlaw

| shape class | vlaw vs tuned vec_dot |
|---|---|
| large k (4864-8960) | 13-15x less |
| k = 1536-2048 | 3.3-3.8x less |
| k = 896 | 4-7x MORE |

Why k = 896 is worse: rule 2's Case A keeps the whole k when one row group's weights fit half the L2 share. At k = 896
that is 64.5 KiB, which does not fit the 32 KiB L1.

## Reading
Against a vec_dot tuned per shape and per cache, our single untuned rule does not dominate:
- large-k down projections: ours is better on both memory and L2 traffic;
- k = 1536-2048: a trade-off, about 1.5x more memory for about 3.5x less L2 traffic;
- k = 896: ours is worse on both.

The traffic study is closed here (user decision, 2026-11-07). The k = 896 Case-A flaw is reported, not fixed.

## Limits
- The grid is coarse, so the tuned oracle may be slightly better than reported.
- The oracle is chosen per cache from the same runs, which favours vec_dot.
- A vec_dot with one fixed (rb, tc) for all shapes, a realistic middle ground, was not measured.
- These are simulated caches, not time.
