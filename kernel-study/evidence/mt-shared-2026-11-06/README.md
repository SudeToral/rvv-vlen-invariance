# 4-thread memory traffic with shared caches, aligned output, fair vec_dot baseline (2026-11-06)

Method fix after the R7 review (M1 output alignment, M2 baseline tuning, M4 shared caches; JOURNAL
2026-11-06). Tools validated first (`insn-count/mt-validate.sh`: mtsim = csim on one trace, = pysim.py
--mt on 4-thread traces, 12/12). Predictions P1-P6 pre-registered (JOURNAL 2026-11-06).

Runs (`insn-count/run-mt.sh`, VLEN 256, 4 threads, round-robin batch 64, 64-B aligned output; driver
runs each thread's share, llama.cpp chunking): k1-8way-sg/ = raw results/mt/20261105T220029Z (104
cases: K1 cluster 4 x 32K/4w L1 + shared 512K/8w L2; SG2044 cluster 4 x 64K/2w + shared 2M/16w L2
+ 64M/16w L3; seeds 1-3); k1-16-512way/ = raw results/mt/20261105T222224Z (72 K1 cases, shared L2
16-way and 512-way, seeds 1-3). Tables: `python3 insn-count/mt_table.py <run dir>`.
Metric: memory B/MAC = (last-level fills + kernel-data write-backs) x 64 / MACs of all threads.
Baselines: vecdot = upstream (16-token chunks); vecdott = L2/2 token-chunk rule; best vec_dot = best tc
of {16, rule, 32, 64, 128 (, 256, 512)} per shape, tokens and cache (oracle, chosen on the seed mean).

## Result: ours vs a tuned vec_dot, memory B/MAC (mean of 3 seeds)

| cache (shared L2) | best vec_dot pp128 / pp512 | ours vlar pp128 / pp512 | ours vs best | ours vs upstream vecdot |
|---|---|---|---|---|
| K1 8-way | 0.0832 / 0.0805 | 0.0275 / 0.0504 | -67% / -37% | -80% / -63% |
| K1 16-way | 0.0392 / 0.0359 | 0.0266 / 0.0520 | -32% / +45% | -72% / -46% |
| K1 512-way | 0.0215 / 0.0174 | 0.0258 / 0.0567 | +20% / +225% | -67% / -28% |
| SG2044 (16-way) | 0.0139 / 0.0077 | 0.0152 / 0.0090 | +9% / +16% | +9% / +16% |

All orderings hold in 3/3 seeds. Per shape (every associativity): ours is 1.14-2.15x a tuned vec_dot on
the three k = 896 shapes; on 896x4864 tuned vec_dot falls from 0.157-0.163 (8-way: 4 threads x 16
weight rows = 331 KB conflict-thrash an 8-way L2 with hashed pages; seed spread +-15%) to 0.060
(16-way) and 0.020 (512-way), while ours stays 0.074-0.089 at pp512 (partial-sum round trips).

## Reading

1. The K1 4-thread advantage over a tuned vec_dot is an ASSOCIATIVITY ARTIFACT (8-way only), like the
   single-thread one in R4. With a tuned token chunk vec_dot moves less than our kernel at 512 ways.
2. Robust at every associativity: ours moves 28-80% less than UPSTREAM vec_dot (fixed 16-token chunks)
   and less than the L2/2-rule vec_dot (9-77%). But most of that gap is closed by tuning vec_dot's
   token chunk alone (best tc = all tokens up to 256-512 in most cells): upstream's chunking, not the
   tiled kernel, is the main traffic lever in this model.
3. Ours loses on k = 896 shapes at 4 threads in every cache (M3): llama.cpp's repack chunking gives
   small row ranges per call, so token blocking cannot reuse activations across row groups; plus
   FP32-scale bytes (SG2044 +9-16%).
4. Predictions: P2 and P3 wrong at 8-way, P3 right from 16-way (+45% / +225%); P4 right (+9/+16%);
   P6 right (largest tc best); P1 partly. P5 (batch size) not yet run.
