# Sharing- and partial-sum-aware blocking (rule 2, vlav; private partial sums, vlaw), 4 threads, shared caches (2026-11-06)

This is the follow-up to evidence/mt-shared-2026-11-06/ (method, tools and baselines are the same). The goal, set by the
user on 2026-11-06, was to beat an ORACLE-tuned vec_dot on memory traffic at 4 threads, robustly across associativity,
and to confirm that on held-out shapes. Every prediction was written to JOURNAL.md before its run:
- rule 2: JOURNAL ~17:30;
- Qwen2.5-1.5B held-out: ~18:00;
- vlaw and Llama-3.2-1B: ~21:00 (P-W1..P-W5).

## Kernels (src/vla_q8.c, `vla_gemm_q8_0_q8_0_blocked`)
- **vlar** (default, cost rule) and **vlav** (token rule 2). Rule 2 sets half = L2 share / 2.
  - Case A, if all of k fits (nb x 2304 B <= half): no k-chunks, and all tokens go in one block.
  - Case B otherwise: kb = L1 rule, and the token block is the largest that fits half next to the weight chunk,
    with its partial sums counted. Blocks are balanced in size.
- **vlaw** = rule 2 + private contiguous partial sums (`vla_q8_set_psum_private(1)`). Between k-chunks, the partial
  sums wait in a ty x 4 x 64 FP32 buffer, and s is written only at the last chunk.
  - Why: s has a row stride of rows x 4 B. When that is a multiple of 2 KiB, the partial sums fall into only a few
    L2 sets.
  - vlaw was designed POST HOC on Qwen2.5-1.5B, so that model is a dev model for vlaw. Llama-3.2-1B was chosen, and
    its predictions written, before any vlaw run on it.
- Correctness:
  - raw/harness-v2 and raw/harness-vlaw were run with `vla-kernel/run.sh`.
  - All blocked cases are bit-identical to the reference at VLEN 128/256/512/1024, GCC with and without Zvfh. This
    covers rules 0-3 (rule 3 = vlaw), 3 cache settings, and an uneven 64x4864x150 case.

## Runs (src/run-*.sh; VLEN 256; 4 threads; round-robin batch 64; 64-B aligned output)
Hierarchies:
- K1 cluster: 4 x L1 32K/4w and a shared L2 of 512K. The L2 is 16-way (main configuration, Linux k1.dtsi); 8-way and
  512-way are sensitivity configurations.
- SG2044 cluster: 4 x L1 64K/2w, shared L2 2M/16w and L3 64M/16w.
- Seeds 1-3 (page-hash). The replacement policy is LRU unless stated otherwise.

| raw/ | what |
|---|---|
| p5-batch1, p5-batch4096 | P5: round-robin batch size (<= 0.4% change vs batch 64) |
| 1t-aligned-8way, 1t-aligned-512way | single thread with aligned output (seed 1) |
| sweep | ty/kb blocking sweep (src/run-sweep.sh): the right ty/kb gives 896x4864 0.023 at every associativity |
| vlao | slice-outer variant: bit-exact, but its traffic FAILS (64-row line layout); negative result |
| v2-dev-a/b | vlav (and vlar control) on Qwen2.5-0.5B |
| qwen15-heldout-a/b | Qwen2.5-1.5B with rule 2 frozen (held-out for vlav; dev for vlaw) |
| repl-qwen, repl-llama | random and tree-PLRU replacement (mtsim-pol = src/mtsim.c, `/rand`, `/plru`) |
| vlaw-dev-a/b | vlaw on both Qwen models (baselines come from the dirs above, same code paths) |
| llama-heldout-a/b | Llama-3.2-1B: upstream vec_dot, token-chunk sweep, L2/2 rule, vlav, vlaw |

- Each raw dir has its own build-info-rv64-default.txt.
- src/driver.c is the final version, which adds vlaw. Earlier runs used the previous build, which had identical code
  paths for the other kernels.
- Tables (they reproduce byte for byte):
  - `python3 src/mt_table.py ../mt-shared-2026-11-06/k1-16-512way ../mt-shared-2026-11-06/k1-8way-sg raw/v2-dev-a
    raw/v2-dev-b raw/qwen15-heldout-a raw/qwen15-heldout-b raw/vlaw-dev-a raw/vlaw-dev-b` gives table-dev.txt;
  - `python3 src/mt_table.py raw/llama-heldout-a raw/llama-heldout-b` gives table-llama.txt.

## Main result: memory B/MAC, fills + write-backs (3-seed mean; all orderings hold in 3/3 seeds)

| set | cache | oracle vec_dot pp128 / pp512 | vlaw pp128 / pp512 | vlaw vs oracle |
|---|---|---|---|---|
| Llama-3.2-1B (held-out) | K1 16-way | 0.3356 / 0.3342 | 0.0213 / 0.0214 | -94% / -94% |
| | K1 8-way | 0.3213 / 0.3202 | 0.0218 / 0.0219 | -93% / -93% |
| | K1 512-way | 0.4790 / 0.4791 | 0.0200 / 0.0200 | -96% / -96% |
| | SG2044 | 0.0109 / 0.0047 | 0.0121 / 0.0057 | +10% / +21% (loss) |
| Qwen 0.5B + 1.5B (dev) | K1 16-way | 0.3189 / 0.3180 | 0.0226 / 0.0244 | -93% / -92% |
| | SG2044 | 0.0121 / 0.0059 | 0.0135 / 0.0071 | +11% / +20% (loss) |

Per shape, K1 16-way pp512 (vlaw / oracle vec_dot):

| model | shape | vlaw / oracle |
|---|---|---|
| Llama | 512x2048 | 1.13x |
| Llama | 2048x2048 | 0.98x |
| Llama | 8192x2048 | 0.89x |
| Llama | 2048x8192 | 0.03x |
| Qwen 0.5B | k=896 shapes | 1.40-1.52x |
| Qwen 0.5B | 896x4864 | 0.41x |
| Qwen 1.5B | 256x1536 | 1.34x |
| Qwen 1.5B | 1536x1536 | 1.56x |
| Qwen 1.5B | 8960x1536 | 1.42x |
| Qwen 1.5B | 1536x8960 | 0.03x |

Replacement policy, K1 16-way, down projection (best vec_dot vs vlaw):
- Llama 2048x8192: random -92%, PLRU -97%.
- Qwen 1536x8960 and 896x4864: also survive random and PLRU (repl-qwen; JOURNAL ~20:30).

## Reading (honest)
1. **Where the aggregate win comes from.** It comes from one shape class: the down projection with large k
   (k = 8192, 8960, and partly 4864).
   - Upstream vec_dot's 16x16 block keeps 16 weight rows of k x 34/32 B each. Four threads need 4 x 16 x 34/32 x k B.
     That exceeds a 512 KiB shared L2 for k > ~7.7K, and the traffic collapses to 0.7-1.1 B/MAC.
   - Ours stays at 0.02-0.03 B/MAC.
   - This is an analytic explanation that matches the observed thresholds. An explicit k sweep has not been done.
2. **Other shapes on K1 16-way.** Ours ranges from -13% to +56% vs the oracle (up to 2.2x on the 512-way
   diagnostic). k=2048 (Llama) is the only non-collapse class where ours wins (about -8% MAC-weighted). By the same
   analysis, vec_dot's 16 rows no longer fit L1 once k > ~1.9K.
3. **SG2044** (64 MiB L3 holds everything): ours loses 10-21% everywhere, because of FP32-scale bytes and the
   remaining write-backs.
4. **The write-back mechanism.**
   - P-W1 failed as written: the "write-backs ~ output lines" denominator was wrong. Case A cells, which have no
     partial sums, already sit at 1.1-1.45x.
   - vlaw does cut write-backs 2.5-17x where vlav spilled partial sums (e.g. Llama 8192x2048 22x -> 1.3x output
     lines).
   - At k >= 4864 a residual 4.4-4.9x remains. It is unexplained.
5. **What the private buffer costs.** It does not help everywhere: 896x4864 is +7% and 256x1536 is +12% vs vlav.
6. **Limits of this evidence.**
   - All numbers are simulated caches from QEMU address traces. They measure traffic, not time.
   - There is no hardware run.
