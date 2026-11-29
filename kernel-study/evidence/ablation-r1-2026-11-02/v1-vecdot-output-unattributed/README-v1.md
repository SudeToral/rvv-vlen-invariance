# R1 ablations (review 2026-11-02): is the E7b traffic win the tile or the blocking?

All variants below are NOT upstream behavior; they exist only to make the comparison fair.
Driver kernels (insn-count/driver.c), all told the simulated cache sizes like `vlab`:

| name | what | review item |
|---|---|---|
| vecdott | llama.cpp vec_dot (real kernel, 16x16 inner blocking), token chunk = (L2/2)/(nb*34 B) instead of 16 | R1a |
| x16t | llama.cpp 16x1 gemm called once per token block (L2/2 rule), VLEN 256 only | R1b |
| vlat | our unblocked kernel, same driver token blocking = "token-only" | R1c |
| vlak | our blocked kernel told L2 = 1 TiB = "k-only" (its 64 KiB stack cap still limits the token block to 26 groups at k = 4864) | R1c |
| vlab/2, vlab*2, vlab/4 | our blocked kernel told 1/2, 2x, 1/4 of the real sizes (`TELL=1/2` etc. in run-traffic.sh) | R1d |

Exactness: every variant gives the same checksum as its original (896x896x128, 896x4864x128,
896x4864x130, 128x896x7 at VLEN 256); each output is still computed inside one kernel call, in
the same order. Harness-level bit checks were not rerun (R6 pending).

Runs: `KERNELS=vecdott`, `KERNELS="x16t vlat vlak"`, `TELL=1/2|2/1|1/4 KERNELS=vlab`
insn-count/run-traffic.sh (raw: results/traffic/20261102T083548Z, ...084322Z, ...084449Z,
...084534Z, ...084616Z). Table: `python3 insn-count/r1_table.py` -> table.txt. Baselines from
../traffic-baseline-2026-11-01/ and ../idea-b-2026-11-02/. Single page-hash seed (R5 open).

## Result (VLEN 256, pp128, MAC-weighted over the 4 Qwen shapes, fill bytes per MAC; VLEN 128 same for these rows except vla/vlat)

| kernel | K1 mem, 1 thr | K1 mem, 4 thr | SG2044 L2, 1 thr | SG2044 L2, 4 thr |
|---|---|---|---|---|
| vec_dot (upstream) | 0.067 | 0.161 | 0.061 | 0.064 |
| vec_dot tuned (vecdott) | 0.024 | 0.147 | **0.008** | **0.022** |
| 16x1 (upstream) / + token blocking | 0.266 / 0.266 | 0.262 / 0.262 | 0.245 / 0.245 | 0.029 / 0.029 |
| ours unblocked / token-only | 0.355 / 0.355 | 0.670 / 0.670 | 0.259 / 0.259 | 0.077 / 0.077 |
| ours k-only (vlak) | **0.024** | **0.056** | 0.016 | 0.026 |
| ours token + k (vlab, E7b) | 0.026 | 0.078 | 0.016 | 0.028 |
| vlab told 2x / 1/2 / 1/4 sizes | 0.024 / 0.036 / 0.059 | 0.064 / 0.168 / 0.182 | 0.016 / 0.016 / 0.020 | 0.026 / 0.031 / 0.035 |

Findings:
1. Token blocking (L2/2 rule) changes nothing for the 16x1 kernel or ours on these shapes
   (k = 896: all 32 groups already fit; k = 4864: blocks of 12 groups, but weights + activations
   still exceed L2). For our kernel, **k-blocking is the whole effect**; token blocking slightly
   hurts (vlab vs vlak, 4 threads 0.078 vs 0.056).
2. A cache-tuned vec_dot equals ours single-thread on K1 (0.024 vs 0.024) and is 2x better on
   SG2044 L2. Ours is better only with 4 threads on K1 (0.056 vs 0.147, from 896x4864).
3. Wrong sizes: over-estimating is harmless (2x = k-only); under-estimating degrades smoothly;
   at 1/4 (about K1 defaults on SG2044 L2) still below upstream vec_dot except K1 4 threads.
4. The 16x1 kernel cannot k-block (no partial sums in its interface), so it stays at 0.27.
