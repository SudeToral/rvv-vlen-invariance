# R1 ablations (review 2026-11-02): is the traffic win the tile or the blocking?

All variants are NOT upstream behavior; they exist to make the comparison fair. Driver kernels
(insn-count/driver.c), told the simulated cache sizes like `vlab`:

| name | what | review item |
|---|---|---|
| vecdott | llama.cpp vec_dot (real kernel, 16x16 inner blocking), token chunk (L2/2)/(nb*34 B) instead of 16 | R1a |
| x16t | llama.cpp 16x1 gemm called once per token block (L2/2 rule), VLEN 256 only | R1b |
| vlat | our unblocked kernel + driver token blocking = token-only | R1c |
| vlak | our blocked kernel told L2 = 1 TiB = k-only (one token block) | R1c |
| `/2`, `x2`, `/4` suffix | told 1/2, 2x, 1/4 of the real sizes (`TELL=` in run-traffic.sh) | R1d |
| `v...` suffix | vecdott with its token chunk from a told L2 of 2x, 8x, 1/2 (other chunk rules for vec_dot) | R1a fairness |

Two fixes before this run (JOURNAL 2026-11-02 ~11:00): (1) vec_dot's output stores now go through a
named `vecdot_store` and are attributed (before, every vec_dot traffic number was ~4/k B/MAC too
low; old run kept in v1-vecdot-output-unattributed/); (2) the blocked kernel's 64 KiB stack cap on
the token block was removed (activation scales on the heap), which had split k = 4864 into two
token blocks.

Correctness after (2): run-matrix.sh 8/8 PASS, 0/298,688 non-identical per config
(correctness/, raw results/vla-kernel/20261102T095930Z). Ablation variants: checksums identical to
the originals on 4 shapes incl. a partial token block and a gemv tail.

Runs: raw results/traffic/20261102T100139Z (all kernels), ...100741Z /2, ...100850Z x2,
...102903Z /4, ...103201Z vecdott x2, ...103451Z vecdott x8, ...103739Z vecdott /2.
Table: `python3 ../../insn-count/r1_table.py traffic-all.csv /2=traffic-tell-1_2.csv ...` -> table.txt.
Single page-hash seed (R5 open).

## Result (VLEN 256, pp128, MAC-weighted over the 4 Qwen shapes, fill bytes per MAC)

| kernel | K1 mem 1 thr | K1 mem 4 thr | SG2044 L2 1 thr | SG2044 L2 4 thr | SG2044 mem 1 thr |
|---|---|---|---|---|---|
| vec_dot (upstream) | 0.070 | 0.165 | 0.064 | 0.069 | 0.011 |
| vec_dot tuned, best chunk rule tested | 0.027 | 0.144 | 0.011 | 0.027 | 0.011 |
| 16x1 (upstream) = 16x1 + token blocking | 0.266 | 0.262 | 0.245 | 0.029 | 0.011 |
| ours unblocked = ours token-only | 0.355 | 0.670 | 0.259 | 0.077 | 0.012 |
| **ours k-only (vlak)** | **0.020** | **0.055** | 0.012 | **0.022** | 0.012 |
| ours token + k (vlab) | 0.026 | 0.078 | 0.012 | 0.028 | 0.012 |
| vlak told 2x / 1/2 / 1/4 | 0.020 / 0.020 / 0.020 | 0.049 / 0.081 / 0.081 | 0.012 | 0.022 | 0.012 |

VLEN 128 identical except unblocked ours (0.44 / 1.19 / 0.26 / 0.12). Best vec_dot chunk per
column: L2/2 rule (our rule) everywhere except K1 4 thr (8x: 0.144).

Findings:
1. Token blocking adds nothing (16x1, ours) and hurts ours with 4 threads (0.078 vs 0.055).
   For our kernel **k-blocking alone is the effect**.
2. Ours k-only vs best tuned vec_dot: K1 -24% (1 thr), -62% (4 thr); SG2044 L2 +7% (1 thr,
   FP32-scale bytes; both near the floor of one weight pass), -18% (4 thr); SG2044 memory +5%.
3. Wrong sizes: k-only is insensitive to the told L2 (it ignores it) and to the told L1 single-thread;
   with 4 threads an under-told L1 costs ~1.5x (0.081). Upstream vec_dot (0.165) stays worse.
4. The 16x1 kernel cannot k-block (no partial sums in its interface): 0.27.
