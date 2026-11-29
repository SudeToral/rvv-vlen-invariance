# R4: analytical traffic model vs csim, after the fixes (2026-11-02)

Model: kernel-study/insn-count/traffic_model.py (fully associative LRU reuse-distance model).
Changes for R4: output write-allocate term (all kernels), cost rule + no stack cap + told sizes in
blocked(), vec_dot token chunk (vecdott), warm activations (driver warms them; first pass free if
they fit). The warm-activation term was found post hoc from residuals.

Compare: `python3 insn-count/traffic_model.py --compare SIM.csv ...` (nth = 1, VLEN 256, pp128-512,
4 Qwen shapes; levels below L1).
- compare-8way.csv: vs ../ablation-r1-2026-11-02/traffic-all.csv + ../token-rule-2026-11-02/traffic.csv
- compare-k1-512way.csv: vs traffic-k1-l2-512way.csv (diagnostic: K1 L2 with 512 ways, i.e.
  nearly fully associative; `K1L2WAYS=512 NTHS=1 TOKENS="128 256 512" KERNELS="vecdot vecdott x16
  vla vlak vlab vlar" insn-count/run-traffic.sh`, raw results/traffic/20261102T120459Z)

| cache | rows within 25% | median model/sim |
|---|---|---|
| SG2044 L2 + L3 (16-way) | 127/128 | 1.00 |
| K1 L2 (8-way, as simulated in E7) | 33/64 | 0.89 |
| K1 L2 (512-way diagnostic) | 69/84 | 0.98 |

Reading: the model is accurate where associativity is high. On K1's 8-way L2 it under-predicts
because of conflict misses (pseudo-random page mapping), which a fully associative model cannot
represent; raising the ways to 512 removes most of the gap (e.g. tuned vec_dot 896x4864x512: sim
0.0442 -> 0.0249, model 0.0248). Remaining outliers with 512 ways are at capacity edges
(working set ~80-95% of L2): 128x896x512 for every kernel (activations alone 95% of L2; model 0.45x)
and 4864x896 at pp256/512 for the blocked kernels (0.47x) and tuned vec_dot (0.70x). Not explained
yet; R7 (csim vs a plain Python LRU on a recorded trace) is the planned check.
Claim allowed: "within 25% on 127/128 cases for a 16-way hierarchy; on an 8-way L2 it is a lower
bound (conflict misses)". Replaces the earlier "~5%" claim, which held only for E7a's unblocked
kernels at pp128.

## Side result: K1 single-thread traffic vs tuned vec_dot depends on the assumed associativity

MAC-weighted memory B/MAC, K1 sizes, L2 512-way (this sweep) vs 8-way (token-rule / R1 evidence):

| tokens | tuned vec_dot 512-way | ours (vlar) 512-way | tuned vec_dot 8-way | ours 8-way |
|---|---|---|---|---|
| 128 | 0.0192 | 0.0201 (+5%) | 0.027 | 0.020 (-24%) |
| 256 | 0.0185 | 0.0205 (+11%) | 0.027 | 0.023 (-13%) |
| 512 | 0.0177 | 0.0197 (+11%) | 0.029 | 0.025 (-14%) |

The 8-way "win" comes from tuned vec_dot suffering more conflict misses; with high associativity
both are near the floor and ours pays its FP32-scale bytes. K1's L2 associativity is an assumption
(JOURNAL 2026-11-01 ~21:40). The cost rule still beats always-block / k-only at pp512 (0.0197 vs
0.0294 / 0.0476). 4-thread runs were not repeated with 512 ways.
