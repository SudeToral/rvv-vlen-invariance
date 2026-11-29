# R5: page-mapping seed variance (+ 4-thread associativity check), 2026-11-02

csim `seed=N` varies the pseudo-random page -> frame mapping (seed 0 = the mapping of all earlier
evidence). Criterion written before the results (JOURNAL ~15:00): an ordering is robust only if it
holds in every seed.

- table-8way.txt: seeds 1-5, caches as in E7 (K1 L2 8-way), pp128 + pp512, nth 1 + 4, kernels
  vecdot vecdott vlak vlab vlar (`insn-count/run-seeds.sh`; raw results/traffic/20261102T161130Z..181147Z)
- table-k1-512way-nth4.txt: seeds 1-3, K1 4-thread share with a 512-way L2 (diagnostic for
  associativity; raw 20261102T185333Z, 185843Z, 190431Z). An earlier attempt (183724Z..184626Z) is
  INVALID: K1L2WAYS did not reach the k1t4 spec (bug fixed in run-traffic.sh).
- counts-with-vlar.csv: instruction counts incl. vlar (results/insn-count/20261102T185106Z).
Regenerate: `python3 insn-count/seeds_table.py seeds.txt` (paths relative to kernel-study/).

## Result (VLEN 256, MAC-weighted, mean [min..max], seeds below tuned vec_dot)

| case | tuned vec_dot | ours (vlar) | robust? |
|---|---|---|---|
| K1 1t pp512 (8-way) | 0.0296 [0.0280..0.0314] | 0.0245 [0.0235..0.0252] | 5/5, but 8-way artifact (E7-M) |
| K1 4t pp128 (8-way) | 0.135 [0.119..0.165] | 0.042 [0.040..0.044] | 5/5 |
| K1 4t pp512 (8-way) | 0.134 [0.121..0.165] | 0.062 [0.062..0.063] | 5/5 |
| K1 4t pp128 (512-way) | 0.087 | 0.040 (-55%) | 3/3 |
| K1 4t pp512 (512-way) | 0.086 | 0.062 (-28%) | 3/3 |
| SG2044 L2 1t pp512 | 0.0078 [0.0075..0.0083] | 0.0088 [0.0086..0.0091] | 0/5: robust loss (+13%) |
| SG2044 L2 4t pp512 | 0.0275 [0.0267..0.0282] | 0.0273 [0.0269..0.0281] | 3/5: tie |

Our kernels vary ~2% across seeds; vec_dot variants up to ~30% (K1 4t, conflict-sensitive).
The cost rule is <= always-block and k-only in every 8-way seed; at K1 4t pp128 512-way it is
slightly worse than k-only (0.040 vs 0.035): there the block (17 groups) is just over the
threshold (16) - the rule is not exact at its boundary.
