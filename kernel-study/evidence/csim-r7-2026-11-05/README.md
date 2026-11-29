# R7: csim vs an independent Python LRU (pysim.py) on recorded traces; R4 outliers; write-backs (2026-11-05)

Pre-registered criterion (JOURNAL 2026-11-05): every counter of every hierarchy equal, exactly.
`insn-count/run-r7.sh` (raw results/r7/20261104T210839Z, 21 min): csim records each accessed line
before page mapping (trace=, consecutive same-line accesses merged; merge checked exact on vla
128x896x128: csim counts identical with tracecoal=0/1, pysim identical on both traces); pysim.py
replays it (OrderedDict-per-set true LRU, own splitmix64 page hash, written from csim's documented
semantics). Table: `python3 insn-count/r7_table.py <raw dir parent> ../model-r4-2026-11-02/compare-k1-512way.csv`.

## Result 1: csim is exact - 15/15 traces MATCH (table.txt)

~590 M line records; kernels vecdot, vecdott, x16, vla, vlar, vlak; caches K1 4/8-way, K1 512-way L2,
SG2044 2/4/16-way 3-level, 4-thread shares; map hash and virt; seeds 0 and 3; shapes up to 4864x896x512.
(Same semantics, implemented independently; it does not validate the semantics themselves against
hardware: LRU, write-allocate, non-inclusive, no prefetch remain assumptions.)

## Result 2: the R4 outliers (K1 L2 512-way, L2 fill B/MAC)

| case | csim | fully assoc. | kernel-only | cold | model | cause |
|---|---|---|---|---|---|---|
| 128x896x512 (all kernels) | 0.0133-0.0152 | = csim | >= csim | 0.0045 | 0.0065 | model: warm activations (487 KB) assumed resident, but outputs (262 KB) evict them |
| vlar 4864x896x512 | 0.0187 | 0.0090 | 0.0188 | 0.0045 | 0.0089 | conflicts: 512 ways = 16 sets, hashed pages overfill sets near capacity |
| vlak 4864x896x512 | 0.0777 | 0.0252 | 0.0779 | 0.0045 | 0.0230 | conflicts |
| vecdott 4864x896x512 | 0.0123 | 0.0088 | 0.0122 | 0.0045 | 0.0086 | conflicts |

Model is right for a fully associative cache at 4864x896; at 128x896x512 its warm() term is wrong
(should require activations + outputs <= capacity). Prediction "LRU cyclic thrash" was wrong for the
4864 cases (they are conflicts) and partly right for 128x896x512 (capacity, not conflicts).

## Result 3: write-backs change the K1 headline (existing traffic data, mem_wb column)

Fill-only tables hid them. MAC-weighted B/MAC, VLEN 256, ours = vlar, base = tuned vec_dot (vecdott):

| case | fills ours / base | fills + write-backs ours / base |
|---|---|---|
| K1 1t pp128 (8-way, seed 1) | 0.0206 / 0.0247 (-17%) | 0.0233 / 0.0274 (-15%) |
| K1 1t pp512 (8-way, seed 1) | 0.0251 / 0.0297 (-15%) | 0.0339 / 0.0338 (tie) |
| K1 4t pp128 (512-way, 3 seeds) | 0.0396 / 0.0871 (-55%) | 0.0436 / 0.0927 (-53%) |
| K1 4t pp512 (512-way, 3 seeds) | 0.0622 / 0.0863 (-28%) | 0.0902 / 0.0920 (-2%, tie) |
| SG2044 1t pp512 (L3 = memory) | 0.0051 / 0.0049 | same (no write-back inside the kernel) |

Source: 896x4864 at pp512 (k = 4864, cost rule -> one token block of all 512 tokens): ours writes
back 0.054 B/MAC (tuned vec_dot 0.002) and its fills double vs pp128 (0.087 vs 0.038). A row group's
FP32 partial sums (64 x 512 x 4 B = 128 KB) fill the 4-thread L2 share and round-trip once per
k-chunk (~50 chunks). The blocking rule budgets weights and activations, not the output partial sums.
Caveat: csim counts only write-backs triggered inside the kernel; dirty lines still cached at the end
(at least the outputs, rows x tokens x 4 B, the same for every kernel) are not counted (SG2044 0).
