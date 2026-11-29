# Memory traffic with write-backs (R7 step a), 2026-11-05

Same sweep as R5 (`insn-count/run-seeds.sh`: seeds 1-5 with E7 caches, seeds 1-3 with K1 L2 512-way at
nth 4; kernels vecdot vecdott vlak vlab vlar; pp128 + pp512; VLEN 256 in tables), csim with the
kernel-data write-back counters (mem_wbk + flushk; validated vs pysim, ../csim-r7-2026-11-05 + JOURNAL).
seeds.txt lists the raw dirs (results/traffic/...); per-seed traffic.csv copied in seed-N[-512way]/.
Tables: `METRIC=wb python3 insn-count/seeds_table.py seeds.txt` (table-fill-wb.txt) and without METRIC
(table-fill.txt, = R5 numbers: reproduces 512-way 4t 0.0871/0.0396 and 0.0863/0.0622, 8-way pp512 1t
0.0296/0.0245). Memory columns: fills + write-backs of kernel data; SG L2 columns fills only.

## Headline: ours (vlar, kernel default) vs tuned vec_dot (vecdott), memory B/MAC, mean [min..max]

| case | fills only | fills + write-backs | robust (criterion R5) |
|---|---|---|---|
| K1 1t pp128 (8-way) | 0.0205 vs 0.0263 (-22%) | 0.0235 vs 0.0293 (-20%) | yes, 5/5 |
| K1 1t pp512 (8-way) | 0.0245 vs 0.0296 (-17%) | 0.0326 [0.0301..0.0341] vs 0.0338 [0.0321..0.0355] (-4%) | NO: tie (4/5, spreads overlap) |
| K1 4t pp128 (512-way) | 0.0396 vs 0.0871 (-55%) | 0.0439 vs 0.0928 (-53%) | yes, 3/3 |
| K1 4t pp512 (512-way) | 0.0622 vs 0.0863 (-28%) | 0.0904 vs 0.0919 (-2%) | 3/3 but tiny: tie |
| K1 4t pp512 (8-way) | 0.0620 vs 0.1337 | 0.0919 vs 0.1394 (-34%) | yes, but vec_dot conflict-inflated (8-way) |
| SG2044 mem 1t pp128 / pp512 | 0.0117 / 0.0051 vs 0.0111 / 0.0049 | 0.0146 / 0.0080 vs 0.0139 / 0.0077 (+5% / +4%) | robust loss (FP32 scales) |
| SG2044 mem 4t pp128 / pp512 (new) | - | 0.0157 / 0.0094 vs 0.0198 / 0.0133 (-21% / -29%) | yes, 5/5 (not yet explained) |

Ablations under fills + write-backs: at K1 4t pp512 always-block (vlab) beats the cost rule (512-way
0.0825 vs 0.0904, -10% vs tuned vec_dot): smaller token blocks keep the partial sums smaller. The
cost rule is no longer the best of our variants there (it was under fills only). Source of the pp512
loss: 896x4864 (../csim-r7-2026-11-05 README, result 3).
