# R2: vector datapath work per MAC (kdp plugin, QEMU 10.1.2), 2026-11-04

Review R2 (2026-11-02): instruction counts hide how much vector work each instruction does. An LMUL 4 op
can cost ~4x an LMUL 1 op when the datapath width (DLEN) is below VLEN. kdp reads live vl and vtype at
every executed vector instruction (QEMU >= 9.0 register API; 8.2 cannot).

Metric (kdp.c header): bits = vl x widest EEW of the vl-element operands (widening/narrowing 2*SEW,
loads/stores EEW x nf, whole-register nr x VLEN, mask ops 1 bit/element, scalar moves one SEW element,
reductions vl x source SEW). occ = same with vl = VLMAX (hardware that does not shorten on vl).
bD/oD = per-instruction ceil(bits/D), ceil(occ/D) summed, D = DLEN in {64, 128, 256, 512} ~ cycles
if the vector unit were the only bottleneck (assumption: one DLEN beat per cycle, no chaining effects).

Files: datapath.csv (raw = results/datapath/20261104T082841Z, `PLUGIN=kdp insn-count/run-counts.sh`),
table.txt (`python3 insn-count/dp_table.py datapath.csv ../../results/insn-count/20261102T185106Z/counts.csv`),
kdp.c, dp_table.py, run-counts.sh as run, build-*.txt (driver sha256 = those of the frozen count run).

## Validation

1. kdp on QEMU 10.1.2 vs kcount on QEMU 8.2.2: 242/242 runs, all instruction classes and checksums identical.
2. Hand check from objdump (option 3), 128x896x128, VLEN 256, both exact:
   - vla (C): 256 tiles x [28 x (32 x 2432 + 8704) + 4608] = 621,412,352 bits = kdp; DLEN 128 beats
     256 x 18,964 = 4,854,784 = kdp.
   - vec_dot: 16384 calls x (256 + 28 x 1568) = 723,517,440 bits = kdp; vl0 = 458,752 = one vmv.x.s
     (after `vsetivli zero,0`) per block, as predicted.
3. unk = 0 in every run (no undecoded vector instruction).

## Result (per MAC, MAC-weighted over the 4 Qwen shapes; full table in table.txt)

| | vec_dot | 16x1 (VLEN 256) | ours vlar | ours vs vec_dot |
|---|---|---|---|---|
| prompt bits/MAC | 49.1-49.7 | 86.2 | 43.0 | -12..-13% |
| prompt beats/MAC DLEN 128, VLEN 128 / 256 | 0.407 / 0.408 | - / 0.673 | 0.352 / 0.336 | -14% / -18% |
| prompt occ bits/MAC VLEN 256 / 1024 | 97 / 386 | 86 | 43 / 43 | -56% / -89% |
| decode bits/MAC | 49.1-49.7 | 92.5 | 62.0 | **+26% (loss)** |
| decode beats/MAC DLEN 128, VLEN 128 / 256 | 0.407 / 0.408 | - / 0.723 | 0.485 / 0.485 | **+19% (loss)** |

Reading: prompt keeps an advantage, smaller than the instruction one (-25..-90% instructions, -12..-18%
datapath). Decode instruction win (0.515 vs 0.604 at VLEN 128) turns into a datapath loss: the gemv
accumulates in 32-bit lanes (vsext 16 + vwmacc 32 + load 8 = 56 bits per MAC before epilogue), while
vec_dot keeps 16-bit products (vwmul -> e16, vwredsum at e16 = ~48). vec_dot's occupancy doubles with
each VLEN doubling because vl = 32 < VLMAX; ours does not (except decode at VLEN 1024: 64-row group <
LMUL 4 slice).
