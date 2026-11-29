# R2 review response: sensitivity models, int16-pair gemv, GCC vs clang (2026-11-04)

Responds to the independent R2 review (JOURNAL 2026-11-04): M1 shared-pipe assumption, M2 GCC register
copies, M3 issue limits, plus the decode fix. Same matrix as evidence/datapath-r2-2026-11-04/ (4 Qwen
shapes, pp128 + decode, VLEN 128-1024, seed 0x19b4a73d), MAC-weighted per MAC.

Files: gcc/ and clang/ (datapath.csv, table.txt, build-*.txt, raw.tar.gz; raw dirs
results/datapath/20261104T115411Z and 20261104T120046Z), harness/ (correctness logs: GCC 8 configs
from results/vla-kernel/20261104T114832Z, clang 4 VLENs from results/vla-kernel/clang-20261104T115901Z),
sources as run (kdp.c, dp_table.py, run-counts.sh, build.sh, vla_q8.{c,h}, harness.c,
riscv64-clang19.cmake).
Regenerate: `PLUGIN=kdp insn-count/run-counts.sh` (GCC) and `DEFAULT_BUILD=rv64-clang PLUGIN=kdp
insn-count/run-counts.sh`; tables `[BUILD=rv64-clang] python3 insn-count/dp_table.py datapath.csv`.

## Changes

- kdp: memory (vector load/store) and whole-register-move (vmv<nr>r.v) bits/beats as extra columns.
- Models (dp_table.py), DLEN <= VLEN only: shared = beats in one pipe; split = max(ALU, memory)
  beats (separate LSU, perfect overlap); nocopy = shared without vmv<nr>r; issueN = max(insn/N,
  shared); issue2s = max(insn/2, ALU, memory). All assumptions, none measured on hardware.
- vla_gemv_q8_0_q8_0_pair (driver `vlap` = vlar gemm + pair gemv): vwmul.vx + vwmacc.vx at e8->e16
  for two k positions, one vwadd.wv into int32. Precondition: activations in [-127, 127] (E5).
- clang 19.1.1 build of llama.cpp + kernel + driver (GGML_OPENMP=OFF, GNU as for upstream inline asm).

## Validation

- GCC kdp run vs frozen kdp run and vs kcount (QEMU 8.2): 242 common runs, 0 differing fields.
- Harness: GCC 8/8 configs PASS, clang VLEN 128/256/512/1024 PASS (incl. 16x1 at 256 and vec_dot).
  Pair gemv checked on activations clamped to [-127, 127] with its own reference, 3 cache settings,
  498 checks/config, 0 mismatches; all-128 weights give the worst case 2 x 128 x 127 = 32512.
  Info: on raw activations incl. -128 the pair gemv differs in 3968/37696 outputs (overflow is real).
  Planted mutant (a[i] instead of a[i+1], GCC, VLEN 256): 72000/113088 outputs differ, FAIL.

## Results

Bits per MAC (vl x widest EEW) and its split, VLEN-independent unless noted:

| | GCC 14 | clang 19 |
|---|---|---|
| vec_dot prompt = decode | 49.1-49.7 (ALU 33.1, mem 16.0) | same bits |
| 16x1 prompt / decode (VLEN 256) | 86.2 / 92.5 (copies 33.0) | 54.2 / 60.6 (copies 1.05) |
| ours vlar prompt | 43.0 (ALU 39.1, mem 2.9, copies 1.0) | same |
| ours vlar decode | 62.0 (ALU 51.4, mem 9.7, copies 1.0) | same |
| ours vlap decode | 62.0 (ALU 35.4, mem 9.7, copies 17.0) | 46.0 (ALU 35.4, copies 1.0) |

Instructions per MAC, VLEN 128 / 256:

| | GCC 14 | clang 19 |
|---|---|---|
| vec_dot | 0.604 / 0.604 | 0.572 / 0.572 |
| 16x1 prompt / decode (256) | 0.360 / 0.661 | 0.392 / 0.598 |
| ours vlar prompt | 0.452 / 0.227 | 0.516 / 0.259 |
| ours vlar decode | 0.515 / 0.261 | 0.593 / 0.299 |
| ours vlap decode | 0.513 / 0.260 | 0.559 / 0.282 |

clang's extra instructions in our kernels are a vsetvli per inner iteration (vle8 at e8/mf2 then
vsext at e16/m1; GCC keeps e16 for both) plus loop bookkeeping; vector bits identical.

Cost models, ours / vec_dot (same compiler), DLEN 128 (VLEN 128 | 256):

| model | prompt vlar GCC | prompt vlar clang | decode vlar GCC | decode vlap GCC | decode vlap clang |
|---|---|---|---|---|---|
| shared | 0.86 / 0.83 | 0.86 / 0.83 | 1.19 / 1.19 | 1.19 / 1.19 | 0.88 / 0.88 |
| split | 1.11 / 1.11 | 1.11 / 1.11 | 1.45 / 1.45 | 1.45 / 1.45 | 1.01 / 1.01 |
| nocopy | 0.85 / 0.81 | 0.85 / 0.81 | 1.17 / 1.17 | 0.87 / 0.86 | 0.87 / 0.86 |
| issue1 | 0.75 / 0.56 | 0.90 / 0.59 | 0.85 / 0.80 | 0.85 / 0.80 | 0.98 / 0.63 |
| issue2 | 0.86 / 0.83 | 0.86 / 0.83 | 1.19 / 1.19 | 1.19 / 1.19 | 0.88 / 0.88 |
| issue2s | 1.04 / 1.04 | 1.10 / 1.10 | 1.35 / 1.35 | 1.35 / 1.35 | 0.99 / 0.99 |

## Reading

1. Prompt: ours wins on every model except the split-pipe ones (+4..11%); the advantage is load
   traffic (2.9 vs 16 bits/MAC) and instructions, not ALU work. Compiler-independent in bits.
2. 16x1 comparison is compiler-dependent: ours -50% bits vs 16x1 with GCC, -21% with clang (M2 confirmed).
3. Decode: the pair gemv is worth it only if the compiler avoids the vmv4r copy. With clang it takes
   decode from a loss on every vector model (1.19-1.45) to parity-or-better (0.88-1.01); with GCC 14 it
   changes nothing in bits (ALU -16, copies +16). Shipping it upstream would need a GCC-proof form.
4. Instruction-count advantages shrink with clang (prompt -25% -> -10% vs vec_dot at VLEN 128;
   decode vlar becomes +4%, vlap -2%). Instruction claims must name the compiler.
