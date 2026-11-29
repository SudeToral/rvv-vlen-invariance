# vla_q8 correctness under QEMU (E4), 2026-10-31

Success criteria 5 and 6 (correctness part). Kernel: [vla-kernel/vla_q8.c](../../vla-kernel/vla_q8.c),
design in the [hypothesis card](../../docs/vla-tiled-kernel/hypothesis-card.md). Functional
evidence only; QEMU says nothing about speed.

## Method

[vla-kernel/harness.c](../../vla-kernel/harness.c) links the new kernel with the pinned
llama.cpp build's `libggml-cpu.a` (`31385c9c`; no code copied) and gives identical quantized
inputs to:

1. `vla_q8` (new): repack to 64-row groups with FP32 scales, gemm for 4-token groups, gemv for
   the remaining tokens (as upstream splits them).
2. llama.cpp `ggml_vec_dot_q8_0_q8_0`, one row x one token per call (today's fallback).
3. llama.cpp `ggml_gemm/gemv_q8_0_16x1_q8_0` (only where llama.cpp has and selects it: Zvfh build,
   VLEN 256).
4. An independent scalar reference written from the Q8_0 definition (own FP16 decoding via
   `ldexp`): exact int32 block sums, `d = d_w * d_a` in FP32, `acc = fmaf(sum, d, acc)` in block order.

225 cases per run, fixed seed `0x19b4a73d`: 13 model-like shapes (k 32..4864, rows 64..4864,
tokens 1..9 and 128), 6 edge patterns x 2 shapes (all -128, all 127, alternating, zero, FP16
subnormal and largest scales), 200 random shapes (rows 64..192, k 32..1280, tokens 1..9,
random pattern). Inputs and outputs end at a PROT_NONE page (out-of-bounds access faults);
outputs are pre-filled with NaN (unwritten values fail). Side checks: FP16->FP32 for all 65536
inputs (kernel vs reference vs ggml), `vla_q8_0_supported()` on model shapes and rows % 64 != 0.

Matrix ([run-matrix.sh](../../vla-kernel/run-matrix.sh)): VLEN 128/256/512/1024 x
{harness linked to `rv64-default` on a Zvfh CPU, linked to `rv64-nozvfh` on a CPU with
`x-zvfh=false,x-zvfhmin=false`}. The kernel object is built with `-march=rv64gcv` (no Zfh/Zvfh;
the source refuses to compile otherwise).

## Result

| | VLEN 128 | 256 | 512 | 1024 |
|---|---|---|---|---|
| vla_q8, Zvfh build | 0 / 298,688 differ | 0 | 0 | 0 |
| vla_q8, no-Zvfh build and CPU | 0 | 0 | 0 | 0 |
| llama.cpp vec_dot | 0 | 0 | 0 | 0 |
| llama.cpp 16x1 repack | not available | 0 (Zvfh build) | not available | not available |

"0" = bit-identical to the reference for every output. FP16 decoding identical for all 65536
inputs; support predicate correct. Quantizer side check (info): `quantize_row_q8_0` and
`ggml_quantize_mat_q8_0_4x1` gave identical blocks on 50 x 4 x 896 random values.

Why `vec_dot` is bit-identical too: its per-block line `sumf += sumi*(dx*dy)` compiles to
`fmadd.s` (GCC contracts it by default; disassembly checked), the same operation and order as our
contract. A compiler that does not contract (e.g. `-ffp-contract=off`) would make it differ in
the last bit.

## Harness sensitivity check

Four deliberately broken kernel copies (not kept), VLEN 256, all detected:

| Mutation | Outputs not bit-identical |
|---|---|
| one of four gemm accumulations unfused (vfmul + vfadd instead of vfmacc) | 17,598 |
| gemv reads activation value i+1 | 26,048 |
| slice loop skips every second slice | 129,408 |
| gemm drops the first block | 129,565 |

## Assembly (vla_q8-rv64-default.dis.gz)

Innermost gemm loop, one iteration per value position i (22 instructions for 4 x vl MACs):
1 `vle8.v` (weights, unit stride), 4 `lbu` (activation bytes), 4 `vwmul.vx`, 4 `vwadd.wv`,
4 `vmv2r.v` (register copies inserted by GCC 14 around `vwadd.wv`, not in the source),
2 `vsetvli`, 2 `addi`, 1 `bne`. Per block and slice: `vle32.v` scales, 4 `vfmul.vf`,
4 `vfcvt.f.x.v`, 4 `vfmacc.vv`. No FP16 instructions.

## Files

summary.txt, vlen*-*.txt (full harness output per run), build-*.txt (flags, hashes), fp16-check.txt,
vla_q8-rv64-default.dis.gz, SHA256SUMS.
