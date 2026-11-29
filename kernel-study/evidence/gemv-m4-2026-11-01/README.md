# E6c: gemv at LMUL 4 (decode fix), 2026-11-01

What changed: vla_gemv_q8_0_q8_0 (1 token) now walks slices of VLEN/8 rows (e32 at LMUL 4;
int8 m1 -> int16 m2 -> int32 m4) instead of VLEN/16 (LMUL 2). Nothing else changed. The LMUL 2
gemv is kept as vla_gemv_q8_0_q8_0_m2 for ablation. gemm (prompt) is unchanged.
Why: E6 counts showed decode at VLEN 128 losing to vec_dot (0.990 vs 0.604 instr/MAC) because
each 7-instruction inner step covered only 8 rows. One token gives no reuse across tokens, so
the register budget the gemm spends on 4 token accumulators can go to wider slices instead.

Static: the inner loop is the same 7 instructions (vle8, lb, 2x addi, vsext.vf2, vwmacc.vx, bne)
in both gemvs (vla_q8-rv64-default.dis.gz); LMUL 4 does twice the rows per step.

## Correctness (correctness/, `./vla-kernel/run-matrix.sh`)
8/8 PASS (VLEN 128..1024 x 2 llama.cpp builds), 225 cases, 298,688 outputs each:
new (C + LMUL 4 gemv), C + LMUL 2 gemv, E4 base, vec_dot all 0 mismatches vs the independent
reference. Cases include token tails 1..9 (gemv path) with all data patterns (incl. -128).
Mutant (VLEN 128, Zvfh build): zero- instead of sign-extension in the LMUL 4 gemv only ->
26,621 mismatches in the new kernel, 0 elsewhere: the harness detects gemv faults.

## Counts (counts.csv, `./insn-count/run-counts.sh`, ~2 min)
Same setup as evidence/insn-count-2026-11-01 plus kernel m2 (C gemm + LMUL 2 gemv).
Instructions per MAC, MAC-weighted over the 4 Qwen2.5-0.5B shapes; decode (1 token):

| VLEN | vec_dot | 16x1 repack | E4 base | C, gemv LMUL 2 | **C, gemv LMUL 4** |
|---|---|---|---|---|---|
| 128 | 0.604 | - | 1.361 | 0.990 | **0.495** (-18% vs vec_dot) |
| 256 | 0.604 | 0.661 | 0.681 | 0.495 | **0.248** (-62% vs 16x1) |
| 512 | 0.604 | - | 0.340 | 0.248 | **0.124** |
| 1024 | 0.604 | - | 0.170 | 0.124 | **0.124** (vl capped at 64 rows) |

Prompt (128 tokens): unchanged vs E6 (gemm only): 0.440 / 0.220 / 0.110 / 0.055.
Determinism: 3 seeds identical (896x896x128, VLEN 256), as before.
Scalar share of the LMUL 4 gemv: 59% (unchanged; instructions halve in both classes).

Caveats: counts are not time. LMUL 4 operations may take about twice as long per instruction
on real hardware, so per-MAC cost in cycles may barely change on a machine whose vector unit
is narrower than VLEN; the gain is in fewer scalar and loop instructions. No vector register spills
(disassembly: only callee-saved registers and two scalars go to the stack, outside the inner loop). At VLEN 1024 a group of 64 rows already fits one LMUL 2 slice.
