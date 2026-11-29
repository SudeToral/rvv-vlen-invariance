# Activation quantizer range and ties (E5), 2026-11-01

Question: can llama.cpp's Q8_0 activation quantizers emit -128 (or anything outside [-127, 127]),
including on ties? Idea A (int16 accumulation of product pairs) is exact only if activations
are in [-127, 127]. Functional evidence under QEMU; source pinned at `31385c9c`.

## Quantizers under test (real compiled code from the pinned `libggml-cpu.a`)

- `quantize_row_q8_0` (arch/riscv/quants.c:32, RVV): vfredmax of |x|, `d = amax/127`,
  `id = d ? 1/d : 0`, `vfmul`, `vfncvt.x.f.w` to int16 (saturating, frm = round to nearest even),
  `vncvt` to int8 (truncating). Used by the vec_dot path.
- `ggml_quantize_mat_q8_0_4x1` (repack.cpp:52, scalar, Zvfh builds only): same d and id,
  `roundf` (ties away from zero), `fcvt.w.s rtz` (saturating int32), `sb` (low byte).
  Used by the repack path.

In both, a rounded value of +-128 would be stored as -128, so the question reduces to whether
|x*id| can reach 127.5.

## Argument

Rounding is monotone and |x| <= amax, so the largest |x*id| in a block is
p = fl(amax * fl(1 / fl(amax/127))). With unit roundoff u = 2^-24 and normal d,
p <= 127 (1+u)^2/(1-u) ~ 127 + 2.3e-5. If d is subnormal its relative error is larger, and
the measured worst case is 127.000031 (amax = 0x1.fc0096p-122, d subnormal). When
amax <= 0x1.fc0006p-122, 1/d overflows to inf and outputs are garbage (+-inf -> 0 or -1,
0*inf = NaN -> -1), but not -128.

## Method ([quant-range/](../../quant-range/), snapshot of the source here)

- math: all 2,139,095,039 positive finite amax, plain FP32 (same operations as both quantizers).
- binade: every amax in [1, 2) through both real quantizers (row = -amax, amax, the next float
  below each, 28 random values in [-amax, amax]). Power-of-two scaling of amax is exact for d and
  id while they are normal, so this binade stands for all normal amax.
- edges: every amax < 2^-120 (subnormal/zero d, inf id) and every amax in the largest binade.
- ties: 5,334 exact ties (amax = 127 * 2^e, x = (n + 0.5) * 2^e, e = -100..100 step 10).
- special: +-inf and +-NaN inputs (informational).
Matrix: VLEN 128/256/512/1024 x {`rv64-default` build on a Zvfh CPU, `rv64-nozvfh` build on
a CPU without Zvfh/Zvfhmin}. Command (in the VM): `./quant-range/run-matrix.sh` (18.5 min).

## Results

All 8 runs PASS. Per run:

| Part | Values per quantizer | -128 / outside [-127,127] | RVV vs scalar |
|---|---|---|---|
| math | 2,088,894,460 finite id; p in [126.999969, 127.000031] | p < 127.5 always | n/a |
| binade [1,2) | 268,435,456 | 0 / 0 | 586 values (random ties), 0 scales |
| amax < 2^-120 | 1,879,048,192 | 0 / 0 | 634 values, 0 scales |
| largest binade | 268,435,456 | 0 / 0 | 609 values, 0 scales |
| ties | 8,064 (5,334 ties) | 0 / 0 | 2,688 values; every tie as predicted (RVV to even, scalar away from zero) |

- +-amax always maps to exactly +-127 for normal d.
- 464,022,772 amax give p > 127 (still rounds to 127).
- 63 amax give d == 0 (all q = 0); 50,200,516 give id == inf.
- special: inf rows give -1 for the inf element and 0 elsewhere; NaN rows: the two quantizers
  choose different scales in 1/4 rows (RVV max ignores NaN; scalar MAX depends on position);
  no -128.
- Logs are identical across VLEN within each build (only the qemu_cpu line differs).

## Conclusion

Neither quantizer emits -128 for any finite input, and none of the inf/NaN cases we tested
produced one either. RVV and scalar quantizers differ only on exact ties (and NaN), which is
review finding F4: about 2 values per million random activations in these sweeps.
