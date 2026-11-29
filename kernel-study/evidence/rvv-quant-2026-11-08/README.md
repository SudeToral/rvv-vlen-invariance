# RVV activation quantizers for the repack path (item 5 / 5b, 2026-11-08)

## Why
- **The cost we had not counted.** Kernel-only counts leave out activation quantization. On RISC-V, llama.cpp's 4x1
  quantizer (used by our tiled path) and its 4x4 quantizer (used by the Zvqdotq mode) are scalar C, and they call
  `roundf` once per value.
- **No RVV version upstream.** Upstream does not even build the 4x1 quantizer without Zvfh (`__riscv_zvfh` gate).
- **The vec_dot path is cheaper here.** It uses the RVV `quantize_row_q8_0`.

## Step 1: measure it (raw/qcount/20261108T135600Z, src/qcount.c, run-qcount.sh, whole_op.py)
- **Method:** qcount links statically, so libm's `__roundf` is counted too.
- **Instructions per quantized value:**
  - 4x1 scalar: 27.46.
  - 4x4 scalar: 31.46.
  - RVV `quantize_row_q8_0` (vec_dot path): 0.66-0.68.
  - Decode uses `quantize_row_q8_0` in both paths.
- **Effect on whole-op prompt instr/MAC** (kernel + quantization / rows, MAC-weighted over the 4 Qwen2.5-0.5B shapes):
  quantization is 8% of our instructions at VLEN 128 and 27% at 1024. With Zvqdotq it is 15% -> 56%.
- **Ratios vec_dot / ours, kernel-only -> whole op:**

  | | VLEN 128 | VLEN 1024 |
  |---|---|---|
  | Q8_0 | 2.60 -> 2.38x | 10.6 -> 7.70x |
  | Q4_0 | 3.99 -> 3.62x | 16.4 -> 11.5x |

## Step 2: RVV quantizers in the fork (src/rvv-quant.diff)
- **Where:** `ggml_quantize_mat_q8_0_4x1` and `ggml_quantize_mat_q8_0_4x4` in `ggml-cpu/arch/riscv/repack.cpp`.
- **Pattern:** the same as upstream's RVV `ggml_quantize_mat_q8_0_4x8` in that file:
  - amax with `vfredmax`;
  - scalar `d = amax/127`, FP16 scale with `GGML_CPU_FP32_TO_FP16`;
  - `vfmul` by `id`.
- **Rounding** is done without a rounding-mode intrinsic, as truncate + fix-up:
  1. `t = vfcvt.rtz(v)`;
  2. `frac = v - t` (exact, since |v| <= 127.00003);
  3. `t +/- 1` where |frac| >= 0.5. This equals `roundf`.
  4. The +/-1 uses saturating `vsadd`/`vssub`, so inf/NaN give the generic's bytes. This happens when `id = inf` for
     tiny amax; there FP16(d) = 0, so outputs are unaffected anyway.
- **Store:** `vsseg4e8` for 4x1 and `vsseg4e32` for 4x4.
- **Fallback mapping:** `arch-fallback.h` loses the two riscv generic->name defines. The scalar versions stay as
  `*_generic` symbols, and the test uses them.

## The bug the first version had (raw/ppl/20261108T143154Z, 20261108T143440Z; raw/quant-test/20261108T141453Z/*.dis)
- **First version:** used `__riscv_vfncvt_x_f_w_i16m4_rm(.., 4 /* RMM */, ..)`. GCC 14.2 emits it as
  `fsrmi 4 ; vfncvt ; fsrm <saved>`.
- **What GCC did:** it scheduled the next row's `fdiv.s` into that window. For row 3 it also scheduled `fcvt.h.s`, the
  FP16 scale conversion (see the .dis, lines around the 4th `fsrmi`).
- **Effect:** that scale was rounded half-away instead of half-even whenever d is an exact FP16 tie.
- **Detection:**
  - The byte test passed: its data had no FP16-tie scales.
  - int-test passed: its strict reference used the same quantizer.
  - Perplexity moved: Q4_0 2.4324 -> 2.4210, Q8_0 2.0766 -> 2.0876.
- **Upstream's 4x8 quantizer:** it uses the same intrinsic, with `asm volatile("" ::: "memory")` between rows. In the
  pinned build its `fcvt.h.s` stay outside the windows (checked by disassembly). This is fragile, but not a bug in that
  build.
- **Not verified:** whether this is a GCC bug. It needs the intrinsic spec wording and a minimal reproducer.

## Step 3: verification of the final version
- **quant-test** (src/quant-test.c; raw/quant-test/20261108T144354Z no-Zvfh, 20261108T144432Z Zvfh build):
  - **Data:** 73200 blocks per run: random 2^-100..2^99, exact ties with d = 1 and d = 1/2, FP16-tie scales, zero,
    subnormal, signed zero, one huge value.
  - **Comparison:** the generic runs before and after the RVV call, and frm is read around every call.
  - **Results** (VLEN 128-1024, both builds):

    | check | result |
    |---|---|
    | 4x1, vs generic run before and after | 0 / 4977600 byte comparisons differ |
    | 4x4 | 0 / 2488800 bytes differ |
    | frm changed by a call | 0 times |
    | control: RNE version | 214262 bytes differ |
    | control: first (rm 4) version | 3670 bytes differ |

  - **Reading:** the test now catches the bug class.
  - **History:** an intermediate version without saturation failed on the id = inf blocks
    (raw/quant-test/20261108T144217Z).
- **Disassembly:** no frm instructions in either function.
- **int-test** (raw/int-test/): 210/210.
- **Perplexity** (raw/ppl/20261108T145843Z, 150043Z, 150334Z): Q4_0 2.4324, Q8_0 2.0766 at VLEN 128 no Zvfh; Q4_0
  2.4324 at VLEN 256 + Zvfh (force). These equal the values before the change. All matmul weights are repacked (168
  q4_0_64x1 + 1 q8_0_64x1, or 169 q8_0_64x1).
- **Cost** (raw/qcount/20261108T145842Z):
  - **Per value:** 4x1 1.21-1.22 and 4x4 1.22-1.23 instructions (were 27.46 / 31.46); 22x fewer than the scalar.
  - **Prediction:** 0.6-1.2 was recorded; the result is slightly above it. The rm-intrinsic version was 0.69, but wrong.
- **Whole-op prompt, vec_dot / ours:**

  | | VLEN 128 | 256 | 512 | 1024 |
  |---|---|---|---|---|
  | Q8_0 | 2.60x | 5.08x | 9.92x | 10.43x |
  | Q4_0 | 3.97x | 7.91x | 15.5x | 16.1x |
  | Zvqdotq over vlax | 1.66x | 1.68x | 1.65x | 2.90x |

  Quantization is now <= 2% of our instructions (5% with Zvqdotq at VLEN 1024).

Not counted: the caller loop / chunking of both paths.

Files: SHA256SUMS.
