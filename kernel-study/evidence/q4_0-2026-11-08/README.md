# Q4_0 weights x Q8_0 activations: VLEN-agnostic tiled kernel (2026-11-08)

Upstream llama.cpp has a tiled Q4_0 kernel (16x1) only at VLEN 256 + Zvfh. Everywhere else it uses the RVV
`ggml_vec_dot_q4_0_q8_0`. Our kernel fills that gap with the same design as our Q8_0 kernel:
- **Blocking:** token rule 2 + private partial sums; wide slices below VLEN 1024.
- **Weights:** 64-row groups with FP32 scales, 20 B per 32 values (+11% vs Q4_0's 18 B). The 4-bit values are stored as
  signed nibbles: `qs[j*64 + r]` holds value j in the low nibble and value j + 16 in the high nibble of row r.
- **Variants:**
  - q4w: int32 accumulation, narrow slices;
  - q4x: int32 accumulation, wide slices;
  - q4i: wide slices with int16 accumulation. The nibbles are split at e8, and the 16 low and 16 high nibbles are summed
    in separate int16 registers, as upstream's 16x1 does. |sum| <= 16 x 8 x 128 = 16384, so it is exact for any int8
    activation. q4i is the integration default (`VLA_Q4_ACC16=0` gives the ablation).
- **FP order:** the scales are applied as upstream's vec_dot q4_0 does: `fma(cvt(sumi) * d_w, d_a, acc)`. Upstream's
  16x1 q4_0 writes `fma(cvt(sumi), d_w*d_a, acc)`. The two agree whenever `sumi * d_w` is exact (|sumi| < about 2^13),
  and that covers all of the harness data (review 2026-11-08, M1). So the harness does not tell the two orders apart,
  and no difference between upstream's two paths has been shown.

Predictions Q4-P1..P9 were recorded in JOURNAL.md before the runs: file order; the "~HH:MM" labels there are not real
times, see the JOURNAL correction of 2026-11-08. Verdicts are below.

## Correctness
- **Harness** (raw/harness; HARNESS from src/harness.c): 5472 Q4_0 cases, bit-identical at VLEN 128/256/512/1024 in both
  llama.cpp builds. The cases cover rules 2 and 2 + private sums, narrow/wide slices, int32/int16 accumulation, and
  3 cache settings.
  - The reference is independent and in vec_dot's FP order.
  - The weight patterns include all nibbles = -8, all = +7, and an alternating pattern.
  - Upstream `ggml_vec_dot_q4_0_q8_0` equals the same reference in all 228 cases. So ours is bit-identical to vec_dot
    q4_0. (Q4-P1, Q4-P7: confirmed.)
- **llama.cpp fork** (src/llama-fork.diff; `tensor_traits<block_q4_0, 1, 64, Q8_0>`, an allocation hook and row offsets):
  - int-test PASS 210/210 = 130 Q8_0 + 80 Q4_0, with int32 accumulation (raw/int-test-q4-int32) and with int16
    (raw/int-test-q4-int16). Every Q4_0 tensor uses q4_0_64x1, and mismatches occur only in tie tokens.
  - llama-perplexity, Qwen2.5-0.5B-Instruct Q4_0, 256 tokens. These are excerpts only: the logs do not show how many
    Q4_0 tensors went through our kernel (review M2). Routing is shown by int-test, not by these runs.

    | path | PPL |
    |---|---|
    | ours, VLEN 128 | 2.4324 |
    | vec_dot | 2.4179 (activation-quantizer ties, as for Q8_0) |
    | ours (force), VLEN 256 + Zvfh | 2.4324 |
    | upstream 16x1, VLEN 256 + Zvfh | 2.4324 (equal to the printed 4 decimals; expected, see FP order) |

## Work per MAC (summary.txt = `python3 src/summary.py`; MAC-weighted over the 4 Qwen2.5-0.5B shapes, 1 thread, GCC 14)
Each cell is instructions / datapath bits.

| | VLEN 128 | VLEN 256 | VLEN 512 | VLEN 1024 |
|---|---|---|---|---|
| prompt: upstream vec_dot q4_0 | 0.822 / 53.1 | 0.822 / 53.2 | 0.822 / 53.4 | 0.822 / 53.4 |
| prompt: upstream 16x1 q4_0 | - | 0.199 / 25.2 | - | - |
| prompt: ours q4i | 0.206 / 27.3 | 0.103 / 27.3 | 0.052 / 27.3 | 0.050 / 25.3 |
| decode: vec_dot q4_0 | 0.822 / 53.1 | 0.822 / 53.2 | 0.822 / 53.4 | 0.822 / 53.4 |
| decode: 16x1 q4_0 | - | 0.383 / 37.5 | - | - |
| decode: ours q4i | 0.421 / 38.5 | 0.212 / 38.5 | 0.108 / 38.5 | 0.108 / 39.0 |

Prediction verdicts:
- **Q4-P2** (ours Q4 vs our Q8 +5..+15% instructions): wrong in the good direction, -10%.
- **Q4-P3** (vec_dot q4_0 flat, ours 3-4x fewer): confirmed, 4.0x.
- **Q4-P4** (16x1 at 0.35-0.45 instructions; ours 2.5-3.5x fewer): wrong. 16x1 is 0.199, and ours is 1.9x fewer.
- **Q4-P8** (int16 accumulation cuts instructions to 0.13-0.17): wrong, 0.206. Dropping vsext saves 1 of about 21 ops per
  value pair.
- **Q4-P9** (int16 accumulation: bits 22-28 prompt, 35-45 decode): confirmed, 27.3 and 38.5.
- **Q4-P5** (4-thread traffic): not measured.

## Reading
- **Against upstream's fallback (vec_dot q4_0) at VLEN 128:**
  - prompt: 4.0x fewer instructions and 1.9x fewer datapath bits;
  - decode: 1.95x fewer instructions and 27% fewer bits.
  - All of this at +11% weight bytes (20 vs 18 B per 32 values). Memory traffic was not measured.
- **Against upstream's best Q4_0 kernel (16x1, VLEN 256 + Zvfh only):** 1.9x (prompt) and 1.8x (decode) fewer
  instructions, at +9% / +3% datapath bits and +11% weight bytes.
- **Scaling with VLEN:** upstream's vec_dot q4_0 stays at 0.822 at every VLEN. Ours halves with each doubling up to 512
  and is flat from 512 to 1024 (-3% prompt, flat decode), because there one 64-row group fills an e32m2 register group
  and the wide slices switch off.
- **What the counts leave out:** activation quantization (ours uses the scalar 4x1 quantizer, vec_dot's path the RVV
  one) and vec_dot's chunking loop. The second favours vec_dot.
- **summary.txt mixes two runs:** q4w and vlax come from counts-q4x; q4x, q4i, q4vd and q4x16 come from counts-q4i. The
  kernel object changed between them (the int16 branch), so q4w vs q4x in decode (0.440 vs 0.446) is a build artifact:
  the gemv does not use `wide`. Compare kernels only within one run.
- **Limits:**
  - "No Zvfh" means no Zvfh/Zvfhmin. The kernel object has no FP16 instructions, but the llama.cpp builds still use
    scalar Zfh, and QEMU ran with zfh=true.
  - QEMU counts and a datapath model only, no time.
  - GCC 14 only.
  - One model, 256 tokens of perplexity.
  - Memory traffic is not measured for Q4_0.
  - The +11% weight bytes (FP32 scales) matter most in bandwidth-bound decode.
- **Plugin change:** MAX_SYMS went from 16 to 32 in kcount/kdp/csim. The symbol list reached 21; an overflow had been a
  hard error, not a silent drop.
