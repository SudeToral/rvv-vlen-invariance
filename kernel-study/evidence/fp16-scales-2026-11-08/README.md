# FP16 weight scales in the 64-row layouts (item 1, 2026-11-08)

## Why
- **Our 64-row layouts stored the block scales as FP32**, converted at repack time (decided on 2026-10-31). The
  reason was that the kernel then needs no Zvfh / Zvfhmin.
- **Cost:** the weights take more bytes than the GGUF file: Q8_0 36 instead of 34 B per 32 values (+5.9%), Q4_0 20
  instead of 18 (+11.1%). The llama.cpp repack buffer grew +8.9% for the Q4_0 model (review M2).
- **Why it matters:** decode streams the weights once per token, so these bytes are a direct cost there. The miss in
  M5 (Q4-P5) was partly due to them.
- **Goal:** keep the FP16 scales as in the file and convert them to FP32 in registers, still without Zvfh / Zvfhmin,
  with outputs bit-identical to the FP32-scale kernels.
- The design and predictions FH1-FH8 were written in JOURNAL.md before any code ("Item 1 (FP16-scale variant): design
  and predictions", 2026-11-08 19:05 +03).

## Design (src/vla_q8.c, src/vla_kern.inc, src/vla_q8.h)
- **Layouts:** `vla_block_q8_0x64h` and `vla_block_q4_0x64h` store `ggml_half d[64]` plus the same interleaved quants.
  A block takes 2176 / 1152 B, which is exactly the file size.
- **Conversion** (`vla_h2f_m2` / `vla_h2f_m4`): it runs once per (slice, k-block), where the kernels used to load
  FP32 scales, and serves all 4 tokens of a group.
  1. `vle16`.
  2. `vwmul.vx` by 2^13, i.e. sign-extended h << 13. This puts exponent and mantissa at FP32's bit positions, and
     bits 28-31 hold copies of the sign.
  3. `vand` 0x8FFFE000.
  4. `vfmul` by 2^112. As FP32, the bit pattern is h's value times 2^-112, so this power-of-two multiply is exact. It
     covers FP16 subnormals too: they become FP32 subnormal inputs and normal results.
  5. inf / NaN: a mask for "exponent field == 31", then a masked `vor` 0x70000000. The exponent becomes 255 and the
     payload is kept.

  That is 6 vector operations more than the old single `vle32`, plus 2 `vsetvli` (e16 load, e32 operations). It uses
  RVV 1.0 integer ops and one FP32 multiply only.
- **FP order:** unchanged (Q8_0: `d_w * d_a`; Q4_0: `cvt(sumi) * d_w`, then fma with `d_a`). So the outputs equal the
  FP32-scale kernels and vec_dot bit for bit.
- **One source for both layouts:** the default kernels moved to `vla_kern.inc`.
  - They are the blocked Q8_0 gemm with wide and m2 slices, the blocked gemv, and the Q4_0 slices + gemm/gemv.
  - `vla_q8.c` includes the file twice: names without a suffix for FP32 scales, with `_h` for FP16 scales.
  - The blocking rules use the actual block size, so FP16 chunks can hold slightly more k-blocks.
  - There is no Zvqdotq FP16 variant. The dot mode keeps FP32 scales.
- **llama.cpp fork:** FP16 scales are the default. `VLA_Q8_SCALES=fp32` selects the FP32-scale layouts (ablation).
  `vla_q8_ggml.c` chooses the buffer size, row offset, repack and gemm/gemv. The fork diff is in src/llama-fork.diff.

## Codegen pitfalls found on the way (raw/fp16-checks/20261108T172611Z)
- **FP32 kernels unchanged:** src/disdiff.py compares two objdump outputs function by function. It removes addresses
  and label numbers; only `assert()` `__LINE__` constants may differ.
  - Final `vla_q8.c` vs the pre-refactor source (`vla_q8.c.pre-refactor`): 29/29 (plain) and 30/30 (TLS) functions
    identical (`disdiff-*.txt`). The existing FP32 evidence stays valid for this source.
- **(a) Partial inlining:** with 4 callers, GCC 14 stopped partially inlining `vla_scratch` into the FP32 gemms in the
  TLS build (the fork). Register allocation then changed throughout those functions. Fix: a separate copy,
  `vla_scratch_h`.
- **(b) Spill:** converting after the products made GCC spill one m4 register group per k-block in the wide slices
  (`vs4r.v` / `vl4re`). Fix: in the FP16 m4 slices, the conversion comes before the products, while the integer sums
  hold no data yet. Now there are 0 spills.

## Results vs predictions (summary.txt = `python3 -I src/summary.py`)
| ID | Prediction | Result | Verdict |
|---|---|---|---|
| FH1 | Conversion = scalar for all 65536 FP16 patterns; without the inf/NaN fix exactly 2048 differ | 0 / 65536 differ at every VLEN and build; control `VLA_H2F_NO_INFNAN`: 2048 differ, all inf/NaN, harness FAIL (negctl-noinfnan-vlen128.txt) | confirmed |
| FH2 | Harness: FP16 kernels bit-identical in all cases, 8 configurations | raw/vla-kernel/20261108T162532Z: PASS 8/8; FP16 Q8_0 blocked 4104, Q4_0 5472, Q4_0 high-sum 240 cases, 0 non-identical; earlier case counts unchanged | confirmed |
| FH3 | Prompt instructions +1..+4% | +1.6..+2.7% (Q8_0), +2.3..+2.6% (Q4_0) | confirmed |
| FH4 | Decode instructions +3..+7% | +2.2..+2.4% (Q8_0), +2.7..+2.8% (Q4_0) | missed low (cheaper than predicted) |
| FH5 | Datapath bits/MAC prompt +1..+3, decode +4..+6 | +1.4 and +5.5 at every VLEN | confirmed |
| FH6 | Decode memory B/MAC Q8_0 -5..-6%, Q4_0 -9..-10%; pp512 Q8_0 0..-2%, Q4_0 -1..-4% | decode 0.945x / 0.901-0.902x on all 4 shapes; pp512 Q8_0 0.975-1.003x, Q4_0 0.966-1.006x | decode confirmed; pp512 partly missed (small effect, both signs) |
| FH7 | int-test 210/210 strict; PPL unchanged; Q4_0 buffer 329.90 MiB | 210/210 (FP16, raw/vla-int/20261108T164944Z) and 210/210 (FP32, 20261108T171054Z); PPL Q4_0 2.4324 (VLEN 128; VLEN 256 force), Q8_0 2.0766; CPU_REPACK 329.90 MiB (was 359.34) = upstream 16x1's 329.90; Q8_0 500.52 MiB (was 529.96) | confirmed |
| FH8 | Any mismatch = bug; rethink if decode > +10% | no mismatch anywhere; decode +2.8% at most | no rethink needed |

### Key numbers
| | FP32 scales | FP16 scales | upstream vec_dot |
|---|---|---|---|
| Decode memory B/MAC, Q8_0 (2048x2048, K1 4t) | 1.133 | 1.070 | 1.067 |
| Decode memory B/MAC, Q4_0 (same) | 0.630 | 0.568 | 0.567 |
| Prompt instr/MAC VLEN 128, Q8_0 / Q4_0 | 0.2319 / 0.2061 | 0.2359 / 0.2114 | 0.6043 / 0.8224 |
| Decode instr/MAC VLEN 128, Q8_0 / Q4_0 | 0.5148 / 0.4211 | 0.5271 / 0.4326 | 0.6043 / 0.8224 |
| Decode datapath bits/MAC, Q8_0 / Q4_0 | 62.0 / 38.5 | 67.5 / 44.0 | 49.1 / 53.1 |
| Q4_0 model repack buffer | 359.34 MiB | 329.90 MiB | (16x1: 329.90 MiB) |

- **Main effect:** the weight bytes, and with them decode traffic, now equal upstream's. Decode traffic is -0.1..+0.5%
  of vec_dot for Q8_0 and +0.2..+0.7% for Q4_0, instead of +6% and +11%.
- **Cost:**
  - About 2-3% more instructions.
  - +1.4 datapath bits/MAC in prompt and +5.5 in decode. Q8_0 decode datapath vs vec_dot goes from +26% to +37%;
    Q4_0 decode stays 17% below vec_dot q4_0.
  - Which side wins on a real core (memory-bound decode) is a hardware question, not claimed here.

## Setup
- **Compiler:** GCC 14.2 cross (riscv64-linux-gnu-gcc-14), `-O2 -march=rv64gcv`, without Zfh/Zvfh.
- **Builds:** pinned llama.cpp builds rv64-default (Zvfh) and rv64-nozvfh; fork ~/build/vla-int-{nozvfh,default}. Only
  the targets ggml-cpu, ggml and llama-perplexity were rebuilt. The old libraries are kept as
  `libggml-cpu.a.pre-fp16`.
- **Harness:** QEMU 8.2.2 (Debian `qemu-riscv64`), VLEN 128-1024. Zvfh build on a Zvfh CPU; no-Zvfh build on a CPU
  with `x-zvfh=false,x-zvfhmin=false`.
- **Counts:**
  - Instructions: kcount on QEMU 8.2.2. Datapath bits: kdp on QEMU 10.1.2.
  - Kernels: vlax, vlaxh, q4i, q4ih, q4vd, plus vec_dot (no-Zvfh build) and x16 / q4x16 at VLEN 256.
  - Shapes: the 4 Qwen2.5-0.5B shapes, 128 and 1 tokens, seed 0x19b4a73d; driver and run-counts.sh in src/.
- **Traffic:**
  - Setup: run-fp16-traffic.sh -> run-repl.sh pipeline, CPU VLEN 256 (as M5), K1 cluster 4 x L1 32K/4w + shared L2
    512K/16w, LRU, mtsim seeds 1-3. Ranges over seeds are <= 0.2% for decode and up to 5.5% of the mean at pp512 896x896 (vlaxh [0.0234..0.0247]);
    no INVALID.
  - The FP32 rows match the M5 run (results/repl/20261108T113940Z) within 0.6%, but not bit for bit. The driver
    binary was rebuilt, which moves data layout and page offsets (known rebuild effect).
- **PPL:** run-ppl.sh, Qwen2.5-0.5B-Instruct Q4_0 and Q8_0 (model sha256 in raw/ppl/*/info.txt), first 6000 B of the
  pinned README, `-c 128 --chunks 2 -t 4 -v`.

## Limitations
- **inf/NaN scales** appear only in the conversion test. The kernel cases use finite scales: zero, subnormal, max
  finite and random finite.
- **Prompt traffic** is measured on one simulated cluster (K1) only. SG2044 is not run.
- **The int-test size check** with FP16 scales no longer tells our layout apart from a plain copy. Routing is shown by
  the PPL repack logs (168 q4_0_64x1 + 1 q8_0_64x1; 169 q8_0_64x1) and by the FP32-mode int-test.
  - The first FP16 int-test (raw/vla-int/20261108T162739Z) "failed" only on the old FP32-size check. Its numbers are
    clean: strict 0 in all 210 cases.
- **Only GCC 14** is covered: no clang build of the _h kernels.
