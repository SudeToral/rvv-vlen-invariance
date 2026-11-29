# Measurements for the fresh-eyes review of PAPER_PACKAGE.md (2026-11-08)

## Why
- **The review:** an independent read-only review (JOURNAL 2026-11-08, "Fresh-eyes review of PAPER_PACKAGE.md")
  found claims whose scope was wider than what had been run.
- **Scope problems:**
  - FP-order sensitivity was claimed for Q8_0, but only Q4_0 had been tested (M1).
  - Code size and runtime coverage came from an older build (M3, M4).
  - The llama.cpp test had run at VLEN 128 only (M4).
  - The clang data belonged to an old kernel (m3).
- **What this folder holds:** the cheap measurements that close these points, and the M4 asm check. All of it is on the
  current default: FP16 scales, wide slices, Q4_0 int16 accumulation.

## Results
| Item | Result | Raw |
|---|---|---|
| **Q8_0 FP-order discriminator** (review M1) | On all 328384 Q8_0 harness outputs, two other FP orders differ from the reference: unfused `acc + sum*d` in 92701 (28%), and `fma(sum*d_w, d_a)` (vec_dot q4_0's order) in 62270 (19%). The kernels have 0 differences, so the Q8_0 bit-identity tests do discriminate FP order. The harness now fails if these counts drop to 0. PASS at VLEN 128 and 1024. | raw/q8-fporder-20261108T190754Z |
| **Runtime routing, current fork** (M4) | Q8_0 and Q4_0, 8 configurations (VLEN 128-1024, with and without a Zvfh build/CPU) plus force. Ours (`q8_0_64x1` / `q4_0_64x1`) is chosen everywhere except VLEN 256 + Zvfh in default mode, where upstream picks 16x1; there force picks ours. The quick case passes its strict check in every cell. | raw/e8-coverage-20261108T190558Z (`int-test quick` / `quick4`) |
| **int-test at more VLENs** (M4) | 210/210 PASS with strict 0 at VLEN 256 / 512 / 1024 without Zvfh, and at VLEN 256 + Zvfh with `GGML_VLA_Q8=force`. Each log shows 130 `q8_0_64x1` + 80 `q4_0_64x1` repacks. check-vqdot on the fork object: PASS. | raw/int-test-20261108T190654Z-* |
| **Code size** (M3) | Default FP16 path: Q8_0 3588 B, Q4_0 3836 B (gemm + gemv + slices + repack). Upstream 16x1: 770 / 812 B, VLEN 256 only, so ours is about 4.5x larger. The object with all ablations is 23.8 KB. RVV quantizers: 716 / 718 B. | raw/code-size-20261108T194327Z/nm-sizes.txt |
| **clang 19, current defaults** (m3) | vec_dot / ours, prompt: Q8_0 2.11 / 4.19 / 8.31 / 8.65x, Q4_0 3.53 / 7.04 / 14.0 / 14.3x at VLEN 128-1024. Decode: Q8_0 0.94 (a loss) / 1.86 / 3.65 / 3.65x, Q4_0 1.64 / 3.27 / 6.47 / 6.47x. Checksums FP16 = FP32 in all 32 cells. | raw/clang-counts-20261108T192049Z/counts.csv |
| **M4 vqdot vtype check** | check-vqdot.py: PASS on both harness builds and both fork objects. Control 1 (an edited vsetvli) FAILs, and so does control 2 (the real first-version memcpy code, e8,mf4). Kernel code unchanged: disdiff 41/41. | raw/m4-check-20261108T180803Z |

## Notes
- **Scope:** QEMU 8.2.2 (stock), GCC 14.2 (clang 19.1 for the clang row), pinned llama.cpp 31385c9c plus the private
  fork (src/ has the current scripts and sources).
- **Aborted attempt:** the first parallel int-test attempt (results/vla-int/20261108T190616Z-*-ABORTED) was stopped
  by me. Four int-test.sh runs relinked the same binary at the same time, a race. int-test.sh now has `INT_NOBUILD` and
  `INT_TAG`, and the binaries were rebuilt once before the runs above.
- **Not predicted beforehand:** the clang and code-size measurements were not predicted in advance. They are
  exploratory checks that the review asked for.
