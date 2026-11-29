# What we changed

All code changes in this work, in one place. Each file is a byte-identical copy of the version that produced the
reported results. The originals stay in the evidence folders named below.

## 1. The reproducibility contract and the tiled kernel (llama.cpp patch)

`llama.cpp-contract/` holds a patch for llama.cpp at `BASE_COMMIT` (`31385c9cebf9e5271a38e14c26e5df6dd93718b1`):

- `fork.diff`: changes to 12 files under `ggml/src/ggml-cpu/` (about 430 added lines);
- `rvv-det.h`: a new header with the contract's vector helpers. Copy it to `ggml/src/ggml-cpu/rvv-det.h`.

The tiled weight kernel itself is in `../kernel-study/vla-kernel/` (`vla_q8.c`, `vla_q8_ggml.c`, `vla_kern.inc`). The
patch compiles it into llama.cpp when CMake gets `-DGGML_VLA_Q8_DIR=<path to that folder>`.

    git -C llama.cpp checkout 31385c9cebf9e5271a38e14c26e5df6dd93718b1
    git -C llama.cpp apply ../code/llama.cpp-contract/fork.diff
    cp code/llama.cpp-contract/rvv-det.h llama.cpp/ggml/src/ggml-cpu/

Runtime switches:

| Environment variable | Effect |
|---|---|
| `GGML_RVV_DET=1` | Enables the contract (rules R1 to R5). Unset or 0 gives upstream's arithmetic. |
| `GGML_VLA_Q8=force` | Routes Q8_0 and Q4_0 matrix products to the tiled kernel, also where upstream would use its 16x1 kernel. `0` gives upstream's `vec_dot`. |
| `GGML_RVV_SEQK=1` | Only R3 and R5 (the "paths only" configuration of Sec. V-C). For the cost ablation; not invariant. |

### Where each rule is implemented

| Rule (paper Sec. IV-B) | Code |
|---|---|
| Switch | `ggml-cpu.c`, `ggml_cpu_init`: reads `GGML_RVV_DET` and `GGML_RVV_SEQK` once. `simd-mappings.h` includes `rvv-det.h`. |
| R1. Canonical lane grouping | `rvv-det.h`: `ggml_rvv_vlmax_*` and `ggml_rvv_vsetvl_*` cap `vl` at the VLMAX of VLEN 128. Used in `vec.cpp` (`ggml_vec_dot_f32`), `vec.h` (`ggml_vec_dot_f16_unroll`) and `llamafile/sgemm.cpp` (RVV `madd`). |
| R2. Ordered combination | `rvv-det.h`: `ggml_rvv_redsum_*` (`vfredosum`) and `ggml_rvv_wredsum_f32m2` (`vfwredosum` into FP64). Used for the dot-product reductions and in `vec.cpp` for softmax (`ggml_vec_soft_max_f32`) and variance (`ggml_vec_cvar_f32`). |
| R3. Fixed sum per FP16 attention output | `rvv-det.h`: `ggml_rvv_det_gemm_f16`, one widening FMA chain per output, vectorized across outputs. `ggml-cpu.c`, `ggml_compute_forward_mul_mat`: every F16 x F16 product takes this path at any batch size. |
| R4. Common activation rounding | `arch/riscv/quants.c`, `quantize_row_q8_0`: ties away from zero under the contract. `arch/riscv/repack.cpp`: RVV 4x1 quantizer with the same rounding, independent of the rounding-mode register. `repack.cpp` and `arch-fallback.h` make that quantizer available without Zvfh. |
| R5. Common flash-attention path | `ops.cpp`, `ggml_compute_forward_flash_attn_ext_f16`: under the contract the tiled path is taken for every batch size and thread count. `ggml_compute_forward_flash_attn_ext_tiled` processes only the valid query rows. |
| Tiled weight kernel (Sec. IV-C) | `CMakeLists.txt` builds it; `repack.cpp` adds the 64-row repack, GEMV and GEMM traits (`q8_0_64x1`, `q4_0_64x1`) and routes Q8_0/Q4_0 to them (`GGML_VLA_Q8`); `repack.h`. |

Provenance: `../kernel-study/evidence/paper-v6-2026-11-13/src/fork/`. The run folders record each run's `fork.diff`
and the SHA-256 of `rvv-det.h` in `info.txt`. Eight early runs (2026-11-10/11) used an earlier `rvv-det.h` without
the `GGML_RVV_SEQK` flag. They produced the same logit hashes as the final version, for example `debace88` and
`5dc742a1` for the two additional models, which the final binary reproduced on all three cores.

## 2. Identity-preserving Q4_0 scheduling (co-author İlker Uluseri, paper Sec. V-F)

`q4-scheduling/` holds four patches.

| File | Applies to | What it changes | Table VI row | Original |
|---|---|---|---|---|
| `rowdot-full.patch` | upstream llama.cpp at `31385c9c`, `ggml/src/ggml-cpu/arch/riscv/quants.c` | `ggml_vec_dot_q4_0_q8_0`: two 32-weight blocks per step, both integer reductions before either scalar move, scales folded in the original block order; at VLEN >= 256 also half LMUL (u8mf2/i16m1 instead of u8m1/i16m2); the variant is selected once at startup | Row dot, full patch | `evidence/q4-coauthor-2026-11-25/raw/q4-silicon-board/q4-select-once.patch` |
| `rowdot-lmul-only.patch` | same | only the LMUL change, one block per step | Row dot, LMUL only | `evidence/q4-coauthor-2026-11-25/followup/q4-L.patch` |
| `rowdot-schedule-only.patch` | same | only the two-block schedule, original LMUL | Row dot, schedule only | `evidence/q4-coauthor-2026-11-25/followup/q4-S.patch` |
| `tiled-gemv-pair.patch` | this repository, `kernel-study/vla-kernel/vla_kern.inc` (apply with `patch -p1` from the repository root) | the tiled Q4_0 GEMV processes two blocks per step (two independent accumulator chains), same FP order | Tiled GEMV, paired | `evidence/q4-coauthor-2026-11-25/followup/recovered-338903/q4-tiled-pair.patch` |

Checks: all three row-dot patches and `fork.diff` apply cleanly to `31385c9c` (`git apply --check`). Applying
`tiled-gemv-pair.patch` to `kernel-study/vla-kernel/vla_kern.inc` gives the kernel source (SHA-256 `0fe44a7e...`) of the
binary that reproduced the contract's reference files in 11/11 QEMU cells and 12/12 X100 cells
(`evidence/q4-coauthor-2026-11-25/our-side/`).
