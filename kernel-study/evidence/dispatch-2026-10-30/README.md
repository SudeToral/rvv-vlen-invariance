# Runtime dispatch matrix: 2026-10-30

Which kernel computes each Q4_0/Q8_0 MUL_MAT op when the pinned llama.cpp
(`31385c9cebf9e5271a38e14c26e5df6dd93718b1`) runs Qwen2.5-0.5B-Instruct on an
emulated RV64 CPU. This is functional dispatch evidence from QEMU, not
performance evidence; emulator run times say nothing about RISC-V speed.

## Method

`llama-bench -t 1 -r 1 --no-warmup -b 128 -ub 128`, either one 128-token prompt
batch (`pp128`) or one decode token (`tg1`), under `qemu-riscv64` 8.2.2 with
gdb 15.1 attached through [dispatch-probe](../../dispatch-probe/). Breakpoints on
the two MUL_MAT entry points record each op's tensor and shape; kernel
breakpoints record which kernels run inside it. Binaries are unmodified
RelWithDebInfo builds (hashes in environment.txt). Model hashes match the
published SHA-256. Each cell ran once; dispatch is deterministic for a given
binary, CPU and model, and the first cell matched an earlier separate run.

## Result

| Configuration (cells.txt) | Prompt, 128-token ops (165/169) | Single-token ops | Decode (169/169) |
|---|---|---|---|
| default build, VLEN 256 + Zvfh | repack `ggml_gemm_*_16x1_q8_0` | repack gemv | repack `ggml_gemv_*_16x1_q8_0` |
| default build, VLEN 128 + Zvfh | `ggml_vec_dot_*_q8_0` | vec_dot | vec_dot |
| default build, VLEN 512 + Zvfh | vec_dot | vec_dot | vec_dot |
| default build, VLEN 256, `--repack 0` | vec_dot | vec_dot | vec_dot |
| Zvfh disabled at build, VLEN 256 | vec_dot | vec_dot | vec_dot |
| repack disabled at build, VLEN 256 + Zvfh | vec_dot | vec_dot | vec_dot |

Applies to both models. In the Q4_0 model, `result_output` (the one Q8_0
tensor) uses the Q8_0 kernel of the same path. Single-token ops inside a prompt
run are layer 23's FFN gate/up/down and `result_output`: llama.cpp keeps only
the last token after layer 22.

All 3,380 non-repack ops entered `ggml_compute_forward_mul_mat`, tried
`ggml_compute_forward_mul_mat_tiled` and `llamafile_sgemm` (both declined), ran
`quantize_row_q8_0` and then the row-dot kernel. None of the 676 repack ops
touched those stages. No tensor-read errors.

## Files

- summary.csv: one row per (run, weight type, shape, tokens, path, kernels).
- probe-jsonl.tar.gz: raw per-op records with call chains (24 runs).
- environment.txt: QEMU/gdb versions, source commit, binary and model hashes, build options.
- cells.txt, jobs.txt: exact configurations and llama-bench arguments.
- SHA256SUMS: integrity hashes (`shasum -a 256 -c SHA256SUMS`).

Reproduce inside the VM with `dispatch-probe/run-matrix.sh` (about 2.5 hours
with four parallel runs). Setup: [riscv-cross-setup](../../docs/riscv-cross-setup/README.md).
