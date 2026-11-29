# llama.cpp integration of the VLEN-agnostic Q8_0 kernel, correctness and coverage (2026-11-07)

Private fork for measurement only. Nothing here is upstream-bound: the llama.cpp AI policy applies, and the user owns
any upstream work.

## Fork
- **Base and location:** pinned 31385c9 (src/llama-fork-base.txt), git worktree kernel-study/workspace/llama-vla, branch
  vla-q8-integration. The full patch is src/llama-fork.diff (repack.cpp, repack.h, ggml-cpu/CMakeLists.txt). Every
  change sits under `GGML_VLA_Q8`, which `-DGGML_VLA_Q8_DIR=<repo>/kernel-study/vla-kernel` sets.
- **Kernel hookup:** `tensor_traits<block_q8_0, 1, 64, Q8_0>` plus repack/gemm/gemv specializations call vla_repack_q8_0
  and the blocked kernels. The kernel runs as vlaw: token rule 2 + private partial sums, set once in vla_q8_ggml_init.
  L1 and L2-share sizes come from sysfs cpu0; `VLA_Q8_CACHE=L1KB,L2KB` overrides them and `VLA_Q8_PSUM=0` turns the
  private partial sums off.
- **Row offsets:** `repack_row_offset<>` replaces `src0_start * nb01`. Our layout stores FP32 scales, so a row takes
  36 B per 32 values instead of 34.
- **Allocation size:** a get_alloc_size hook in the repack buffer type allocates the larger layout.
- **Activation quantizer:** the 4x1 quantizer no longer depends on `__riscv_zvfh`.
- **Dispatch:** controlled by the `GGML_VLA_Q8` environment variable.
  - unset or 1: ours wherever upstream has no tiled Q8_0 kernel;
  - `force`: ours instead of 16x1 too;
  - 0: upstream (vec_dot).
- **Scratch buffers:** with `VLA_SCRATCH_TLS` (integration only), the kernel keeps a growing per-thread scratch buffer
  instead of a malloc/free per call. The default build used by all simulations is unchanged. The harness passes with
  it: `vla-kernel/build.sh` with VLA_SCRATCH=1, VLEN 128 and 1024, 0 non-identical outputs vs vec_dot.
- **Build flags:** vla_q8.c is compiled from kernel-study/vla-kernel with `-march=rv64gcv`, without Zfh/Zvfh.

## Results (QEMU 8.2.2 user mode, GCC 14, RelWithDebInfo)
1. **int-test** (src/int-test.cpp, src/int-test.sh), output in raw/int-test-vlen128 (VLEN 128, no Zvfh).
   - Method: one MUL_MAT goes through the CPU backend twice: once with the weights in CPU_REPACK (ours), once in a
     plain buffer (vec_dot). The outputs are compared bit by bit.
   - Coverage: 8 shapes (incl. 2048x8192 and 1536x8960); tokens 1-5, 9, 64, 130, 512; 1 and 4 threads.
   - Result: PASS 130/130. 121 cases are bit-identical. In the other 9 cases, every mismatching token is one where the
     repack path's activation quantizer (scalar 4x1) and vec_dot's (RVV quantize_row_q8_0) produce different int8 values
     (ties). 0 mismatches are unexplained.
2. **Perplexity** (ppl/*.txt): Qwen2.5-0.5B-Instruct Q8_0, the first 6000 B of llama.cpp's README, -c 128 --chunks 2 -t 4.

   | path | VLEN / Zvfh | PPL |
   |---|---|---|
   | ours | VLEN 128, no Zvfh | 2.0766 |
   | ours (`force`) | VLEN 256 + Zvfh | 2.0766 |
   | upstream 16x1 | VLEN 256 + Zvfh | 2.0766 |
   | upstream vec_dot | VLEN 128 | 2.1118 |

   vec_dot differs because it quantizes activations with a different quantizer. llama-eval-callback confirms this
   (JOURNAL 2026-11-07 ~15:00): the tensors are identical through layer 0's Q/K/V and first diverge at attn_output.
3. **E8 coverage** (src/run-coverage.sh, raw/e8-coverage/coverage.csv): the repack choice is taken from the debug log of
   int-test quick.
   - A tiled Q8_0 kernel runs in 8/8 configurations (VLEN 128-1024, with or without Zvfh); upstream today covers 1/8 (E2).
   - Ours is selected in 7/8. At VLEN 256 + Zvfh upstream's 16x1 is kept by design; with `force`, ours runs there too.
   - That 16x1 cell fails only int-test's 36-B layout size check, which is expected for 16x1, and has 0 output mismatches.
4. **Code size** (riscv64 nm -S, JOURNAL ~18:30):
   - ours: 2770 B (blocked gemm 1734 + gemv 668 + repack 368);
   - upstream 16x1: 770 B, covering VLEN 256 only. About 3.1 KB is estimated for per-VLEN copies.
   - So there is no byte-size win. The benefit is one source and one test, with no per-VLEN kernels.

## Limits
- QEMU only: no timing. Hardware predictions are in docs/native-protocol.md section 7.
- One model, and only 256 tokens of perplexity.
- MUL_MAT_ID (MoE) is not routed to our kernel: dispatch requires 2-D weights.
- `ggml_n_dims == 2` and rows % 64 == 0 are required; other tensors keep the upstream path.
