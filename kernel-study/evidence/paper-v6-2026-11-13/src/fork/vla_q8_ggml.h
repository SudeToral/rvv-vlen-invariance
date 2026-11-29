// Glue between llama.cpp's CPU repack path (private integration fork, 2026-11-07) and vla_q8.
// Plain C types only, so repack.cpp can include it without the kernel's ggml-common.h setup.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Reads cache sizes once (sysfs, or VLA_Q8_CACHE="L1KB,L2KB") and selects the evaluated configuration:
// token rule 2 + private partial sums + wide slices (driver kernel vlax). VLA_Q8_PSUM=0 turns the private sums off,
// VLA_Q8_WIDE=0 the wide slices (= vlaw), VLA_Q8_SCALES=fp32 the FP16 weight scales (2026-11-08; FP32 scales =
// ablation; the Zvqdotq mode always uses FP32 scales).
void vla_q8_ggml_init(void);

int    vla_q8_ggml_supported(int64_t rows, int64_t k);
size_t vla_q8_ggml_repacked_size(int64_t rows, int64_t k);
// byte offset of row `row` (a multiple of 64) in the repacked weights
size_t vla_q8_ggml_row_offset(int64_t row, int64_t k);
void   vla_q8_ggml_repack(void * dst, const void * src, int64_t rows, int64_t k);
// Zvqdotq variant (draft extension; needs a CPU with it, e.g. our QEMU x-zvqdotq): dot weight layout,
// activations in the 4x4 interleave; vla_q8_ggml_set_dot(1) makes the blocked gemm use its vqdot slices
void   vla_q8_ggml_repack_dot(void * dst, const void * src, int64_t rows, int64_t k);
void   vla_gemv_q8_0_q8_0_dot(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void   vla_q8_ggml_set_dot(int on);

// Q4_0 weights (2026-11-08): 64-row groups, FP32 scales, signed nibbles; same switches as Q8_0
size_t vla_q4_ggml_repacked_size(int64_t rows, int64_t k);
size_t vla_q4_ggml_row_offset(int64_t row, int64_t k);
void   vla_q4_ggml_repack(void * dst, const void * src, int64_t rows, int64_t k);
// gemm / gemv for the layout chosen by VLA_Q8_SCALES (Q8_0: vla_q8_ggml_*, Q4_0: vla_q4_ggml_*)
void   vla_q4_ggml_gemm(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void   vla_q4_ggml_gemv(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void   vla_q8_ggml_gemm(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void   vla_q8_ggml_gemv(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void   vla_gemm_q4_0_q8_0_blocked(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void   vla_gemv_q4_0_q8_0_blocked(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);

void vla_gemm_q8_0_q8_0_blocked(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void vla_gemv_q8_0_q8_0_blocked(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);

#ifdef __cplusplus
}
#endif
