#pragma once

// Determinism study (2026-11-09, private fork): with env GGML_RVV_DET=1 the RVV floating-point reductions give the
// same bits at every VLEN and on every RVV implementation:
//  - vl is capped at the VLMAX the same type has at VLEN 128 (the minimum of the V extension), so every partial-sum
//    lane accumulates the same elements in the same order at every VLEN;
//  - final reductions use the ordered vfred[w]osum, whose order the spec fixes (vfredusum's tree is
//    implementation-defined and may use a wider format per node).
// With GGML_RVV_DET unset or 0 the helpers return the upstream values (vsetvlmax / uncapped vsetvl / vfredusum).

#if defined(__riscv_v_intrinsic)
#include <riscv_vector.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

extern int ggml_rvv_det;   // set once in ggml_cpu_init() from env GGML_RVV_DET
extern int ggml_rvv_seqk;  // GGML_RVV_DET, or env GGML_RVV_SEQK=1 alone: seq-k F16 products and the always-tiled flash
                           // attention dispatch, without the reduction rules (speed-only ablation, not invariant)

#ifdef __cplusplus
}
#endif

#define GGML_RVV_DET_TYPE(e, m, n128)                                                     \
    static inline size_t ggml_rvv_vlmax_##e##m(void) {                                    \
        return ggml_rvv_det ? (size_t) (n128) : __riscv_vsetvlmax_##e##m();               \
    }                                                                                     \
    static inline size_t ggml_rvv_vsetvl_##e##m(size_t avl) {                             \
        return __riscv_vsetvl_##e##m(ggml_rvv_det && avl > (n128) ? (size_t) (n128) : avl); \
    }

GGML_RVV_DET_TYPE(e32, m1, 4)
GGML_RVV_DET_TYPE(e32, m2, 8)
GGML_RVV_DET_TYPE(e32, m4, 16)
GGML_RVV_DET_TYPE(e32, m8, 32)
GGML_RVV_DET_TYPE(e16, mf2, 4)
GGML_RVV_DET_TYPE(e16, m1, 8)
GGML_RVV_DET_TYPE(e16, m2, 16)
GGML_RVV_DET_TYPE(e16, m4, 32)

#undef GGML_RVV_DET_TYPE

// sum of the first vl lanes of v plus the scalar s0[0]
#define GGML_RVV_DET_REDSUM(m)                                                                          \
    static inline vfloat32m1_t ggml_rvv_redsum_f32##m(vfloat32##m##_t v, vfloat32m1_t s0, size_t vl) { \
        return ggml_rvv_det ? __riscv_vfredosum_vs_f32##m##_f32m1(v, s0, vl)                           \
                            : __riscv_vfredusum_vs_f32##m##_f32m1(v, s0, vl);                          \
    }

GGML_RVV_DET_REDSUM(m1)
GGML_RVV_DET_REDSUM(m2)
GGML_RVV_DET_REDSUM(m4)
GGML_RVV_DET_REDSUM(m8)

#undef GGML_RVV_DET_REDSUM

static inline vfloat64m1_t ggml_rvv_wredsum_f32m2(vfloat32m2_t v, vfloat64m1_t s0, size_t vl) {
    return ggml_rvv_det ? __riscv_vfwredosum_vs_f32m2_f64m1(v, s0, vl) : __riscv_vfwredusum_vs_f32m2_f64m1(v, s0, vl);
}

// roundf() of each lane (ties away from zero, as quantize_row_q8_0_ref), narrowed to int8, independent of frm:
// truncate, then fix up with the exact remainder. Valid for |v| <= 2^23; saturating add/sub keep inf/NaN as the
// scalar reference does. Used by both Q8_0 activation quantizers so that they give the same int8 for every row.
static inline vint8m2_t ggml_rvv_roundf_i8m2(vfloat32m8_t v, size_t vl) {
    vint32m8_t t = __riscv_vfcvt_rtz_x_f_v_i32m8(v, vl);
    const vfloat32m8_t frac = __riscv_vfsub_vv_f32m8(v, __riscv_vfcvt_f_x_v_f32m8(t, vl), vl);
    t = __riscv_vsadd_vx_i32m8_mu(__riscv_vmfge_vf_f32m8_b4(frac, 0.5f, vl), t, t, 1, vl);
    t = __riscv_vssub_vx_i32m8_mu(__riscv_vmfle_vf_f32m8_b4(frac, -0.5f, vl), t, t, 1, vl);
    return __riscv_vncvt_x_x_w_i8m2(__riscv_vncvt_x_x_w_i16m4(t, vl), vl);
}

#if defined(__riscv_zvfh)
// FP16 matrix product for the contract (seq-k, 2026-11-11): C[n*ldc + m] = sum_k A[m*lda + k] * B[n*ldb + k] for
// m in [m0, m1), n in [n0, n1). Each output is summed sequentially over k in FP32 with a fused widening multiply-add
// (the FP16 product is exact in FP32), so its bits depend neither on VLEN nor on how outputs are grouped into vectors,
// threads or batches; no lane cap is needed. The vector runs across outputs m, or across columns n when the block has
// fewer m than one vector holds (only a speed choice).
static inline void ggml_rvv_det_gemm_f16(int64_t m0, int64_t m1, int64_t n0, int64_t n1, int64_t K,
                                         const _Float16 * A, int64_t lda, const _Float16 * B, int64_t ldb,
                                         float * C, int64_t ldc) {
    const int64_t M = m1 - m0, N = n1 - n0;
    if (M <= 0 || N <= 0) {
        return;
    }
    if (N > M && (size_t) M < __riscv_vsetvlmax_e16m2()) {
        // vector across n: B strided, A broadcast, C strided store
        const ptrdiff_t sb = (ptrdiff_t) (ldb * sizeof(_Float16)), sc = (ptrdiff_t) (ldc * sizeof(float));
        for (int64_t n = n0; n < n1;) {
            const size_t vl = __riscv_vsetvl_e16m2(n1 - n);
            const _Float16 * b = B + n * ldb;
            int64_t m = m0;
            for (; m + 4 <= m1; m += 4) {
                vfloat32m4_t c0 = __riscv_vfmv_v_f_f32m4(0.0f, vl), c1 = c0, c2 = c0, c3 = c0;
                const _Float16 *a0 = A + m * lda, *a1 = a0 + lda, *a2 = a1 + lda, *a3 = a2 + lda;
                for (int64_t k = 0; k < K; k++) {
                    const vfloat16m2_t bv = __riscv_vlse16_v_f16m2(b + k, sb, vl);
                    c0 = __riscv_vfwmacc_vf_f32m4(c0, a0[k], bv, vl);
                    c1 = __riscv_vfwmacc_vf_f32m4(c1, a1[k], bv, vl);
                    c2 = __riscv_vfwmacc_vf_f32m4(c2, a2[k], bv, vl);
                    c3 = __riscv_vfwmacc_vf_f32m4(c3, a3[k], bv, vl);
                }
                __riscv_vsse32_v_f32m4(C + n * ldc + m + 0, sc, c0, vl);
                __riscv_vsse32_v_f32m4(C + n * ldc + m + 1, sc, c1, vl);
                __riscv_vsse32_v_f32m4(C + n * ldc + m + 2, sc, c2, vl);
                __riscv_vsse32_v_f32m4(C + n * ldc + m + 3, sc, c3, vl);
            }
            for (; m < m1; m++) {
                vfloat32m4_t c0 = __riscv_vfmv_v_f_f32m4(0.0f, vl);
                const _Float16 * a0 = A + m * lda;
                for (int64_t k = 0; k < K; k++) {
                    c0 = __riscv_vfwmacc_vf_f32m4(c0, a0[k], __riscv_vlse16_v_f16m2(b + k, sb, vl), vl);
                }
                __riscv_vsse32_v_f32m4(C + n * ldc + m, sc, c0, vl);
            }
            n += vl;
        }
        return;
    }
    // vector across m: A strided, B broadcast, C unit-stride store
    const ptrdiff_t sa = (ptrdiff_t) (lda * sizeof(_Float16));
    for (int64_t m = m0; m < m1;) {
        const size_t vl = __riscv_vsetvl_e16m2(m1 - m);
        const _Float16 * a = A + m * lda;
        int64_t n = n0;
        for (; n + 4 <= n1; n += 4) {
            vfloat32m4_t c0 = __riscv_vfmv_v_f_f32m4(0.0f, vl), c1 = c0, c2 = c0, c3 = c0;
            const _Float16 *b0 = B + n * ldb, *b1 = b0 + ldb, *b2 = b1 + ldb, *b3 = b2 + ldb;
            for (int64_t k = 0; k < K; k++) {
                const vfloat16m2_t av = __riscv_vlse16_v_f16m2(a + k, sa, vl);
                c0 = __riscv_vfwmacc_vf_f32m4(c0, b0[k], av, vl);
                c1 = __riscv_vfwmacc_vf_f32m4(c1, b1[k], av, vl);
                c2 = __riscv_vfwmacc_vf_f32m4(c2, b2[k], av, vl);
                c3 = __riscv_vfwmacc_vf_f32m4(c3, b3[k], av, vl);
            }
            __riscv_vse32_v_f32m4(C + (n + 0) * ldc + m, c0, vl);
            __riscv_vse32_v_f32m4(C + (n + 1) * ldc + m, c1, vl);
            __riscv_vse32_v_f32m4(C + (n + 2) * ldc + m, c2, vl);
            __riscv_vse32_v_f32m4(C + (n + 3) * ldc + m, c3, vl);
        }
        for (; n < n1; n++) {
            vfloat32m4_t c0 = __riscv_vfmv_v_f_f32m4(0.0f, vl);
            const _Float16 * b0 = B + n * ldb;
            for (int64_t k = 0; k < K; k++) {
                c0 = __riscv_vfwmacc_vf_f32m4(c0, b0[k], __riscv_vlse16_v_f16m2(a + k, sa, vl), vl);
            }
            __riscv_vse32_v_f32m4(C + n * ldc + m, c0, vl);
        }
        m += vl;
    }
}
#endif

#endif
