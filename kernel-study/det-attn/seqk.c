// Prototype (2026-11-10): a VLEN-invariant FP16 matrix product for attention without the 16-lane cap.
// C[n*ldc + m] = sum_k A[m*lda + k] * B[n*ldb + k] (ggml mul_mat layout: src0 rows A, src1 rows B, dst row n).
// Variants:
//   ref    scalar, each output summed sequentially over k with fmaf in FP32 (the canonical order of seqk)
//   seqk   RVV, same order: vector across outputs m (any vl), B[n][k] broadcast, fused widening FMA; the order does
//          not depend on VLEN, vl or N, so no cap is needed
//   seqk_auto  same order, vector across outputs m or across columns n, whichever has more lanes
//   cap16  replica of the contract's tinyBLAS 2x2 tile: 16 partial sums per output (VLMAX e32m4 at VLEN 128),
//          ordered final reduction
//   uncap  replica of upstream's tile (contract off): VLMAX(e32m4) partial sums, unordered final reduction;
//          like tinyBLAS it needs K % VLMAX == 0, otherwise upstream falls back to vec_dot_f16 (reported as n/a)
// usage: seqk VARIANT SHAPE N   SHAPE = kq (M 4096, K 64) | kqv (M 64, K 4096); N = number of columns (queries)
// Prints a hash of all outputs, a hash of column 0 (for batch invariance: N 1 vs N 128) and the error vs FP64.
#include <riscv_vector.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef _Float16 f16;

__attribute__((noinline)) static void gemm_ref(int M, int N, int K, const f16 *A, int lda, const f16 *B, int ldb,
                                               float *C, int ldc) {
    for (int n = 0; n < N; n++)
        for (int m = 0; m < M; m++) {
            float acc = 0.0f;
            for (int k = 0; k < K; k++) acc = fmaf((float) A[m * lda + k], (float) B[n * ldb + k], acc);
            C[n * ldc + m] = acc;
        }
}

__attribute__((noinline)) static void gemm_seqk(int M, int N, int K, const f16 *A, int lda, const f16 *B, int ldb,
                                                float *C, int ldc) {
    const ptrdiff_t sa = (ptrdiff_t) lda * sizeof(f16);  // stride between outputs m in A
    for (int m0 = 0; m0 < M;) {
        const size_t vl = __riscv_vsetvl_e16m2(M - m0);
        const f16 *a = A + (size_t) m0 * lda;
        int n = 0;
        for (; n + 4 <= N; n += 4) {
            vfloat32m4_t c0 = __riscv_vfmv_v_f_f32m4(0.0f, vl), c1 = c0, c2 = c0, c3 = c0;
            const f16 *b0 = B + (size_t) n * ldb, *b1 = b0 + ldb, *b2 = b1 + ldb, *b3 = b2 + ldb;
            for (int k = 0; k < K; k++) {
                const vfloat16m2_t av = __riscv_vlse16_v_f16m2(a + k, sa, vl);
                c0 = __riscv_vfwmacc_vf_f32m4(c0, b0[k], av, vl);
                c1 = __riscv_vfwmacc_vf_f32m4(c1, b1[k], av, vl);
                c2 = __riscv_vfwmacc_vf_f32m4(c2, b2[k], av, vl);
                c3 = __riscv_vfwmacc_vf_f32m4(c3, b3[k], av, vl);
            }
            __riscv_vse32_v_f32m4(C + (size_t) (n + 0) * ldc + m0, c0, vl);
            __riscv_vse32_v_f32m4(C + (size_t) (n + 1) * ldc + m0, c1, vl);
            __riscv_vse32_v_f32m4(C + (size_t) (n + 2) * ldc + m0, c2, vl);
            __riscv_vse32_v_f32m4(C + (size_t) (n + 3) * ldc + m0, c3, vl);
        }
        for (; n < N; n++) {
            vfloat32m4_t c0 = __riscv_vfmv_v_f_f32m4(0.0f, vl);
            const f16 *b0 = B + (size_t) n * ldb;
            for (int k = 0; k < K; k++) c0 = __riscv_vfwmacc_vf_f32m4(c0, b0[k], __riscv_vlse16_v_f16m2(a + k, sa, vl), vl);
            __riscv_vse32_v_f32m4(C + (size_t) n * ldc + m0, c0, vl);
        }
        m0 += vl;
    }
}

// same order, vector across columns n (A[m][k] broadcast, B strided, C strided store): for few outputs m per column
__attribute__((noinline)) static void gemm_seqk_n(int M, int N, int K, const f16 *A, int lda, const f16 *B, int ldb,
                                                  float *C, int ldc) {
    const ptrdiff_t sb = (ptrdiff_t) ldb * sizeof(f16), sc = (ptrdiff_t) ldc * sizeof(float);
    for (int n0 = 0; n0 < N;) {
        const size_t vl = __riscv_vsetvl_e16m2(N - n0);
        const f16 *b = B + (size_t) n0 * ldb;
        int m = 0;
        for (; m + 4 <= M; m += 4) {
            vfloat32m4_t c0 = __riscv_vfmv_v_f_f32m4(0.0f, vl), c1 = c0, c2 = c0, c3 = c0;
            const f16 *a0 = A + (size_t) m * lda, *a1 = a0 + lda, *a2 = a1 + lda, *a3 = a2 + lda;
            for (int k = 0; k < K; k++) {
                const vfloat16m2_t bv = __riscv_vlse16_v_f16m2(b + k, sb, vl);
                c0 = __riscv_vfwmacc_vf_f32m4(c0, a0[k], bv, vl);
                c1 = __riscv_vfwmacc_vf_f32m4(c1, a1[k], bv, vl);
                c2 = __riscv_vfwmacc_vf_f32m4(c2, a2[k], bv, vl);
                c3 = __riscv_vfwmacc_vf_f32m4(c3, a3[k], bv, vl);
            }
            __riscv_vsse32_v_f32m4(C + (size_t) n0 * ldc + m + 0, sc, c0, vl);
            __riscv_vsse32_v_f32m4(C + (size_t) n0 * ldc + m + 1, sc, c1, vl);
            __riscv_vsse32_v_f32m4(C + (size_t) n0 * ldc + m + 2, sc, c2, vl);
            __riscv_vsse32_v_f32m4(C + (size_t) n0 * ldc + m + 3, sc, c3, vl);
        }
        for (; m < M; m++) {
            vfloat32m4_t c0 = __riscv_vfmv_v_f_f32m4(0.0f, vl);
            const f16 *a0 = A + (size_t) m * lda;
            for (int k = 0; k < K; k++) c0 = __riscv_vfwmacc_vf_f32m4(c0, a0[k], __riscv_vlse16_v_f16m2(b + k, sb, vl), vl);
            __riscv_vsse32_v_f32m4(C + (size_t) n0 * ldc + m, sc, c0, vl);
        }
        n0 += vl;
    }
}

// seq-k with the vector axis that has more lanes; the bits are the same either way (each output's order is fixed)
__attribute__((noinline)) static void gemm_seqk_auto(int M, int N, int K, const f16 *A, int lda, const f16 *B, int ldb,
                                                     float *C, int ldc) {
    const size_t vmax = __riscv_vsetvlmax_e16m2();
    if ((size_t) N > (size_t) M && (size_t) M < vmax) gemm_seqk_n(M, N, K, A, lda, B, ldb, C, ldc);
    else gemm_seqk(M, N, K, A, lda, B, ldb, C, ldc);
}

// 2x2 tile of outputs, KN lanes of partial sums each, as tinyBLAS gemm_bloc<2,2>, and a 2x1 tile for an odd last
// column as tinyBLAS's edge tiles (M even, K % KN == 0)
static inline __attribute__((always_inline)) float tile_hsum(vfloat32m4_t v, size_t kn, int ordered) {
    const vfloat32m1_t z = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    return __riscv_vfmv_f_s_f32m1_f32(ordered ? __riscv_vfredosum_vs_f32m4_f32m1(v, z, kn)
                                              : __riscv_vfredusum_vs_f32m4_f32m1(v, z, kn));
}

static inline __attribute__((always_inline)) void gemm_tile2x2(int M, int N, int K, const f16 *A, int lda, const f16 *B, int ldb, float *C, int ldc,
                                size_t kn, int ordered) {
    int n = 0;
    for (; n + 2 <= N; n += 2)
        for (int m = 0; m < M; m += 2) {
            vfloat32m4_t c00 = __riscv_vfmv_v_f_f32m4(0.0f, kn), c01 = c00, c10 = c00, c11 = c00;
            for (int l = 0; l < K; l += (int) kn) {
                const vfloat16m2_t a0 = __riscv_vle16_v_f16m2(A + (size_t) m * lda + l, kn);
                const vfloat16m2_t a1 = __riscv_vle16_v_f16m2(A + (size_t) (m + 1) * lda + l, kn);
                const vfloat16m2_t b0 = __riscv_vle16_v_f16m2(B + (size_t) n * ldb + l, kn);
                const vfloat16m2_t b1 = __riscv_vle16_v_f16m2(B + (size_t) (n + 1) * ldb + l, kn);
                c00 = __riscv_vfwmacc_vv_f32m4(c00, a0, b0, kn);
                c10 = __riscv_vfwmacc_vv_f32m4(c10, a1, b0, kn);
                c01 = __riscv_vfwmacc_vv_f32m4(c01, a0, b1, kn);
                c11 = __riscv_vfwmacc_vv_f32m4(c11, a1, b1, kn);
            }
            C[(size_t) n * ldc + m] = tile_hsum(c00, kn, ordered);
            C[(size_t) n * ldc + m + 1] = tile_hsum(c10, kn, ordered);
            C[(size_t) (n + 1) * ldc + m] = tile_hsum(c01, kn, ordered);
            C[(size_t) (n + 1) * ldc + m + 1] = tile_hsum(c11, kn, ordered);
        }
    if (n < N)
        for (int m = 0; m < M; m += 2) {
            vfloat32m4_t c00 = __riscv_vfmv_v_f_f32m4(0.0f, kn), c10 = c00;
            for (int l = 0; l < K; l += (int) kn) {
                const vfloat16m2_t b0 = __riscv_vle16_v_f16m2(B + (size_t) n * ldb + l, kn);
                c00 = __riscv_vfwmacc_vv_f32m4(c00, __riscv_vle16_v_f16m2(A + (size_t) m * lda + l, kn), b0, kn);
                c10 = __riscv_vfwmacc_vv_f32m4(c10, __riscv_vle16_v_f16m2(A + (size_t) (m + 1) * lda + l, kn), b0, kn);
            }
            C[(size_t) n * ldc + m] = tile_hsum(c00, kn, ordered);
            C[(size_t) n * ldc + m + 1] = tile_hsum(c10, kn, ordered);
        }
}

__attribute__((noinline)) static void gemm_cap16(int M, int N, int K, const f16 *A, int lda, const f16 *B, int ldb,
                                                 float *C, int ldc) {
    gemm_tile2x2(M, N, K, A, lda, B, ldb, C, ldc, 16, 1);
}

__attribute__((noinline)) static void gemm_uncap(int M, int N, int K, const f16 *A, int lda, const f16 *B, int ldb,
                                                 float *C, int ldc) {
    gemm_tile2x2(M, N, K, A, lda, B, ldb, C, ldc, __riscv_vsetvlmax_e32m4(), 0);
}

static uint64_t fnv1a(const void *p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) { h ^= ((const uint8_t *) p)[i]; h *= 1099511628211ull; }
    return h;
}

static uint32_t rng = 12345u;
static float urand(void) { rng = rng * 1664525u + 1013904223u; return (float) (rng >> 8) / 16777216.0f; }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: %s ref|seqk|seqk_auto|cap16|uncap kq|kqv N\n", argv[0]); return 1; }
    const char *var = argv[1];
    const int kqv = strcmp(argv[2], "kqv") == 0, N = atoi(argv[3]);
    const int M = kqv ? 64 : 4096, K = kqv ? 4096 : 64;
    f16 *A = malloc(sizeof(f16) * M * K), *B = malloc(sizeof(f16) * N * K);
    float *C = calloc((size_t) M * N, sizeof(float));
    // A: values in [-1, 1) (K or V); B: KQ -> query values in [-1, 1), KQV -> softmax-like positive weights summing to ~1
    for (int i = 0; i < M * K; i++) A[i] = (f16) (2.0f * urand() - 1.0f);
    for (int n = 0; n < N; n++)
        for (int k = 0; k < K; k++) B[n * K + k] = (f16) (kqv ? 2.0f * urand() / K : 2.0f * urand() - 1.0f);
    if (!strcmp(var, "ref")) gemm_ref(M, N, K, A, K, B, K, C, M);
    else if (!strcmp(var, "seqk")) gemm_seqk(M, N, K, A, K, B, K, C, M);
    else if (!strcmp(var, "seqk_auto")) gemm_seqk_auto(M, N, K, A, K, B, K, C, M);
    else if (!strcmp(var, "cap16")) gemm_cap16(M, N, K, A, K, B, K, C, M);
    else if (!strcmp(var, "uncap")) {
        if (K % (int) __riscv_vsetvlmax_e32m4()) { printf("%s %s N=%d: n/a (K %% VLMAX != 0)\n", var, argv[2], N); return 0; }
        gemm_uncap(M, N, K, A, K, B, K, C, M);
    } else { fprintf(stderr, "bad variant\n"); return 1; }
    double maxrel = 0;  // vs FP64 sum of the exact products
    for (int n = 0; n < N; n++)
        for (int m = 0; m < M; m++) {
            double s = 0, sa = 0;
            for (int k = 0; k < K; k++) {
                const double p = (double) A[m * K + k] * (double) B[n * K + k];
                s += p; sa += fabs(p);
            }
            const double e = fabs(C[n * M + m] - s) / sa;  // error relative to sum |products| (condition-free)
            if (e > maxrel) maxrel = e;
        }
    printf("%s %s N=%d: all %016llx col0 %016llx maxerr/sum|p| %.3g\n", var, argv[2], N,
           (unsigned long long) fnv1a(C, sizeof(float) * (size_t) M * N), (unsigned long long) fnv1a(C, sizeof(float) * M),
           maxrel);
    return 0;
}
