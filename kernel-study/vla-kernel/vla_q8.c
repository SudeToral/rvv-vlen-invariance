#include "vla_q8.h"

#include <assert.h>
#include <stdlib.h>
#include <riscv_vector.h>

#if defined(__riscv_zvfh) || defined(__riscv_zfh)
#error "build this file without Zfh/Zvfh: the kernel must not depend on them"
#endif

int vla_q8_0_supported(int64_t rows, int64_t k) {
    return rows > 0 && rows % VLA_ROWS == 0 && k > 0 && k % QK8_0 == 0;
}

void vla_repack_q8_0(vla_block_q8_0x64 * dst, const block_q8_0 * src, int64_t rows, int64_t k) {
    assert(vla_q8_0_supported(rows, k));
    const int64_t nb = k / QK8_0;
    for (int64_t g = 0; g < rows / VLA_ROWS; g++) {
        for (int64_t l = 0; l < nb; l++) {
            vla_block_q8_0x64 * out = &dst[g * nb + l];
            for (int r = 0; r < VLA_ROWS; r++) {
                const block_q8_0 * in = &src[(g * VLA_ROWS + r) * nb + l];
                out->d[r] = vla_fp16_to_fp32(in->d);
                for (int i = 0; i < QK8_0; i++) {
                    out->qs[i * VLA_ROWS + r] = in->qs[i];
                }
            }
        }
    }
}

void vla_repack_q8_0_dot(vla_block_q8_0x64 * dst, const block_q8_0 * src, int64_t rows, int64_t k) {
    assert(vla_q8_0_supported(rows, k));
    const int64_t nb = k / QK8_0;
    for (int64_t g = 0; g < rows / VLA_ROWS; g++) {
        for (int64_t l = 0; l < nb; l++) {
            vla_block_q8_0x64 * out = &dst[g * nb + l];
            for (int r = 0; r < VLA_ROWS; r++) {
                const block_q8_0 * in = &src[(g * VLA_ROWS + r) * nb + l];
                out->d[r] = vla_fp16_to_fp32(in->d);
                for (int i = 0; i < QK8_0; i++) {
                    out->qs[((i / 4) * VLA_ROWS + r) * 4 + i % 4] = in->qs[i];
                }
            }
        }
    }
}

void vla_gemm_q8_0_q8_0(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    const int nb = n / QK8_0;
    assert(n % QK8_0 == 0 && nb > 0);
    assert(nr % 4 == 0);
    assert(nc % VLA_ROWS == 0);

    // activation scales of the current token group, converted once instead of once per slice
    float ad[nb][4];

    for (int y = 0; y < nr / 4; y++) {
        const vla_block_q8_0x4 * a_ptr = (const vla_block_q8_0x4 *) vy + y * nb;
        for (int l = 0; l < nb; l++) {
            for (int t = 0; t < 4; t++) {
                ad[l][t] = vla_fp16_to_fp32(a_ptr[l].d[t]);
            }
        }
        for (int x = 0; x < nc / VLA_ROWS; x++) {
            const vla_block_q8_0x64 * b_ptr = (const vla_block_q8_0x64 *) vx + x * nb;
            // one slice = VLEN/16 rows (e32 at LMUL 2)
            for (int r0 = 0; r0 < VLA_ROWS;) {
                const size_t vl = __riscv_vsetvl_e32m2(VLA_ROWS - r0);

                vfloat32m2_t sumf_0 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
                vfloat32m2_t sumf_1 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
                vfloat32m2_t sumf_2 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
                vfloat32m2_t sumf_3 = __riscv_vfmv_v_f_f32m2(0.0f, vl);

                for (int l = 0; l < nb; l++) {
                    const int8_t * b_qs = b_ptr[l].qs + r0;
                    const int8_t * a_qs = a_ptr[l].qs;

                    // exact per-block integer sums: |sum| <= 32 * 128 * 128 = 2^19
                    vint32m2_t sumi_0 = __riscv_vmv_v_x_i32m2(0, vl);
                    vint32m2_t sumi_1 = __riscv_vmv_v_x_i32m2(0, vl);
                    vint32m2_t sumi_2 = __riscv_vmv_v_x_i32m2(0, vl);
                    vint32m2_t sumi_3 = __riscv_vmv_v_x_i32m2(0, vl);

                    for (int i = 0; i < QK8_0; i++) {
                        // weights widened to int16 once for all 4 tokens, then one
                        // widening multiply-add per token (int16 x int16 -> int32)
                        const vint16m1_t b = __riscv_vsext_vf2_i16m1(__riscv_vle8_v_i8mf2(b_qs + i * VLA_ROWS, vl), vl);
                        sumi_0 = __riscv_vwmacc_vx_i32m2(sumi_0, a_qs[i * 4 + 0], b, vl);
                        sumi_1 = __riscv_vwmacc_vx_i32m2(sumi_1, a_qs[i * 4 + 1], b, vl);
                        sumi_2 = __riscv_vwmacc_vx_i32m2(sumi_2, a_qs[i * 4 + 2], b, vl);
                        sumi_3 = __riscv_vwmacc_vx_i32m2(sumi_3, a_qs[i * 4 + 3], b, vl);
                    }

                    // d_w * d_a is exact in FP32 (two 11-bit significands)
                    const vfloat32m2_t d_w = __riscv_vle32_v_f32m2(b_ptr[l].d + r0, vl);
                    sumf_0 = __riscv_vfmacc_vv_f32m2(sumf_0, __riscv_vfcvt_f_x_v_f32m2(sumi_0, vl), __riscv_vfmul_vf_f32m2(d_w, ad[l][0], vl), vl);
                    sumf_1 = __riscv_vfmacc_vv_f32m2(sumf_1, __riscv_vfcvt_f_x_v_f32m2(sumi_1, vl), __riscv_vfmul_vf_f32m2(d_w, ad[l][1], vl), vl);
                    sumf_2 = __riscv_vfmacc_vv_f32m2(sumf_2, __riscv_vfcvt_f_x_v_f32m2(sumi_2, vl), __riscv_vfmul_vf_f32m2(d_w, ad[l][2], vl), vl);
                    sumf_3 = __riscv_vfmacc_vv_f32m2(sumf_3, __riscv_vfcvt_f_x_v_f32m2(sumi_3, vl), __riscv_vfmul_vf_f32m2(d_w, ad[l][3], vl), vl);
                }

                float * out = s + (size_t) (y * 4) * bs + (size_t) x * VLA_ROWS + r0;
                __riscv_vse32_v_f32m2(out + 0 * bs, sumf_0, vl);
                __riscv_vse32_v_f32m2(out + 1 * bs, sumf_1, vl);
                __riscv_vse32_v_f32m2(out + 2 * bs, sumf_2, vl);
                __riscv_vse32_v_f32m2(out + 3 * bs, sumf_3, vl);
                r0 += (int) vl;
            }
        }
    }
}

void vla_gemv_q8_0_q8_0(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    const int nb = n / QK8_0;
    assert(n % QK8_0 == 0 && nb > 0);
    assert(nr == 1);
    assert(nc % VLA_ROWS == 0);
    (void) bs;
    (void) nr;

    // one token has no reuse across tokens, so take wider slices instead:
    // VLEN/8 rows (e32 at LMUL 4)
    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / VLA_ROWS; x++) {
        const vla_block_q8_0x64 * b_ptr = (const vla_block_q8_0x64 *) vx + x * nb;
        for (int r0 = 0; r0 < VLA_ROWS;) {
            const size_t vl = __riscv_vsetvl_e32m4(VLA_ROWS - r0);
            vfloat32m4_t sumf = __riscv_vfmv_v_f_f32m4(0.0f, vl);
            for (int l = 0; l < nb; l++) {
                const int8_t * b_qs = b_ptr[l].qs + r0;
                vint32m4_t sumi = __riscv_vmv_v_x_i32m4(0, vl);
                for (int i = 0; i < QK8_0; i++) {
                    const vint16m2_t b = __riscv_vsext_vf2_i16m2(__riscv_vle8_v_i8m1(b_qs + i * VLA_ROWS, vl), vl);
                    sumi = __riscv_vwmacc_vx_i32m4(sumi, a_ptr[l].qs[i], b, vl);
                }
                const vfloat32m4_t d_w = __riscv_vle32_v_f32m4(b_ptr[l].d + r0, vl);
                const float d_a = vla_fp16_to_fp32(a_ptr[l].d);
                sumf = __riscv_vfmacc_vv_f32m4(sumf, __riscv_vfcvt_f_x_v_f32m4(sumi, vl), __riscv_vfmul_vf_f32m4(d_w, d_a, vl), vl);
            }
            __riscv_vse32_v_f32m4(s + (size_t) x * VLA_ROWS + r0, sumf, vl);
            r0 += (int) vl;
        }
    }
}

// Cache-blocked kernels (idea B). Same arithmetic per output as above, in the same order, so the
// results are bit-identical; only the order in which outputs are worked on changes.

static size_t vla_l1_bytes = 32 << 10;
static size_t vla_l2_bytes = 512 << 10;

void vla_q8_set_cache(size_t l1_bytes, size_t l2_bytes) {
    vla_l1_bytes = l1_bytes;
    vla_l2_bytes = l2_bytes;
}

static int vla_token_rule = 1;

void vla_q8_set_token_rule(int rule) {
    vla_token_rule = rule;
}

static int vla_force_ty, vla_force_kb;  // 0 = rule (blocking sweep, not for production)
static int vla_psum_private;

void vla_q8_set_psum_private(int on) {
    vla_psum_private = on;
}

static int vla_wide;
static int vla_dot;

void vla_q8_set_dot(int on) {
    vla_dot = on;
}

void vla_q8_set_wide(int on) {
    vla_wide = on;
}

void vla_q8_force_blocking(int ty, int kb) {
    vla_force_ty = ty;
    vla_force_kb = kb;
}

#if defined(VLA_SCRATCH_TLS)
// llama.cpp integration (2026-11-07): one growing buffer per thread instead of malloc/free per call,
// which would add mmap/page-fault time for buffers above glibc's mmap threshold; same contents
static void * vla_scratch(size_t bytes) {
    static __thread void * p;
    static __thread size_t cap;
    if (bytes > cap) {
        free(p);
        p   = malloc(bytes);
        cap = bytes;
        assert(p);
    }
    return p;
}

// the same for the FP16-scale kernels: a separate copy keeps the FP32 kernels' code unchanged (with a third and
// fourth caller GCC stops partially inlining vla_scratch into them)
static void * vla_scratch_h(size_t bytes) {
    static __thread void * p;
    static __thread size_t cap;
    if (bytes > cap) {
        free(p);
        p   = malloc(bytes);
        cap = bytes;
        assert(p);
    }
    return p;
}
#endif

// k-blocks per chunk: one row group's weights and one block of activations per k-block fill at
// most a quarter of L1, so every slice and token group reuses the group's lines while they are
// cached (a quarter, not half: with 2-4 ways, random page placement causes conflict misses at half,
// E7 sensitivity on 896x896)
static int vla_k_chunk(int nb, size_t act_block_bytes) {
    const int kb = (int) (vla_l1_bytes / 4 / (sizeof(vla_block_q8_0x64) + act_block_bytes));
    return kb < 1 ? 1 : kb > nb ? nb : kb;
}

// Zvqdotq (draft, not ratified; 2026-11-08): vqdot.vx vd, vs2, rs1 adds, per 32-bit element, the 4 products of
// the signed bytes of vs2's element and of rs1. GCC 14 does not know it, so it is emitted as a raw word with fixed
// registers: accumulators v8/v10/v12/v14 (e32m2) or v8 (e32m4), weights v16, activations t0-t3 (x5, x6, x7, x28).
// The surrounding intrinsics leave vtype at SEW 32 with the same vl. Nothing in C guarantees that, so check-vqdot.py
// proves it on every build's object (vtype dataflow over each function; build.sh and int-test.sh fail otherwise).
#define VLA_VQDOT_VX(vd, vs2, rs1) ".word " #vd "<<7 | " #rs1 "<<15 | " #vs2 "<<20 | 0x2c<<26 | 1<<25 | 6<<12 | 0x57"

static inline int32_t vla_ld32(const int8_t * p) {
    int32_t v;
    memcpy(&v, __builtin_assume_aligned(p, 4), sizeof(v));
    return v;
}

// gemm slices with Zvqdotq: weights in the dot layout (vla_repack_q8_0_dot: 4 consecutive values of a row in one
// 32-bit lane), activations in llama.cpp's 4x4 layout (qs[g*16 + t*4 + q] = value 4g+q of token t); one vector
// load and 4 vqdot per 4 values instead of 4 x (load, sign-extend, 4 vwmacc). Integer block sums are exact, the FP
// operations per output are the same as in the e32m2 slices -> bit-identical.
static void vla_slices_dot(const vla_block_q8_0x64 * b_ptr, const vla_block_q8_0x4 * a_ptr, const float (*ad)[4], int l0,
                           int l1, int nb, float * out, size_t bs, float * tmp, size_t ts) {
    for (int r0 = 0; r0 < VLA_ROWS;) {
        const size_t vl = __riscv_vsetvl_e32m2(VLA_ROWS - r0);
        vfloat32m2_t sumf_0, sumf_1, sumf_2, sumf_3;
        if (l0 == 0) {
            sumf_0 = sumf_1 = sumf_2 = sumf_3 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        } else {
            sumf_0 = __riscv_vle32_v_f32m2(tmp + 0 * ts + r0, vl);
            sumf_1 = __riscv_vle32_v_f32m2(tmp + 1 * ts + r0, vl);
            sumf_2 = __riscv_vle32_v_f32m2(tmp + 2 * ts + r0, vl);
            sumf_3 = __riscv_vle32_v_f32m2(tmp + 3 * ts + r0, vl);
        }
        for (int l = l0; l < l1; l++) {
            const int8_t * b_qs = b_ptr[l].qs + r0 * 4;
            const int8_t * a_qs = a_ptr[l].qs;
            register vint32m2_t sumi_0 __asm__("v8")  = __riscv_vmv_v_x_i32m2(0, vl);
            register vint32m2_t sumi_1 __asm__("v10") = __riscv_vmv_v_x_i32m2(0, vl);
            register vint32m2_t sumi_2 __asm__("v12") = __riscv_vmv_v_x_i32m2(0, vl);
            register vint32m2_t sumi_3 __asm__("v14") = __riscv_vmv_v_x_i32m2(0, vl);
            for (int g = 0; g < QK8_0 / 4; g++) {
                register vint32m2_t b __asm__("v16") = __riscv_vle32_v_i32m2((const int32_t *) (b_qs + g * 4 * VLA_ROWS), vl);
                register int32_t    a0 __asm__("t0") = vla_ld32(a_qs + g * 16 + 0);
                register int32_t    a1 __asm__("t1") = vla_ld32(a_qs + g * 16 + 4);
                register int32_t    a2 __asm__("t2") = vla_ld32(a_qs + g * 16 + 8);
                register int32_t    a3 __asm__("t3") = vla_ld32(a_qs + g * 16 + 12);
                __asm__ volatile(VLA_VQDOT_VX(8, 16, 5) : "+vr"(sumi_0) : "vr"(b), "r"(a0));
                __asm__ volatile(VLA_VQDOT_VX(10, 16, 6) : "+vr"(sumi_1) : "vr"(b), "r"(a1));
                __asm__ volatile(VLA_VQDOT_VX(12, 16, 7) : "+vr"(sumi_2) : "vr"(b), "r"(a2));
                __asm__ volatile(VLA_VQDOT_VX(14, 16, 28) : "+vr"(sumi_3) : "vr"(b), "r"(a3));
            }
            const float *      ad_l = ad[l];
            const vfloat32m2_t d_w  = __riscv_vle32_v_f32m2(b_ptr[l].d + r0, vl);
            sumf_0 = __riscv_vfmacc_vv_f32m2(sumf_0, __riscv_vfcvt_f_x_v_f32m2(sumi_0, vl), __riscv_vfmul_vf_f32m2(d_w, ad_l[0], vl), vl);
            sumf_1 = __riscv_vfmacc_vv_f32m2(sumf_1, __riscv_vfcvt_f_x_v_f32m2(sumi_1, vl), __riscv_vfmul_vf_f32m2(d_w, ad_l[1], vl), vl);
            sumf_2 = __riscv_vfmacc_vv_f32m2(sumf_2, __riscv_vfcvt_f_x_v_f32m2(sumi_2, vl), __riscv_vfmul_vf_f32m2(d_w, ad_l[2], vl), vl);
            sumf_3 = __riscv_vfmacc_vv_f32m2(sumf_3, __riscv_vfcvt_f_x_v_f32m2(sumi_3, vl), __riscv_vfmul_vf_f32m2(d_w, ad_l[3], vl), vl);
        }
        float *      dst = l1 == nb ? out : tmp;
        const size_t ds  = l1 == nb ? bs : ts;
        __riscv_vse32_v_f32m2(dst + 0 * ds + r0, sumf_0, vl);
        __riscv_vse32_v_f32m2(dst + 1 * ds + r0, sumf_1, vl);
        __riscv_vse32_v_f32m2(dst + 2 * ds + r0, sumf_2, vl);
        __riscv_vse32_v_f32m2(dst + 3 * ds + r0, sumf_3, vl);
        r0 += (int) vl;
    }
}

// Slice-outer gemm (2026-11-06): one slice (VLEN/16 rows) at a time over all tokens and the full k,
// partial sums in registers. A thread's weight working set is one slice (like vec_dot's 16-row chunk),
// so all threads' activations can stay in a shared L2 when k is small; activation scales are converted
// per slice. Same arithmetic per output as vla_gemm_q8_0_q8_0, so the results are bit-identical.
void vla_gemm_q8_0_q8_0_sliceouter(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    const int nb = n / QK8_0;
    assert(n % QK8_0 == 0 && nb > 0);
    assert(nr % 4 == 0);
    assert(nc % VLA_ROWS == 0);

    for (int x = 0; x < nc / VLA_ROWS; x++) {
        const vla_block_q8_0x64 * b_ptr = (const vla_block_q8_0x64 *) vx + x * nb;
        for (int r0 = 0; r0 < VLA_ROWS;) {
            const size_t vl = __riscv_vsetvl_e32m2(VLA_ROWS - r0);
            for (int y = 0; y < nr / 4; y++) {
                const vla_block_q8_0x4 * a_ptr = (const vla_block_q8_0x4 *) vy + y * nb;

                vfloat32m2_t sumf_0 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
                vfloat32m2_t sumf_1 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
                vfloat32m2_t sumf_2 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
                vfloat32m2_t sumf_3 = __riscv_vfmv_v_f_f32m2(0.0f, vl);

                for (int l = 0; l < nb; l++) {
                    const int8_t * b_qs = b_ptr[l].qs + r0;
                    const int8_t * a_qs = a_ptr[l].qs;

                    vint32m2_t sumi_0 = __riscv_vmv_v_x_i32m2(0, vl);
                    vint32m2_t sumi_1 = __riscv_vmv_v_x_i32m2(0, vl);
                    vint32m2_t sumi_2 = __riscv_vmv_v_x_i32m2(0, vl);
                    vint32m2_t sumi_3 = __riscv_vmv_v_x_i32m2(0, vl);

                    for (int i = 0; i < QK8_0; i++) {
                        const vint16m1_t b = __riscv_vsext_vf2_i16m1(__riscv_vle8_v_i8mf2(b_qs + i * VLA_ROWS, vl), vl);
                        sumi_0 = __riscv_vwmacc_vx_i32m2(sumi_0, a_qs[i * 4 + 0], b, vl);
                        sumi_1 = __riscv_vwmacc_vx_i32m2(sumi_1, a_qs[i * 4 + 1], b, vl);
                        sumi_2 = __riscv_vwmacc_vx_i32m2(sumi_2, a_qs[i * 4 + 2], b, vl);
                        sumi_3 = __riscv_vwmacc_vx_i32m2(sumi_3, a_qs[i * 4 + 3], b, vl);
                    }

                    const vfloat32m2_t d_w = __riscv_vle32_v_f32m2(b_ptr[l].d + r0, vl);
                    sumf_0 = __riscv_vfmacc_vv_f32m2(sumf_0, __riscv_vfcvt_f_x_v_f32m2(sumi_0, vl), __riscv_vfmul_vf_f32m2(d_w, vla_fp16_to_fp32(a_ptr[l].d[0]), vl), vl);
                    sumf_1 = __riscv_vfmacc_vv_f32m2(sumf_1, __riscv_vfcvt_f_x_v_f32m2(sumi_1, vl), __riscv_vfmul_vf_f32m2(d_w, vla_fp16_to_fp32(a_ptr[l].d[1]), vl), vl);
                    sumf_2 = __riscv_vfmacc_vv_f32m2(sumf_2, __riscv_vfcvt_f_x_v_f32m2(sumi_2, vl), __riscv_vfmul_vf_f32m2(d_w, vla_fp16_to_fp32(a_ptr[l].d[2]), vl), vl);
                    sumf_3 = __riscv_vfmacc_vv_f32m2(sumf_3, __riscv_vfcvt_f_x_v_f32m2(sumi_3, vl), __riscv_vfmul_vf_f32m2(d_w, vla_fp16_to_fp32(a_ptr[l].d[3]), vl), vl);
                }

                float * out = s + (size_t) (y * 4) * bs + (size_t) x * VLA_ROWS + r0;
                __riscv_vse32_v_f32m2(out + 0 * bs, sumf_0, vl);
                __riscv_vse32_v_f32m2(out + 1 * bs, sumf_1, vl);
                __riscv_vse32_v_f32m2(out + 2 * bs, sumf_2, vl);
                __riscv_vse32_v_f32m2(out + 3 * bs, sumf_3, vl);
            }
            r0 += (int) vl;
        }
    }
}

// Blocked gemv with Zvqdotq (2026-11-08): weights in the dot layout, the activation row is a plain block_q8_0
// (4 consecutive values = one 32-bit word). Same chunks, slices (e32m4) and FP operations as the blocked gemv.
void vla_gemv_q8_0_q8_0_dot(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    const int nb = n / QK8_0;
    assert(n % QK8_0 == 0 && nb > 0);
    assert(nr == 1);
    assert(nc % VLA_ROWS == 0);
    (void) bs;
    (void) nr;

    const int          kb    = vla_k_chunk(nb, sizeof(block_q8_0));
    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / VLA_ROWS; x++) {
        const vla_block_q8_0x64 * b_ptr = (const vla_block_q8_0x64 *) vx + x * nb;
        for (int l0 = 0; l0 < nb; l0 += kb) {
            const int l1 = l0 + kb < nb ? l0 + kb : nb;
            for (int r0 = 0; r0 < VLA_ROWS;) {
                const size_t vl  = __riscv_vsetvl_e32m4(VLA_ROWS - r0);
                float *      out = s + (size_t) x * VLA_ROWS + r0;
                vfloat32m4_t sumf = l0 == 0 ? __riscv_vfmv_v_f_f32m4(0.0f, vl) : __riscv_vle32_v_f32m4(out, vl);
                for (int l = l0; l < l1; l++) {
                    const int8_t * b_qs = b_ptr[l].qs + r0 * 4;
                    register vint32m4_t sumi __asm__("v8") = __riscv_vmv_v_x_i32m4(0, vl);
                    for (int g = 0; g < QK8_0 / 4; g++) {
                        register vint32m4_t b __asm__("v16") = __riscv_vle32_v_i32m4((const int32_t *) (b_qs + g * 4 * VLA_ROWS), vl);
                        // block_q8_0 is 34 B, so qs is only 2-byte aligned: two halfword loads (a memcpy of 4
                        // bytes became an e8 vector copy, leaving SEW 8 for the vqdot)
#if defined(VLA_VQDOT_MEMCPY_CONTROL)  // negative control for check-vqdot.py only: the first version (vtype bug)
                        int32_t a0v;
                        memcpy(&a0v, a_ptr[l].qs + g * 4, 4);
                        register int32_t a0 __asm__("t0") = a0v;
#else
                        const uint16_t * h = __builtin_assume_aligned(a_ptr[l].qs + g * 4, 2);
                        register int32_t a0 __asm__("t0") = (int32_t) ((uint32_t) h[0] | (uint32_t) h[1] << 16);
#endif
                        __asm__ volatile(VLA_VQDOT_VX(8, 16, 5) : "+vr"(sumi) : "vr"(b), "r"(a0));
                    }
                    const vfloat32m4_t d_w = __riscv_vle32_v_f32m4(b_ptr[l].d + r0, vl);
                    const float d_a = vla_fp16_to_fp32(a_ptr[l].d);
                    sumf = __riscv_vfmacc_vv_f32m4(sumf, __riscv_vfcvt_f_x_v_f32m4(sumi, vl), __riscv_vfmul_vf_f32m4(d_w, d_a, vl), vl);
                }
                __riscv_vse32_v_f32m4(out, sumf, vl);
                r0 += (int) vl;
            }
        }
    }
}

// Blocked gemv that sums two products in int16 before widening (R2 review, 2026-11-04): two
// int8 x int8 products and one int16 -> int32 add per two values instead of two int32 vwmacc.
// Needs activations in [-127, 127] (llama.cpp's Q8_0 quantizers never emit -128, E5): then
// |2 products| <= 2 * 128 * 127 = 32512 fits int16 and the int32 block sums are unchanged, so
// results are bit-identical to vla_gemv_q8_0_q8_0_blocked. Weights may be any int8.
void vla_gemv_q8_0_q8_0_pair(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    const int nb = n / QK8_0;
    assert(n % QK8_0 == 0 && nb > 0);
    assert(nr == 1);
    assert(nc % VLA_ROWS == 0);
    (void) bs;
    (void) nr;

    const int          kb    = vla_k_chunk(nb, sizeof(block_q8_0));
    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / VLA_ROWS; x++) {
        const vla_block_q8_0x64 * b_ptr = (const vla_block_q8_0x64 *) vx + x * nb;
        for (int l0 = 0; l0 < nb; l0 += kb) {
            const int l1 = l0 + kb < nb ? l0 + kb : nb;
            for (int r0 = 0; r0 < VLA_ROWS;) {
                const size_t vl  = __riscv_vsetvl_e32m4(VLA_ROWS - r0);
                float *      out = s + (size_t) x * VLA_ROWS + r0;
                vfloat32m4_t sumf = l0 == 0 ? __riscv_vfmv_v_f_f32m4(0.0f, vl) : __riscv_vle32_v_f32m4(out, vl);
                for (int l = l0; l < l1; l++) {
                    const int8_t * b_qs = b_ptr[l].qs + r0;
                    const int8_t * a_qs = a_ptr[l].qs;
                    vint32m4_t sumi = __riscv_vmv_v_x_i32m4(0, vl);
                    for (int i = 0; i < QK8_0; i += 2) {
                        const vint8m1_t w0 = __riscv_vle8_v_i8m1(b_qs + i * VLA_ROWS, vl);
                        const vint8m1_t w1 = __riscv_vle8_v_i8m1(b_qs + (i + 1) * VLA_ROWS, vl);
                        vint16m2_t      p  = __riscv_vwmul_vx_i16m2(w0, a_qs[i], vl);
                        p    = __riscv_vwmacc_vx_i16m2(p, a_qs[i + 1], w1, vl);
                        sumi = __riscv_vwadd_wv_i32m4(sumi, p, vl);
                    }
                    const vfloat32m4_t d_w = __riscv_vle32_v_f32m4(b_ptr[l].d + r0, vl);
                    const float d_a = vla_fp16_to_fp32(a_ptr[l].d);
                    sumf = __riscv_vfmacc_vv_f32m4(sumf, __riscv_vfcvt_f_x_v_f32m4(sumi, vl), __riscv_vfmul_vf_f32m4(d_w, d_a, vl), vl);
                }
                __riscv_vse32_v_f32m4(out, sumf, vl);
                r0 += (int) vl;
            }
        }
    }
}

// E6 gemv (slices of VLEN/16 rows, e32 at LMUL 2), kept for ablation
void vla_gemv_q8_0_q8_0_m2(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    const int nb = n / QK8_0;
    assert(n % QK8_0 == 0 && nb > 0);
    assert(nr == 1);
    assert(nc % VLA_ROWS == 0);
    (void) bs;
    (void) nr;

    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / VLA_ROWS; x++) {
        const vla_block_q8_0x64 * b_ptr = (const vla_block_q8_0x64 *) vx + x * nb;
        for (int r0 = 0; r0 < VLA_ROWS;) {
            const size_t vl = __riscv_vsetvl_e32m2(VLA_ROWS - r0);
            vfloat32m2_t sumf = __riscv_vfmv_v_f_f32m2(0.0f, vl);
            for (int l = 0; l < nb; l++) {
                const int8_t * b_qs = b_ptr[l].qs + r0;
                vint32m2_t sumi = __riscv_vmv_v_x_i32m2(0, vl);
                for (int i = 0; i < QK8_0; i++) {
                    const vint16m1_t b = __riscv_vsext_vf2_i16m1(__riscv_vle8_v_i8mf2(b_qs + i * VLA_ROWS, vl), vl);
                    sumi = __riscv_vwmacc_vx_i32m2(sumi, a_ptr[l].qs[i], b, vl);
                }
                const vfloat32m2_t d_w = __riscv_vle32_v_f32m2(b_ptr[l].d + r0, vl);
                const float d_a = vla_fp16_to_fp32(a_ptr[l].d);
                sumf = __riscv_vfmacc_vv_f32m2(sumf, __riscv_vfcvt_f_x_v_f32m2(sumi, vl), __riscv_vfmul_vf_f32m2(d_w, d_a, vl), vl);
            }
            __riscv_vse32_v_f32m2(s + (size_t) x * VLA_ROWS + r0, sumf, vl);
            r0 += (int) vl;
        }
    }
}

// E4 kernels (vwmul int8 -> int16, vwadd.wv into int32), kept as the ablation baseline

void vla_gemm_q8_0_q8_0_base(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    const int nb = n / QK8_0;
    assert(n % QK8_0 == 0 && nb > 0);
    assert(nr % 4 == 0);
    assert(nc % VLA_ROWS == 0);

    // activation scales of the current token group, converted once instead of once per slice
    float ad[nb][4];

    for (int y = 0; y < nr / 4; y++) {
        const vla_block_q8_0x4 * a_ptr = (const vla_block_q8_0x4 *) vy + y * nb;
        for (int l = 0; l < nb; l++) {
            for (int t = 0; t < 4; t++) {
                ad[l][t] = vla_fp16_to_fp32(a_ptr[l].d[t]);
            }
        }
        for (int x = 0; x < nc / VLA_ROWS; x++) {
            const vla_block_q8_0x64 * b_ptr = (const vla_block_q8_0x64 *) vx + x * nb;
            // one slice = VLEN/16 rows (e32 at LMUL 2)
            for (int r0 = 0; r0 < VLA_ROWS;) {
                const size_t vl = __riscv_vsetvl_e32m2(VLA_ROWS - r0);

                vfloat32m2_t sumf_0 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
                vfloat32m2_t sumf_1 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
                vfloat32m2_t sumf_2 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
                vfloat32m2_t sumf_3 = __riscv_vfmv_v_f_f32m2(0.0f, vl);

                for (int l = 0; l < nb; l++) {
                    const int8_t * b_qs = b_ptr[l].qs + r0;
                    const int8_t * a_qs = a_ptr[l].qs;

                    // exact per-block integer sums: |sum| <= 32 * 128 * 128 < 2^31
                    vint32m2_t sumi_0 = __riscv_vmv_v_x_i32m2(0, vl);
                    vint32m2_t sumi_1 = __riscv_vmv_v_x_i32m2(0, vl);
                    vint32m2_t sumi_2 = __riscv_vmv_v_x_i32m2(0, vl);
                    vint32m2_t sumi_3 = __riscv_vmv_v_x_i32m2(0, vl);

                    for (int i = 0; i < QK8_0; i++) {
                        const vint8mf2_t b = __riscv_vle8_v_i8mf2(b_qs + i * VLA_ROWS, vl);
                        sumi_0 = __riscv_vwadd_wv_i32m2(sumi_0, __riscv_vwmul_vx_i16m1(b, a_qs[i * 4 + 0], vl), vl);
                        sumi_1 = __riscv_vwadd_wv_i32m2(sumi_1, __riscv_vwmul_vx_i16m1(b, a_qs[i * 4 + 1], vl), vl);
                        sumi_2 = __riscv_vwadd_wv_i32m2(sumi_2, __riscv_vwmul_vx_i16m1(b, a_qs[i * 4 + 2], vl), vl);
                        sumi_3 = __riscv_vwadd_wv_i32m2(sumi_3, __riscv_vwmul_vx_i16m1(b, a_qs[i * 4 + 3], vl), vl);
                    }

                    // d_w * d_a is exact in FP32 (two 11-bit significands)
                    const vfloat32m2_t d_w = __riscv_vle32_v_f32m2(b_ptr[l].d + r0, vl);
                    sumf_0 = __riscv_vfmacc_vv_f32m2(sumf_0, __riscv_vfcvt_f_x_v_f32m2(sumi_0, vl), __riscv_vfmul_vf_f32m2(d_w, ad[l][0], vl), vl);
                    sumf_1 = __riscv_vfmacc_vv_f32m2(sumf_1, __riscv_vfcvt_f_x_v_f32m2(sumi_1, vl), __riscv_vfmul_vf_f32m2(d_w, ad[l][1], vl), vl);
                    sumf_2 = __riscv_vfmacc_vv_f32m2(sumf_2, __riscv_vfcvt_f_x_v_f32m2(sumi_2, vl), __riscv_vfmul_vf_f32m2(d_w, ad[l][2], vl), vl);
                    sumf_3 = __riscv_vfmacc_vv_f32m2(sumf_3, __riscv_vfcvt_f_x_v_f32m2(sumi_3, vl), __riscv_vfmul_vf_f32m2(d_w, ad[l][3], vl), vl);
                }

                float * out = s + (size_t) (y * 4) * bs + (size_t) x * VLA_ROWS + r0;
                __riscv_vse32_v_f32m2(out + 0 * bs, sumf_0, vl);
                __riscv_vse32_v_f32m2(out + 1 * bs, sumf_1, vl);
                __riscv_vse32_v_f32m2(out + 2 * bs, sumf_2, vl);
                __riscv_vse32_v_f32m2(out + 3 * bs, sumf_3, vl);
                r0 += (int) vl;
            }
        }
    }
}

void vla_gemv_q8_0_q8_0_base(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    const int nb = n / QK8_0;
    assert(n % QK8_0 == 0 && nb > 0);
    assert(nr == 1);
    assert(nc % VLA_ROWS == 0);
    (void) bs;
    (void) nr;

    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / VLA_ROWS; x++) {
        const vla_block_q8_0x64 * b_ptr = (const vla_block_q8_0x64 *) vx + x * nb;
        for (int r0 = 0; r0 < VLA_ROWS;) {
            const size_t vl = __riscv_vsetvl_e32m2(VLA_ROWS - r0);
            vfloat32m2_t sumf = __riscv_vfmv_v_f_f32m2(0.0f, vl);
            for (int l = 0; l < nb; l++) {
                const int8_t * b_qs = b_ptr[l].qs + r0;
                vint32m2_t sumi = __riscv_vmv_v_x_i32m2(0, vl);
                for (int i = 0; i < QK8_0; i++) {
                    const vint8mf2_t b = __riscv_vle8_v_i8mf2(b_qs + i * VLA_ROWS, vl);
                    sumi = __riscv_vwadd_wv_i32m2(sumi, __riscv_vwmul_vx_i16m1(b, a_ptr[l].qs[i], vl), vl);
                }
                const vfloat32m2_t d_w = __riscv_vle32_v_f32m2(b_ptr[l].d + r0, vl);
                const float d_a = vla_fp16_to_fp32(a_ptr[l].d);
                sumf = __riscv_vfmacc_vv_f32m2(sumf, __riscv_vfcvt_f_x_v_f32m2(sumi, vl), __riscv_vfmul_vf_f32m2(d_w, d_a, vl), vl);
            }
            __riscv_vse32_v_f32m2(s + (size_t) x * VLA_ROWS + r0, sumf, vl);
            r0 += (int) vl;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Q4_0 weights x Q8_0 activations (2026-11-08). Same blocking (rules 0-2, private sums, wide slices) as the Q8_0
// blocked kernels; weights in 64-row groups with FP32 scales and the 4-bit values as signed nibbles: qs[j*64 + r] holds
// value j (low nibble) and value j + 16 (high nibble) of row r, each as q - 8 in two's complement. FP order per block
// as upstream's ggml_vec_dot_q4_0_q8_0 (cvt(sumi) * d_w, then fma with d_a) -> bit-identical to it.

int vla_q4_0_supported(int64_t rows, int64_t k) {
    return vla_q8_0_supported(rows, k);
}

void vla_repack_q4_0(vla_block_q4_0x64 * dst, const block_q4_0 * src, int64_t rows, int64_t k) {
    assert(vla_q4_0_supported(rows, k));
    const int64_t nb = k / QK4_0;
    for (int64_t g = 0; g < rows / VLA_ROWS; g++) {
        for (int64_t l = 0; l < nb; l++) {
            vla_block_q4_0x64 * out = &dst[g * nb + l];
            for (int r = 0; r < VLA_ROWS; r++) {
                const block_q4_0 * in = &src[(g * VLA_ROWS + r) * nb + l];
                out->d[r] = vla_fp16_to_fp32(in->d);
                for (int j = 0; j < QK4_0 / 2; j++) {
                    // offset 8 -> two's complement nibbles: (q - 8) & 0xF == q ^ 8
                    out->qs[j * VLA_ROWS + r] = (uint8_t) (in->qs[j] ^ 0x88);
                }
            }
        }
    }
}

// k-blocks per chunk as vla_k_chunk, for a given weight block size
static int vla_k_chunk_w(int nb, size_t w_block_bytes, size_t act_block_bytes) {
    const int kb = (int) (vla_l1_bytes / 4 / (w_block_bytes + act_block_bytes));
    return kb < 1 ? 1 : kb > nb ? nb : kb;
}

// int16 accumulation (2026-11-08, as upstream's 16x1 q4_0): nibbles split at e8, int8 x int8 -> int16 products summed
// in separate accumulators for the 16 low and the 16 high nibbles (|sum| <= 16 * 8 * 128 = 16384, exact for any int8
// activation), widened to int32 once per block. Same integer block sums -> bit-identical to the int32 version.
static int vla_q4_acc16;

void vla_q4_set_acc16(int on) {
    vla_q4_acc16 = on;
}

// ---------------------------------------------------------------------------------------------------------------
// The default kernels for both scale layouts (vla_kern.inc).

#define VLA_HALF        0
#define VLA_FN(name)    name
#define VLA_W8          vla_block_q8_0x64
#define VLA_W4          vla_block_q4_0x64
#define VLA_DW_M2(p, vl) __riscv_vle32_v_f32m2(p, vl)
#define VLA_DW_M4(p, vl) __riscv_vle32_v_f32m4(p, vl)
#define VLA_SLICES_DOT   vla_slices_dot
#include "vla_kern.inc"
#undef VLA_HALF
#undef VLA_FN
#undef VLA_W8
#undef VLA_W4
#undef VLA_DW_M2
#undef VLA_DW_M4
#undef VLA_SLICES_DOT

// FP16 scales -> FP32 in registers, exact for all 65536 FP16 values without Zvfh / Zvfhmin:
//   t = sign-extended h << 13 (one widening multiply by 2^13): bits 13-27 = exponent and mantissa where FP32 has them,
//       bits 28-31 = copies of the sign; keep bit 31 only;
//   f = t * 2^112: as FP32, t is h's value scaled by 2^-112 (an FP16 subnormal becomes an FP32 subnormal), so the
//       power-of-two multiply restores it exactly (normal results only, no rounding);
//   inf / NaN (FP16 exponent 31): exponent field 31 -> 255 by OR, payload kept.
static inline vfloat32m2_t vla_h2f_m2(const ggml_half * p, size_t vl) {
    const vint16m1_t   h = __riscv_vle16_v_i16m1((const int16_t *) p, vl);
    const vuint32m2_t  t = __riscv_vand_vx_u32m2(__riscv_vreinterpret_v_i32m2_u32m2(__riscv_vwmul_vx_i32m2(h, 8192, vl)), 0x8FFFE000u, vl);
    const vfloat32m2_t f = __riscv_vfmul_vf_f32m2(__riscv_vreinterpret_v_u32m2_f32m2(t), 0x1p112f, vl);
    const vbool16_t    m = __riscv_vmseq_vx_u32m2_b16(__riscv_vand_vx_u32m2(t, 0x0F800000u, vl), 0x0F800000u, vl);
#if defined(VLA_H2F_NO_INFNAN)  // negative control for the harness only: no inf/NaN fix
    (void) m;
    return f;
#else
    return __riscv_vreinterpret_v_u32m2_f32m2(__riscv_vor_vx_u32m2_mu(m, __riscv_vreinterpret_v_f32m2_u32m2(f), t, 0x70000000u, vl));
#endif
}

static inline vfloat32m4_t vla_h2f_m4(const ggml_half * p, size_t vl) {
    const vint16m2_t   h = __riscv_vle16_v_i16m2((const int16_t *) p, vl);
    const vuint32m4_t  t = __riscv_vand_vx_u32m4(__riscv_vreinterpret_v_i32m4_u32m4(__riscv_vwmul_vx_i32m4(h, 8192, vl)), 0x8FFFE000u, vl);
    const vfloat32m4_t f = __riscv_vfmul_vf_f32m4(__riscv_vreinterpret_v_u32m4_f32m4(t), 0x1p112f, vl);
    const vbool8_t     m = __riscv_vmseq_vx_u32m4_b8(__riscv_vand_vx_u32m4(t, 0x0F800000u, vl), 0x0F800000u, vl);
#if defined(VLA_H2F_NO_INFNAN)  // negative control for the harness only: no inf/NaN fix
    (void) m;
    return f;
#else
    return __riscv_vreinterpret_v_u32m4_f32m4(__riscv_vor_vx_u32m4_mu(m, __riscv_vreinterpret_v_f32m4_u32m4(f), t, 0x70000000u, vl));
#endif
}

void vla_fp16_to_fp32_rvv(float * dst, const ggml_half * src, size_t n) {
    for (size_t i = 0; i < n;) {
        const size_t vl = __riscv_vsetvl_e32m2(n - i);
        __riscv_vse32_v_f32m2(dst + i, vla_h2f_m2(src + i, vl), vl);
        i += vl;
    }
}

void vla_repack_q8_0_h(vla_block_q8_0x64h * dst, const block_q8_0 * src, int64_t rows, int64_t k) {
    assert(vla_q8_0_supported(rows, k));
    const int64_t nb = k / QK8_0;
    for (int64_t g = 0; g < rows / VLA_ROWS; g++) {
        for (int64_t l = 0; l < nb; l++) {
            vla_block_q8_0x64h * out = &dst[g * nb + l];
            for (int r = 0; r < VLA_ROWS; r++) {
                const block_q8_0 * in = &src[(g * VLA_ROWS + r) * nb + l];
                out->d[r] = in->d;
                for (int i = 0; i < QK8_0; i++) {
                    out->qs[i * VLA_ROWS + r] = in->qs[i];
                }
            }
        }
    }
}

void vla_repack_q4_0_h(vla_block_q4_0x64h * dst, const block_q4_0 * src, int64_t rows, int64_t k) {
    assert(vla_q4_0_supported(rows, k));
    const int64_t nb = k / QK4_0;
    for (int64_t g = 0; g < rows / VLA_ROWS; g++) {
        for (int64_t l = 0; l < nb; l++) {
            vla_block_q4_0x64h * out = &dst[g * nb + l];
            for (int r = 0; r < VLA_ROWS; r++) {
                const block_q4_0 * in = &src[(g * VLA_ROWS + r) * nb + l];
                out->d[r] = in->d;
                for (int j = 0; j < QK4_0 / 2; j++) {
                    out->qs[j * VLA_ROWS + r] = (uint8_t) (in->qs[j] ^ 0x88);
                }
            }
        }
    }
}

#define VLA_HALF        1
#define VLA_FN(name)    name##_h
#define VLA_W8          vla_block_q8_0x64h
#define VLA_W4          vla_block_q4_0x64h
#define VLA_DW_M2(p, vl) vla_h2f_m2(p, vl)
#define VLA_DW_M4(p, vl) vla_h2f_m4(p, vl)
#include "vla_kern.inc"
#undef VLA_HALF
#undef VLA_FN
#undef VLA_W8
#undef VLA_W4
#undef VLA_DW_M2
#undef VLA_DW_M4

// ---------------------------------------------------------------------------------------------------------------
// Zvqdotq with FP16 weight scales (2026-11-09, jury review: so that the Zvqdotq numbers use the default layout too).
// The dot layout of vla_repack_q8_0_dot with the file's FP16 scales; slices and gemv are vla_slices_dot and
// vla_gemv_q8_0_q8_0_dot with d_w converted in registers (vla_h2f_*), before the vqdot loop as in the FP16 m4 slices.
// Same FP operations per output -> bit-identical. The blocked gemm is vla_kern.inc's, included a third time (_hd).

void vla_repack_q8_0_dot_h(vla_block_q8_0x64h * dst, const block_q8_0 * src, int64_t rows, int64_t k) {
    assert(vla_q8_0_supported(rows, k));
    const int64_t nb = k / QK8_0;
    for (int64_t g = 0; g < rows / VLA_ROWS; g++) {
        for (int64_t l = 0; l < nb; l++) {
            vla_block_q8_0x64h * out = &dst[g * nb + l];
            for (int r = 0; r < VLA_ROWS; r++) {
                const block_q8_0 * in = &src[(g * VLA_ROWS + r) * nb + l];
                out->d[r] = in->d;
                for (int i = 0; i < QK8_0; i++) {
                    out->qs[((i / 4) * VLA_ROWS + r) * 4 + i % 4] = in->qs[i];
                }
            }
        }
    }
}

static void vla_slices_dot_h(const vla_block_q8_0x64h * b_ptr, const vla_block_q8_0x4 * a_ptr, const float (*ad)[4],
                             int l0, int l1, int nb, float * out, size_t bs, float * tmp, size_t ts) {
    for (int r0 = 0; r0 < VLA_ROWS;) {
        const size_t vl = __riscv_vsetvl_e32m2(VLA_ROWS - r0);
        vfloat32m2_t sumf_0, sumf_1, sumf_2, sumf_3;
        if (l0 == 0) {
            sumf_0 = sumf_1 = sumf_2 = sumf_3 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        } else {
            sumf_0 = __riscv_vle32_v_f32m2(tmp + 0 * ts + r0, vl);
            sumf_1 = __riscv_vle32_v_f32m2(tmp + 1 * ts + r0, vl);
            sumf_2 = __riscv_vle32_v_f32m2(tmp + 2 * ts + r0, vl);
            sumf_3 = __riscv_vle32_v_f32m2(tmp + 3 * ts + r0, vl);
        }
        for (int l = l0; l < l1; l++) {
            const int8_t *     b_qs = b_ptr[l].qs + r0 * 4;
            const int8_t *     a_qs = a_ptr[l].qs;
            const vfloat32m2_t d_w  = vla_h2f_m2(b_ptr[l].d + r0, vl);
            register vint32m2_t sumi_0 __asm__("v8")  = __riscv_vmv_v_x_i32m2(0, vl);
            register vint32m2_t sumi_1 __asm__("v10") = __riscv_vmv_v_x_i32m2(0, vl);
            register vint32m2_t sumi_2 __asm__("v12") = __riscv_vmv_v_x_i32m2(0, vl);
            register vint32m2_t sumi_3 __asm__("v14") = __riscv_vmv_v_x_i32m2(0, vl);
            for (int g = 0; g < QK8_0 / 4; g++) {
                register vint32m2_t b __asm__("v16") = __riscv_vle32_v_i32m2((const int32_t *) (b_qs + g * 4 * VLA_ROWS), vl);
                register int32_t    a0 __asm__("t0") = vla_ld32(a_qs + g * 16 + 0);
                register int32_t    a1 __asm__("t1") = vla_ld32(a_qs + g * 16 + 4);
                register int32_t    a2 __asm__("t2") = vla_ld32(a_qs + g * 16 + 8);
                register int32_t    a3 __asm__("t3") = vla_ld32(a_qs + g * 16 + 12);
                __asm__ volatile(VLA_VQDOT_VX(8, 16, 5) : "+vr"(sumi_0) : "vr"(b), "r"(a0));
                __asm__ volatile(VLA_VQDOT_VX(10, 16, 6) : "+vr"(sumi_1) : "vr"(b), "r"(a1));
                __asm__ volatile(VLA_VQDOT_VX(12, 16, 7) : "+vr"(sumi_2) : "vr"(b), "r"(a2));
                __asm__ volatile(VLA_VQDOT_VX(14, 16, 28) : "+vr"(sumi_3) : "vr"(b), "r"(a3));
            }
            const float * ad_l = ad[l];
            sumf_0 = __riscv_vfmacc_vv_f32m2(sumf_0, __riscv_vfcvt_f_x_v_f32m2(sumi_0, vl), __riscv_vfmul_vf_f32m2(d_w, ad_l[0], vl), vl);
            sumf_1 = __riscv_vfmacc_vv_f32m2(sumf_1, __riscv_vfcvt_f_x_v_f32m2(sumi_1, vl), __riscv_vfmul_vf_f32m2(d_w, ad_l[1], vl), vl);
            sumf_2 = __riscv_vfmacc_vv_f32m2(sumf_2, __riscv_vfcvt_f_x_v_f32m2(sumi_2, vl), __riscv_vfmul_vf_f32m2(d_w, ad_l[2], vl), vl);
            sumf_3 = __riscv_vfmacc_vv_f32m2(sumf_3, __riscv_vfcvt_f_x_v_f32m2(sumi_3, vl), __riscv_vfmul_vf_f32m2(d_w, ad_l[3], vl), vl);
        }
        float *      dst = l1 == nb ? out : tmp;
        const size_t ds  = l1 == nb ? bs : ts;
        __riscv_vse32_v_f32m2(dst + 0 * ds + r0, sumf_0, vl);
        __riscv_vse32_v_f32m2(dst + 1 * ds + r0, sumf_1, vl);
        __riscv_vse32_v_f32m2(dst + 2 * ds + r0, sumf_2, vl);
        __riscv_vse32_v_f32m2(dst + 3 * ds + r0, sumf_3, vl);
        r0 += (int) vl;
    }
}

void vla_gemv_q8_0_q8_0_dot_h(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    const int nb = n / QK8_0;
    assert(n % QK8_0 == 0 && nb > 0);
    assert(nr == 1);
    assert(nc % VLA_ROWS == 0);
    (void) bs;
    (void) nr;

    const int          kb    = vla_k_chunk(nb, sizeof(block_q8_0));
    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / VLA_ROWS; x++) {
        const vla_block_q8_0x64h * b_ptr = (const vla_block_q8_0x64h *) vx + x * nb;
        for (int l0 = 0; l0 < nb; l0 += kb) {
            const int l1 = l0 + kb < nb ? l0 + kb : nb;
            for (int r0 = 0; r0 < VLA_ROWS;) {
                const size_t vl  = __riscv_vsetvl_e32m4(VLA_ROWS - r0);
                float *      out = s + (size_t) x * VLA_ROWS + r0;
                vfloat32m4_t sumf = l0 == 0 ? __riscv_vfmv_v_f_f32m4(0.0f, vl) : __riscv_vle32_v_f32m4(out, vl);
                for (int l = l0; l < l1; l++) {
                    const int8_t *     b_qs = b_ptr[l].qs + r0 * 4;
                    const vfloat32m4_t d_w  = vla_h2f_m4(b_ptr[l].d + r0, vl);
                    register vint32m4_t sumi __asm__("v8") = __riscv_vmv_v_x_i32m4(0, vl);
                    for (int g = 0; g < QK8_0 / 4; g++) {
                        register vint32m4_t b __asm__("v16") = __riscv_vle32_v_i32m4((const int32_t *) (b_qs + g * 4 * VLA_ROWS), vl);
                        // block_q8_0 qs is only 2-byte aligned: two halfword loads (see vla_gemv_q8_0_q8_0_dot)
                        const uint16_t * h = __builtin_assume_aligned(a_ptr[l].qs + g * 4, 2);
                        register int32_t a0 __asm__("t0") = (int32_t) ((uint32_t) h[0] | (uint32_t) h[1] << 16);
                        __asm__ volatile(VLA_VQDOT_VX(8, 16, 5) : "+vr"(sumi) : "vr"(b), "r"(a0));
                    }
                    const float d_a = vla_fp16_to_fp32(a_ptr[l].d);
                    sumf = __riscv_vfmacc_vv_f32m4(sumf, __riscv_vfcvt_f_x_v_f32m4(sumi, vl), __riscv_vfmul_vf_f32m4(d_w, d_a, vl), vl);
                }
                __riscv_vse32_v_f32m4(out, sumf, vl);
                r0 += (int) vl;
            }
        }
    }
}

#if defined(VLA_SCRATCH_TLS)
static void * vla_scratch_hd(size_t bytes) {  // own copy, as vla_scratch_h (keeps the other kernels' code unchanged)
    static __thread void * p;
    static __thread size_t cap;
    if (bytes > cap) {
        free(p);
        p   = malloc(bytes);
        cap = bytes;
        assert(p);
    }
    return p;
}
#endif

#define VLA_HALF         1
#define VLA_DOTK         1
#define VLA_FN(name)     name##_hd
#define VLA_W8           vla_block_q8_0x64h
#define VLA_W4           vla_block_q4_0x64h
#define VLA_DW_M2(p, vl) vla_h2f_m2(p, vl)
#define VLA_DW_M4(p, vl) vla_h2f_m4(p, vl)
#define VLA_SLICES_DOT   vla_slices_dot_h
#include "vla_kern.inc"
#undef VLA_HALF
#undef VLA_DOTK
#undef VLA_FN
#undef VLA_W8
#undef VLA_W4
#undef VLA_DW_M2
#undef VLA_DW_M4
#undef VLA_SLICES_DOT
