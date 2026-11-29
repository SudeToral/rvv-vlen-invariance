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
#endif

// k-blocks per chunk: one row group's weights and one block of activations per k-block fill at
// most a quarter of L1, so every slice and token group reuses the group's lines while they are
// cached (a quarter, not half: with 2-4 ways, random page placement causes conflict misses at half,
// E7 sensitivity on 896x896)
static int vla_k_chunk(int nb, size_t act_block_bytes) {
    const int kb = (int) (vla_l1_bytes / 4 / (sizeof(vla_block_q8_0x64) + act_block_bytes));
    return kb < 1 ? 1 : kb > nb ? nb : kb;
}

// Wide slices (2026-11-08, ablation of the blocked gemm): VLEN/8 rows per slice (e32m4) instead of VLEN/16, so each
// scalar activation load and each weight load feed twice as many rows. 4 tokens x i32m4 integer sums take 16 vector
// registers, so the FP32 sums wait in a slice-local buffer between k-blocks instead of in registers. Same operations in
// the same order per output as the e32m2 slices -> bit-identical.
static void vla_slices_m4(const vla_block_q8_0x64 * b_ptr, const vla_block_q8_0x4 * a_ptr, const float (*ad)[4], int l0,
                          int l1, int nb, float * out, size_t bs, float * tmp, size_t ts) {
    float acc[4][VLA_ROWS];
    for (int r0 = 0; r0 < VLA_ROWS;) {
        const size_t vl = __riscv_vsetvl_e32m4(VLA_ROWS - r0);
        for (int t = 0; t < 4; t++) {
            const vfloat32m4_t f = l0 == 0 ? __riscv_vfmv_v_f_f32m4(0.0f, vl) : __riscv_vle32_v_f32m4(tmp + t * ts + r0, vl);
            __riscv_vse32_v_f32m4(acc[t], f, vl);
        }
        for (int l = l0; l < l1; l++) {
            const int8_t * b_qs = b_ptr[l].qs + r0;
            const int8_t * a_qs = a_ptr[l].qs;

            vint32m4_t sumi_0 = __riscv_vmv_v_x_i32m4(0, vl);
            vint32m4_t sumi_1 = __riscv_vmv_v_x_i32m4(0, vl);
            vint32m4_t sumi_2 = __riscv_vmv_v_x_i32m4(0, vl);
            vint32m4_t sumi_3 = __riscv_vmv_v_x_i32m4(0, vl);

            for (int i = 0; i < QK8_0; i++) {
                const vint16m2_t b = __riscv_vsext_vf2_i16m2(__riscv_vle8_v_i8m1(b_qs + i * VLA_ROWS, vl), vl);
                sumi_0 = __riscv_vwmacc_vx_i32m4(sumi_0, a_qs[i * 4 + 0], b, vl);
                sumi_1 = __riscv_vwmacc_vx_i32m4(sumi_1, a_qs[i * 4 + 1], b, vl);
                sumi_2 = __riscv_vwmacc_vx_i32m4(sumi_2, a_qs[i * 4 + 2], b, vl);
                sumi_3 = __riscv_vwmacc_vx_i32m4(sumi_3, a_qs[i * 4 + 3], b, vl);
            }

            const float *      ad_l = ad[l];
            const vfloat32m4_t d_w  = __riscv_vle32_v_f32m4(b_ptr[l].d + r0, vl);
#define VLA_FOLD(t, si)                                                                                          \
    __riscv_vse32_v_f32m4(acc[t],                                                                                  \
                          __riscv_vfmacc_vv_f32m4(__riscv_vle32_v_f32m4(acc[t], vl), __riscv_vfcvt_f_x_v_f32m4(si, vl), \
                                                  __riscv_vfmul_vf_f32m4(d_w, ad_l[t], vl), vl),                   \
                          vl)
            VLA_FOLD(0, sumi_0);
            VLA_FOLD(1, sumi_1);
            VLA_FOLD(2, sumi_2);
            VLA_FOLD(3, sumi_3);
#undef VLA_FOLD
        }
        float *      dst = l1 == nb ? out : tmp;
        const size_t ds  = l1 == nb ? bs : ts;
        for (int t = 0; t < 4; t++) {
            __riscv_vse32_v_f32m4(dst + t * ds + r0, __riscv_vle32_v_f32m4(acc[t], vl), vl);
        }
        r0 += (int) vl;
    }
}

// Zvqdotq (draft, not ratified; 2026-11-08): vqdot.vx vd, vs2, rs1 adds, per 32-bit element, the 4 products of
// the signed bytes of vs2's element and of rs1. GCC 14 does not know it, so it is emitted as a raw word with fixed
// registers: accumulators v8/v10/v12/v14 (e32m2) or v8 (e32m4), weights v16, activations t0-t3 (x5, x6, x7, x28).
// The surrounding intrinsics leave vtype at SEW 32 with the same vl (checked in the disassembly).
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

void vla_gemm_q8_0_q8_0_blocked(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    const int nb = n / QK8_0;
    assert(n % QK8_0 == 0 && nb > 0);
    assert(nr % 4 == 0);
    assert(nc % VLA_ROWS == 0);

    // token groups per block: the block's activations fill at most half of L2, so the weights
    // are streamed once per block instead of once per token group
    size_t ty_l2 = vla_l2_bytes / 2 / ((size_t) nb * sizeof(vla_block_q8_0x4));
    int    ty    = ty_l2 < (size_t) (nr / 4) ? (int) ty_l2 : nr / 4;
    ty = ty < 1 ? 1 : ty;
    // cost rule: blocking re-reads the weights once per token block, not blocking re-reads the
    // activations once per row group; per k-block that is one weight block (64 rows) vs ty
    // activation blocks, so block only if the token block's activations outweigh it
    if (vla_token_rule == 1 && ty < nr / 4 && (size_t) ty * sizeof(vla_block_q8_0x4) <= sizeof(vla_block_q8_0x64)) {
        ty = nr / 4;
    }
    int kb = vla_k_chunk(nb, sizeof(vla_block_q8_0x4));
    // rule 2 (2026-11-06, from the blocking sweep): if one row group's weights fit in half of the
    // L2 share, keep them there across all tokens (no k-chunks, no token blocks: no partial sums
    // go through memory). Otherwise keep the L1 k-chunk and pick the largest token block whose
    // partial sums (4 tokens x 64 rows FP32 per group), activations for one k-chunk and the
    // weight chunk fit in half of the L2 share, split into equal blocks
    if (vla_token_rule == 2) {
        const size_t half = vla_l2_bytes / 2;
        if ((size_t) nb * sizeof(vla_block_q8_0x64) <= half) {
            kb = nb;
            ty = nr / 4;
        } else {
            const size_t wchunk = (size_t) kb * sizeof(vla_block_q8_0x64);
            const size_t per_y  = 4 * VLA_ROWS * sizeof(float) + (size_t) kb * sizeof(vla_block_q8_0x4);
            int ty_max = wchunk < half ? (int) ((half - wchunk) / per_y) : 1;
            ty_max = ty_max < 1 ? 1 : ty_max;
            const int ntb = (nr / 4 + ty_max - 1) / ty_max;
            ty = (nr / 4 + ntb - 1) / ntb;
        }
    }
    if (vla_force_ty > 0) ty = vla_force_ty < nr / 4 ? vla_force_ty : nr / 4;
    if (vla_force_kb > 0) kb = vla_force_kb < nb ? vla_force_kb : nb;

    // activation scales of the current token block, converted once instead of once per row group
    // (heap, not stack: nb * 16 bytes per token group; a 64 KiB stack cap split k = 4864 into two
    // token blocks and doubled the weight traffic, JOURNAL 2026-11-02 ~11:00)
    // private partial sums (2026-11-06): between k-chunks they wait in a contiguous buffer instead of
    // s, whose token rows are bs floats apart; with bs * 4 a multiple of 2 KiB (rows = 1536: 6 KiB) all
    // token rows fall on the same few page offsets and so on a few L2 sets, and thrash (JOURNAL ~20:00)
    const int priv = vla_psum_private && kb < nb;
#if defined(VLA_SCRATCH_TLS)
    const size_t ad_bytes = (size_t) ty * nb * 4 * sizeof(float);
    char *       buf      = vla_scratch(ad_bytes + (priv ? (size_t) ty * 4 * VLA_ROWS * sizeof(float) : 0));
    float (*ad)[nb][4]    = (float (*)[nb][4]) buf;
    float * ps            = priv ? (float *) (buf + ad_bytes) : NULL;
#else
    float (*ad)[nb][4] = malloc((size_t) ty * sizeof(*ad));
    assert(ad);
    float *   ps   = priv ? malloc((size_t) ty * 4 * VLA_ROWS * sizeof(float)) : NULL;
    assert(!priv || ps);
#endif

    for (int y0 = 0; y0 < nr / 4; y0 += ty) {
        const int y1 = y0 + ty < nr / 4 ? y0 + ty : nr / 4;
        for (int y = y0; y < y1; y++) {
            const vla_block_q8_0x4 * a_ptr = (const vla_block_q8_0x4 *) vy + y * nb;
            for (int l = 0; l < nb; l++) {
                for (int t = 0; t < 4; t++) {
                    ad[y - y0][l][t] = vla_fp16_to_fp32(a_ptr[l].d[t]);
                }
            }
        }
        for (int x = 0; x < nc / VLA_ROWS; x++) {
            const vla_block_q8_0x64 * b_ptr = (const vla_block_q8_0x64 *) vx + x * nb;
            for (int l0 = 0; l0 < nb; l0 += kb) {
                const int l1 = l0 + kb < nb ? l0 + kb : nb;
                for (int y = y0; y < y1; y++) {
                    const vla_block_q8_0x4 * a_ptr = (const vla_block_q8_0x4 *) vy + y * nb;
                    if (vla_dot) {
                        vla_slices_dot(b_ptr, a_ptr, (const float (*)[4]) ad[y - y0], l0, l1, nb,
                                       s + (size_t) (y * 4) * bs + (size_t) x * VLA_ROWS, bs,
                                       priv ? ps + (size_t) ((y - y0) * 4) * VLA_ROWS : s + (size_t) (y * 4) * bs + (size_t) x * VLA_ROWS,
                                       priv ? VLA_ROWS : bs);
                        continue;
                    }
                    // wide slices only where an e32m2 slice is shorter than the row group (VLEN < 1024); at
                    // VLEN 1024 it already covers all 64 rows and the sum buffer would only add work
                    if (vla_wide && __riscv_vsetvlmax_e32m2() < VLA_ROWS) {
                        vla_slices_m4(b_ptr, a_ptr, (const float (*)[4]) ad[y - y0], l0, l1, nb,
                                      s + (size_t) (y * 4) * bs + (size_t) x * VLA_ROWS, bs,
                                      priv ? ps + (size_t) ((y - y0) * 4) * VLA_ROWS : s + (size_t) (y * 4) * bs + (size_t) x * VLA_ROWS,
                                      priv ? VLA_ROWS : bs);
                        continue;
                    }
                    for (int r0 = 0; r0 < VLA_ROWS;) {
                        const size_t vl = __riscv_vsetvl_e32m2(VLA_ROWS - r0);
                        float * out = s + (size_t) (y * 4) * bs + (size_t) x * VLA_ROWS + r0;
                        float * tmp = priv ? ps + (size_t) ((y - y0) * 4) * VLA_ROWS + r0 : out;
                        const size_t ts = priv ? VLA_ROWS : bs;

                        // partial sums of the previous k-chunks come back from the output (or ps)
                        vfloat32m2_t sumf_0, sumf_1, sumf_2, sumf_3;
                        if (l0 == 0) {
                            sumf_0 = sumf_1 = sumf_2 = sumf_3 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
                        } else {
                            sumf_0 = __riscv_vle32_v_f32m2(tmp + 0 * ts, vl);
                            sumf_1 = __riscv_vle32_v_f32m2(tmp + 1 * ts, vl);
                            sumf_2 = __riscv_vle32_v_f32m2(tmp + 2 * ts, vl);
                            sumf_3 = __riscv_vle32_v_f32m2(tmp + 3 * ts, vl);
                        }

                        for (int l = l0; l < l1; l++) {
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

                            const float *      ad_l = ad[y - y0][l];
                            const vfloat32m2_t d_w  = __riscv_vle32_v_f32m2(b_ptr[l].d + r0, vl);
                            sumf_0 = __riscv_vfmacc_vv_f32m2(sumf_0, __riscv_vfcvt_f_x_v_f32m2(sumi_0, vl), __riscv_vfmul_vf_f32m2(d_w, ad_l[0], vl), vl);
                            sumf_1 = __riscv_vfmacc_vv_f32m2(sumf_1, __riscv_vfcvt_f_x_v_f32m2(sumi_1, vl), __riscv_vfmul_vf_f32m2(d_w, ad_l[1], vl), vl);
                            sumf_2 = __riscv_vfmacc_vv_f32m2(sumf_2, __riscv_vfcvt_f_x_v_f32m2(sumi_2, vl), __riscv_vfmul_vf_f32m2(d_w, ad_l[2], vl), vl);
                            sumf_3 = __riscv_vfmacc_vv_f32m2(sumf_3, __riscv_vfcvt_f_x_v_f32m2(sumi_3, vl), __riscv_vfmul_vf_f32m2(d_w, ad_l[3], vl), vl);
                        }

                        float *      dst = l1 == nb ? out : tmp;
                        const size_t ds  = l1 == nb ? bs : ts;
                        __riscv_vse32_v_f32m2(dst + 0 * ds, sumf_0, vl);
                        __riscv_vse32_v_f32m2(dst + 1 * ds, sumf_1, vl);
                        __riscv_vse32_v_f32m2(dst + 2 * ds, sumf_2, vl);
                        __riscv_vse32_v_f32m2(dst + 3 * ds, sumf_3, vl);
                        r0 += (int) vl;
                    }
                }
            }
        }
    }
#if !defined(VLA_SCRATCH_TLS)
    free(ad);
    free(ps);
#endif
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

void vla_gemv_q8_0_q8_0_blocked(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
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
                    vint32m4_t sumi = __riscv_vmv_v_x_i32m4(0, vl);
                    for (int i = 0; i < QK8_0; i++) {
                        const vint16m2_t b = __riscv_vsext_vf2_i16m2(__riscv_vle8_v_i8m1(b_qs + i * VLA_ROWS, vl), vl);
                        sumi = __riscv_vwmacc_vx_i32m4(sumi, a_ptr[l].qs[i], b, vl);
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
                        const uint16_t * h = __builtin_assume_aligned(a_ptr[l].qs + g * 4, 2);
                        register int32_t a0 __asm__("t0") = (int32_t) ((uint32_t) h[0] | (uint32_t) h[1] << 16);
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

static void vla_q4_slices_m2(const vla_block_q4_0x64 * b_ptr, const vla_block_q8_0x4 * a_ptr, const float (*ad)[4], int l0,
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
            const int8_t * b_qs = (const int8_t *) b_ptr[l].qs + r0;
            const int8_t * a_qs = a_ptr[l].qs;
            vint32m2_t sumi_0 = __riscv_vmv_v_x_i32m2(0, vl);
            vint32m2_t sumi_1 = __riscv_vmv_v_x_i32m2(0, vl);
            vint32m2_t sumi_2 = __riscv_vmv_v_x_i32m2(0, vl);
            vint32m2_t sumi_3 = __riscv_vmv_v_x_i32m2(0, vl);
            for (int j = 0; j < QK4_0 / 2; j++) {
                const vint16m1_t x  = __riscv_vsext_vf2_i16m1(__riscv_vle8_v_i8mf2(b_qs + j * VLA_ROWS, vl), vl);
                const vint16m1_t lo = __riscv_vsra_vx_i16m1(__riscv_vsll_vx_i16m1(x, 12, vl), 12, vl);
                const vint16m1_t hi = __riscv_vsra_vx_i16m1(x, 4, vl);
                sumi_0 = __riscv_vwmacc_vx_i32m2(sumi_0, a_qs[j * 4 + 0], lo, vl);
                sumi_1 = __riscv_vwmacc_vx_i32m2(sumi_1, a_qs[j * 4 + 1], lo, vl);
                sumi_2 = __riscv_vwmacc_vx_i32m2(sumi_2, a_qs[j * 4 + 2], lo, vl);
                sumi_3 = __riscv_vwmacc_vx_i32m2(sumi_3, a_qs[j * 4 + 3], lo, vl);
                sumi_0 = __riscv_vwmacc_vx_i32m2(sumi_0, a_qs[(j + 16) * 4 + 0], hi, vl);
                sumi_1 = __riscv_vwmacc_vx_i32m2(sumi_1, a_qs[(j + 16) * 4 + 1], hi, vl);
                sumi_2 = __riscv_vwmacc_vx_i32m2(sumi_2, a_qs[(j + 16) * 4 + 2], hi, vl);
                sumi_3 = __riscv_vwmacc_vx_i32m2(sumi_3, a_qs[(j + 16) * 4 + 3], hi, vl);
            }
            const float *      ad_l = ad[l];
            const vfloat32m2_t d_w  = __riscv_vle32_v_f32m2(b_ptr[l].d + r0, vl);
            sumf_0 = __riscv_vfmacc_vf_f32m2(sumf_0, ad_l[0], __riscv_vfmul_vv_f32m2(__riscv_vfcvt_f_x_v_f32m2(sumi_0, vl), d_w, vl), vl);
            sumf_1 = __riscv_vfmacc_vf_f32m2(sumf_1, ad_l[1], __riscv_vfmul_vv_f32m2(__riscv_vfcvt_f_x_v_f32m2(sumi_1, vl), d_w, vl), vl);
            sumf_2 = __riscv_vfmacc_vf_f32m2(sumf_2, ad_l[2], __riscv_vfmul_vv_f32m2(__riscv_vfcvt_f_x_v_f32m2(sumi_2, vl), d_w, vl), vl);
            sumf_3 = __riscv_vfmacc_vf_f32m2(sumf_3, ad_l[3], __riscv_vfmul_vv_f32m2(__riscv_vfcvt_f_x_v_f32m2(sumi_3, vl), d_w, vl), vl);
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

static void vla_q4_slices_m4(const vla_block_q4_0x64 * b_ptr, const vla_block_q8_0x4 * a_ptr, const float (*ad)[4], int l0,
                             int l1, int nb, float * out, size_t bs, float * tmp, size_t ts) {
    float acc[4][VLA_ROWS];
    for (int r0 = 0; r0 < VLA_ROWS;) {
        const size_t vl = __riscv_vsetvl_e32m4(VLA_ROWS - r0);
        for (int t = 0; t < 4; t++) {
            const vfloat32m4_t f = l0 == 0 ? __riscv_vfmv_v_f_f32m4(0.0f, vl) : __riscv_vle32_v_f32m4(tmp + t * ts + r0, vl);
            __riscv_vse32_v_f32m4(acc[t], f, vl);
        }
        for (int l = l0; l < l1; l++) {
            const int8_t * b_qs = (const int8_t *) b_ptr[l].qs + r0;
            const int8_t * a_qs = a_ptr[l].qs;
            vint32m4_t sumi_0 = __riscv_vmv_v_x_i32m4(0, vl);
            vint32m4_t sumi_1 = __riscv_vmv_v_x_i32m4(0, vl);
            vint32m4_t sumi_2 = __riscv_vmv_v_x_i32m4(0, vl);
            vint32m4_t sumi_3 = __riscv_vmv_v_x_i32m4(0, vl);
            for (int j = 0; j < QK4_0 / 2; j++) {
                const vint16m2_t x  = __riscv_vsext_vf2_i16m2(__riscv_vle8_v_i8m1(b_qs + j * VLA_ROWS, vl), vl);
                const vint16m2_t lo = __riscv_vsra_vx_i16m2(__riscv_vsll_vx_i16m2(x, 12, vl), 12, vl);
                const vint16m2_t hi = __riscv_vsra_vx_i16m2(x, 4, vl);
                sumi_0 = __riscv_vwmacc_vx_i32m4(sumi_0, a_qs[j * 4 + 0], lo, vl);
                sumi_1 = __riscv_vwmacc_vx_i32m4(sumi_1, a_qs[j * 4 + 1], lo, vl);
                sumi_2 = __riscv_vwmacc_vx_i32m4(sumi_2, a_qs[j * 4 + 2], lo, vl);
                sumi_3 = __riscv_vwmacc_vx_i32m4(sumi_3, a_qs[j * 4 + 3], lo, vl);
                sumi_0 = __riscv_vwmacc_vx_i32m4(sumi_0, a_qs[(j + 16) * 4 + 0], hi, vl);
                sumi_1 = __riscv_vwmacc_vx_i32m4(sumi_1, a_qs[(j + 16) * 4 + 1], hi, vl);
                sumi_2 = __riscv_vwmacc_vx_i32m4(sumi_2, a_qs[(j + 16) * 4 + 2], hi, vl);
                sumi_3 = __riscv_vwmacc_vx_i32m4(sumi_3, a_qs[(j + 16) * 4 + 3], hi, vl);
            }
            const float *      ad_l = ad[l];
            const vfloat32m4_t d_w  = __riscv_vle32_v_f32m4(b_ptr[l].d + r0, vl);
#define VLA_Q4_FOLD(t, si)                                                                                           \
    __riscv_vse32_v_f32m4(acc[t],                                                                                    \
                          __riscv_vfmacc_vf_f32m4(__riscv_vle32_v_f32m4(acc[t], vl), ad_l[t],                        \
                                                  __riscv_vfmul_vv_f32m4(__riscv_vfcvt_f_x_v_f32m4(si, vl), d_w, vl), vl), \
                          vl)
            VLA_Q4_FOLD(0, sumi_0);
            VLA_Q4_FOLD(1, sumi_1);
            VLA_Q4_FOLD(2, sumi_2);
            VLA_Q4_FOLD(3, sumi_3);
#undef VLA_Q4_FOLD
        }
        float *      dst = l1 == nb ? out : tmp;
        const size_t ds  = l1 == nb ? bs : ts;
        for (int t = 0; t < 4; t++) {
            __riscv_vse32_v_f32m4(dst + t * ds + r0, __riscv_vle32_v_f32m4(acc[t], vl), vl);
        }
        r0 += (int) vl;
    }
}

// int16 accumulation (2026-11-08, as upstream's 16x1 q4_0): nibbles split at e8, int8 x int8 -> int16 products summed
// in separate accumulators for the 16 low and the 16 high nibbles (|sum| <= 16 * 8 * 128 = 16384, exact for any int8
// activation), widened to int32 once per block. Same integer block sums -> bit-identical to the int32 version.
static int vla_q4_acc16;

void vla_q4_set_acc16(int on) {
    vla_q4_acc16 = on;
}

static void vla_q4_slices16_m2(const vla_block_q4_0x64 * b_ptr, const vla_block_q8_0x4 * a_ptr, const float (*ad)[4],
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
            const int8_t * b_qs = (const int8_t *) b_ptr[l].qs + r0;
            const int8_t * a_qs = a_ptr[l].qs;
            vint16m1_t lo_0 = __riscv_vmv_v_x_i16m1(0, vl), hi_0 = __riscv_vmv_v_x_i16m1(0, vl);
            vint16m1_t lo_1 = __riscv_vmv_v_x_i16m1(0, vl), hi_1 = __riscv_vmv_v_x_i16m1(0, vl);
            vint16m1_t lo_2 = __riscv_vmv_v_x_i16m1(0, vl), hi_2 = __riscv_vmv_v_x_i16m1(0, vl);
            vint16m1_t lo_3 = __riscv_vmv_v_x_i16m1(0, vl), hi_3 = __riscv_vmv_v_x_i16m1(0, vl);
            for (int j = 0; j < QK4_0 / 2; j++) {
                const vint8mf2_t x  = __riscv_vle8_v_i8mf2(b_qs + j * VLA_ROWS, vl);
                const vint8mf2_t wl = __riscv_vsra_vx_i8mf2(__riscv_vsll_vx_i8mf2(x, 4, vl), 4, vl);
                const vint8mf2_t wh = __riscv_vsra_vx_i8mf2(x, 4, vl);
                lo_0 = __riscv_vwmacc_vx_i16m1(lo_0, a_qs[j * 4 + 0], wl, vl);
                lo_1 = __riscv_vwmacc_vx_i16m1(lo_1, a_qs[j * 4 + 1], wl, vl);
                lo_2 = __riscv_vwmacc_vx_i16m1(lo_2, a_qs[j * 4 + 2], wl, vl);
                lo_3 = __riscv_vwmacc_vx_i16m1(lo_3, a_qs[j * 4 + 3], wl, vl);
                hi_0 = __riscv_vwmacc_vx_i16m1(hi_0, a_qs[(j + 16) * 4 + 0], wh, vl);
                hi_1 = __riscv_vwmacc_vx_i16m1(hi_1, a_qs[(j + 16) * 4 + 1], wh, vl);
                hi_2 = __riscv_vwmacc_vx_i16m1(hi_2, a_qs[(j + 16) * 4 + 2], wh, vl);
                hi_3 = __riscv_vwmacc_vx_i16m1(hi_3, a_qs[(j + 16) * 4 + 3], wh, vl);
            }
            const float *      ad_l = ad[l];
            const vfloat32m2_t d_w  = __riscv_vle32_v_f32m2(b_ptr[l].d + r0, vl);
            sumf_0 = __riscv_vfmacc_vf_f32m2(sumf_0, ad_l[0], __riscv_vfmul_vv_f32m2(__riscv_vfcvt_f_x_v_f32m2(__riscv_vwadd_vv_i32m2(lo_0, hi_0, vl), vl), d_w, vl), vl);
            sumf_1 = __riscv_vfmacc_vf_f32m2(sumf_1, ad_l[1], __riscv_vfmul_vv_f32m2(__riscv_vfcvt_f_x_v_f32m2(__riscv_vwadd_vv_i32m2(lo_1, hi_1, vl), vl), d_w, vl), vl);
            sumf_2 = __riscv_vfmacc_vf_f32m2(sumf_2, ad_l[2], __riscv_vfmul_vv_f32m2(__riscv_vfcvt_f_x_v_f32m2(__riscv_vwadd_vv_i32m2(lo_2, hi_2, vl), vl), d_w, vl), vl);
            sumf_3 = __riscv_vfmacc_vf_f32m2(sumf_3, ad_l[3], __riscv_vfmul_vv_f32m2(__riscv_vfcvt_f_x_v_f32m2(__riscv_vwadd_vv_i32m2(lo_3, hi_3, vl), vl), d_w, vl), vl);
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

static void vla_q4_slices16_m4(const vla_block_q4_0x64 * b_ptr, const vla_block_q8_0x4 * a_ptr, const float (*ad)[4],
                               int l0, int l1, int nb, float * out, size_t bs, float * tmp, size_t ts) {
    float acc[4][VLA_ROWS];
    for (int r0 = 0; r0 < VLA_ROWS;) {
        const size_t vl = __riscv_vsetvl_e32m4(VLA_ROWS - r0);
        for (int t = 0; t < 4; t++) {
            const vfloat32m4_t f = l0 == 0 ? __riscv_vfmv_v_f_f32m4(0.0f, vl) : __riscv_vle32_v_f32m4(tmp + t * ts + r0, vl);
            __riscv_vse32_v_f32m4(acc[t], f, vl);
        }
        for (int l = l0; l < l1; l++) {
            const int8_t * b_qs = (const int8_t *) b_ptr[l].qs + r0;
            const int8_t * a_qs = a_ptr[l].qs;
            vint16m2_t lo_0 = __riscv_vmv_v_x_i16m2(0, vl), hi_0 = __riscv_vmv_v_x_i16m2(0, vl);
            vint16m2_t lo_1 = __riscv_vmv_v_x_i16m2(0, vl), hi_1 = __riscv_vmv_v_x_i16m2(0, vl);
            vint16m2_t lo_2 = __riscv_vmv_v_x_i16m2(0, vl), hi_2 = __riscv_vmv_v_x_i16m2(0, vl);
            vint16m2_t lo_3 = __riscv_vmv_v_x_i16m2(0, vl), hi_3 = __riscv_vmv_v_x_i16m2(0, vl);
            for (int j = 0; j < QK4_0 / 2; j++) {
                const vint8m1_t x  = __riscv_vle8_v_i8m1(b_qs + j * VLA_ROWS, vl);
                const vint8m1_t wl = __riscv_vsra_vx_i8m1(__riscv_vsll_vx_i8m1(x, 4, vl), 4, vl);
                const vint8m1_t wh = __riscv_vsra_vx_i8m1(x, 4, vl);
                lo_0 = __riscv_vwmacc_vx_i16m2(lo_0, a_qs[j * 4 + 0], wl, vl);
                lo_1 = __riscv_vwmacc_vx_i16m2(lo_1, a_qs[j * 4 + 1], wl, vl);
                lo_2 = __riscv_vwmacc_vx_i16m2(lo_2, a_qs[j * 4 + 2], wl, vl);
                lo_3 = __riscv_vwmacc_vx_i16m2(lo_3, a_qs[j * 4 + 3], wl, vl);
                hi_0 = __riscv_vwmacc_vx_i16m2(hi_0, a_qs[(j + 16) * 4 + 0], wh, vl);
                hi_1 = __riscv_vwmacc_vx_i16m2(hi_1, a_qs[(j + 16) * 4 + 1], wh, vl);
                hi_2 = __riscv_vwmacc_vx_i16m2(hi_2, a_qs[(j + 16) * 4 + 2], wh, vl);
                hi_3 = __riscv_vwmacc_vx_i16m2(hi_3, a_qs[(j + 16) * 4 + 3], wh, vl);
            }
            const float *      ad_l = ad[l];
            const vfloat32m4_t d_w  = __riscv_vle32_v_f32m4(b_ptr[l].d + r0, vl);
#define VLA_Q4_FOLD16(t, lo, hi)                                                                                     \
    __riscv_vse32_v_f32m4(acc[t],                                                                                    \
                          __riscv_vfmacc_vf_f32m4(__riscv_vle32_v_f32m4(acc[t], vl), ad_l[t],                        \
                                                  __riscv_vfmul_vv_f32m4(__riscv_vfcvt_f_x_v_f32m4(                 \
                                                      __riscv_vwadd_vv_i32m4(lo, hi, vl), vl), d_w, vl), vl),        \
                          vl)
            VLA_Q4_FOLD16(0, lo_0, hi_0);
            VLA_Q4_FOLD16(1, lo_1, hi_1);
            VLA_Q4_FOLD16(2, lo_2, hi_2);
            VLA_Q4_FOLD16(3, lo_3, hi_3);
#undef VLA_Q4_FOLD16
        }
        float *      dst = l1 == nb ? out : tmp;
        const size_t ds  = l1 == nb ? bs : ts;
        for (int t = 0; t < 4; t++) {
            __riscv_vse32_v_f32m4(dst + t * ds + r0, __riscv_vle32_v_f32m4(acc[t], vl), vl);
        }
        r0 += (int) vl;
    }
}

void vla_gemm_q4_0_q8_0_blocked(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    const int nb = n / QK8_0;
    assert(n % QK8_0 == 0 && nb > 0);
    assert(nr % 4 == 0);
    assert(nc % VLA_ROWS == 0);
    const size_t wblk = sizeof(vla_block_q4_0x64), ablk = sizeof(vla_block_q8_0x4);

    // token block and k-chunk: the same rules as vla_gemm_q8_0_q8_0_blocked, with the Q4_0 weight block size
    size_t ty_l2 = vla_l2_bytes / 2 / ((size_t) nb * ablk);
    int    ty    = ty_l2 < (size_t) (nr / 4) ? (int) ty_l2 : nr / 4;
    ty = ty < 1 ? 1 : ty;
    if (vla_token_rule == 1 && ty < nr / 4 && (size_t) ty * ablk <= wblk) {
        ty = nr / 4;
    }
    int kb = vla_k_chunk_w(nb, wblk, ablk);
    if (vla_token_rule == 2) {
        const size_t half = vla_l2_bytes / 2;
        if ((size_t) nb * wblk <= half) {
            kb = nb;
            ty = nr / 4;
        } else {
            const size_t wchunk = (size_t) kb * wblk;
            const size_t per_y  = 4 * VLA_ROWS * sizeof(float) + (size_t) kb * ablk;
            int ty_max = wchunk < half ? (int) ((half - wchunk) / per_y) : 1;
            ty_max = ty_max < 1 ? 1 : ty_max;
            const int ntb = (nr / 4 + ty_max - 1) / ty_max;
            ty = (nr / 4 + ntb - 1) / ntb;
        }
    }
    if (vla_force_ty > 0) ty = vla_force_ty < nr / 4 ? vla_force_ty : nr / 4;
    if (vla_force_kb > 0) kb = vla_force_kb < nb ? vla_force_kb : nb;

    const int priv = vla_psum_private && kb < nb;
#if defined(VLA_SCRATCH_TLS)
    const size_t ad_bytes = (size_t) ty * nb * 4 * sizeof(float);
    char *       buf      = vla_scratch(ad_bytes + (priv ? (size_t) ty * 4 * VLA_ROWS * sizeof(float) : 0));
    float (*ad)[nb][4]    = (float (*)[nb][4]) buf;
    float * ps            = priv ? (float *) (buf + ad_bytes) : NULL;
#else
    float (*ad)[nb][4] = malloc((size_t) ty * sizeof(*ad));
    assert(ad);
    float * ps = priv ? malloc((size_t) ty * 4 * VLA_ROWS * sizeof(float)) : NULL;
    assert(!priv || ps);
#endif
    const int wide = vla_wide && __riscv_vsetvlmax_e32m2() < VLA_ROWS;

    for (int y0 = 0; y0 < nr / 4; y0 += ty) {
        const int y1 = y0 + ty < nr / 4 ? y0 + ty : nr / 4;
        for (int y = y0; y < y1; y++) {
            const vla_block_q8_0x4 * a_ptr = (const vla_block_q8_0x4 *) vy + y * nb;
            for (int l = 0; l < nb; l++) {
                for (int t = 0; t < 4; t++) {
                    ad[y - y0][l][t] = vla_fp16_to_fp32(a_ptr[l].d[t]);
                }
            }
        }
        for (int x = 0; x < nc / VLA_ROWS; x++) {
            const vla_block_q4_0x64 * b_ptr = (const vla_block_q4_0x64 *) vx + x * nb;
            for (int l0 = 0; l0 < nb; l0 += kb) {
                const int l1 = l0 + kb < nb ? l0 + kb : nb;
                for (int y = y0; y < y1; y++) {
                    const vla_block_q8_0x4 * a_ptr = (const vla_block_q8_0x4 *) vy + y * nb;
                    float * out = s + (size_t) (y * 4) * bs + (size_t) x * VLA_ROWS;
                    float * tmp = priv ? ps + (size_t) ((y - y0) * 4) * VLA_ROWS : out;
                    (vla_q4_acc16 ? (wide ? vla_q4_slices16_m4 : vla_q4_slices16_m2)
                                  : (wide ? vla_q4_slices_m4 : vla_q4_slices_m2))(b_ptr, a_ptr, (const float (*)[4]) ad[y - y0], l0, l1, nb,
                                                                  out, bs, tmp, priv ? VLA_ROWS : bs);
                }
            }
        }
    }
#if !defined(VLA_SCRATCH_TLS)
    free(ad);
    free(ps);
#endif
}

void vla_gemv_q4_0_q8_0_blocked(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    const int nb = n / QK8_0;
    assert(n % QK8_0 == 0 && nb > 0);
    assert(nr == 1);
    assert(nc % VLA_ROWS == 0);
    (void) bs;
    (void) nr;

    const int          kb    = vla_k_chunk_w(nb, sizeof(vla_block_q4_0x64), sizeof(block_q8_0));
    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / VLA_ROWS; x++) {
        const vla_block_q4_0x64 * b_ptr = (const vla_block_q4_0x64 *) vx + x * nb;
        for (int l0 = 0; l0 < nb; l0 += kb) {
            const int l1 = l0 + kb < nb ? l0 + kb : nb;
            for (int r0 = 0; r0 < VLA_ROWS;) {
                const size_t vl  = __riscv_vsetvl_e32m4(VLA_ROWS - r0);
                float *      out = s + (size_t) x * VLA_ROWS + r0;
                vfloat32m4_t sumf = l0 == 0 ? __riscv_vfmv_v_f_f32m4(0.0f, vl) : __riscv_vle32_v_f32m4(out, vl);
                for (int l = l0; l < l1; l++) {
                    const int8_t * b_qs = (const int8_t *) b_ptr[l].qs + r0;
                    vint32m4_t     sumi;
                    if (vla_q4_acc16) {
                        vint16m2_t lo = __riscv_vmv_v_x_i16m2(0, vl), hi = __riscv_vmv_v_x_i16m2(0, vl);
                        for (int j = 0; j < QK4_0 / 2; j++) {
                            const vint8m1_t x = __riscv_vle8_v_i8m1(b_qs + j * VLA_ROWS, vl);
                            lo = __riscv_vwmacc_vx_i16m2(lo, a_ptr[l].qs[j], __riscv_vsra_vx_i8m1(__riscv_vsll_vx_i8m1(x, 4, vl), 4, vl), vl);
                            hi = __riscv_vwmacc_vx_i16m2(hi, a_ptr[l].qs[j + 16], __riscv_vsra_vx_i8m1(x, 4, vl), vl);
                        }
                        sumi = __riscv_vwadd_vv_i32m4(lo, hi, vl);
                    } else {
                        sumi = __riscv_vmv_v_x_i32m4(0, vl);
                        for (int j = 0; j < QK4_0 / 2; j++) {
                            const vint16m2_t x  = __riscv_vsext_vf2_i16m2(__riscv_vle8_v_i8m1(b_qs + j * VLA_ROWS, vl), vl);
                            const vint16m2_t lo = __riscv_vsra_vx_i16m2(__riscv_vsll_vx_i16m2(x, 12, vl), 12, vl);
                            const vint16m2_t hi = __riscv_vsra_vx_i16m2(x, 4, vl);
                            sumi = __riscv_vwmacc_vx_i32m4(sumi, a_ptr[l].qs[j], lo, vl);
                            sumi = __riscv_vwmacc_vx_i32m4(sumi, a_ptr[l].qs[j + 16], hi, vl);
                        }
                    }
                    const vfloat32m4_t d_w = __riscv_vle32_v_f32m4(b_ptr[l].d + r0, vl);
                    const float        d_a = vla_fp16_to_fp32(a_ptr[l].d);
                    sumf = __riscv_vfmacc_vf_f32m4(sumf, d_a, __riscv_vfmul_vv_f32m4(__riscv_vfcvt_f_x_v_f32m4(sumi, vl), d_w, vl), vl);
                }
                __riscv_vse32_v_f32m4(out, sumf, vl);
                r0 += (int) vl;
            }
        }
    }
}
