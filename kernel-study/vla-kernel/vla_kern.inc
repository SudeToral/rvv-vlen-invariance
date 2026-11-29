// Default kernels (blocked Q8_0 gemm with wide slices, blocked gemv, Q4_0 gemm/gemv), written once for both weight-scale
// layouts and included twice by vla_q8.c (2026-11-08, FP16-scale variant):
//   VLA_HALF 0: FP32 scales (vla_block_q8_0x64, vla_block_q4_0x64), the original names
//   VLA_HALF 1: FP16 scales as in the GGUF file (vla_block_q8_0x64h, vla_block_q4_0x64h), names with suffix _h
// The only difference is how a slice's weight scales reach FP32 registers (VLA_DW_M2 / VLA_DW_M4) and the block size
// used by the blocking rules. Not a standalone file.
// VLA_DOTK 1 (2026-11-09, third include, suffix _hd): only the Q8_0 blocked gemm, always with the Zvqdotq slices
// VLA_SLICES_DOT (FP16-scale Zvqdotq ablation); the first two includes leave VLA_DOTK undefined (= 0).

// Wide slices (2026-11-08, ablation of the blocked gemm): VLEN/8 rows per slice (e32m4) instead of VLEN/16, so each
// scalar activation load and each weight load feed twice as many rows. 4 tokens x i32m4 integer sums take 16 vector
// registers, so the FP32 sums wait in a slice-local buffer between k-blocks instead of in registers. Same operations in
// the same order per output as the e32m2 slices -> bit-identical.
#if !VLA_DOTK
static void VLA_FN(vla_slices_m4)(const VLA_W8 * b_ptr, const vla_block_q8_0x4 * a_ptr, const float (*ad)[4], int l0,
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

#if VLA_HALF
            // FP16 scales: converted before the products, while the integer sums hold no data yet (after them,
            // the conversion temporaries made GCC spill one register group per k-block)
            const vfloat32m4_t d_w  = VLA_DW_M4(b_ptr[l].d + r0, vl);
#endif
            for (int i = 0; i < QK8_0; i++) {
                const vint16m2_t b = __riscv_vsext_vf2_i16m2(__riscv_vle8_v_i8m1(b_qs + i * VLA_ROWS, vl), vl);
                sumi_0 = __riscv_vwmacc_vx_i32m4(sumi_0, a_qs[i * 4 + 0], b, vl);
                sumi_1 = __riscv_vwmacc_vx_i32m4(sumi_1, a_qs[i * 4 + 1], b, vl);
                sumi_2 = __riscv_vwmacc_vx_i32m4(sumi_2, a_qs[i * 4 + 2], b, vl);
                sumi_3 = __riscv_vwmacc_vx_i32m4(sumi_3, a_qs[i * 4 + 3], b, vl);
            }

            const float *      ad_l = ad[l];
#if !VLA_HALF
            const vfloat32m4_t d_w  = VLA_DW_M4(b_ptr[l].d + r0, vl);
#endif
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
#endif  // !VLA_DOTK

void VLA_FN(vla_gemm_q8_0_q8_0_blocked)(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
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
    if (vla_token_rule == 1 && ty < nr / 4 && (size_t) ty * sizeof(vla_block_q8_0x4) <= sizeof(VLA_W8)) {
        ty = nr / 4;
    }
    int kb = vla_k_chunk_w(nb, sizeof(VLA_W8), sizeof(vla_block_q8_0x4));
    // rule 2 (2026-11-06, from the blocking sweep): if one row group's weights fit in half of the
    // L2 share, keep them there across all tokens (no k-chunks, no token blocks: no partial sums
    // go through memory). Otherwise keep the L1 k-chunk and pick the largest token block whose
    // partial sums (4 tokens x 64 rows FP32 per group), activations for one k-chunk and the
    // weight chunk fit in half of the L2 share, split into equal blocks
    if (vla_token_rule == 2) {
        const size_t half = vla_l2_bytes / 2;
        if ((size_t) nb * sizeof(VLA_W8) <= half) {
            kb = nb;
            ty = nr / 4;
        } else {
            const size_t wchunk = (size_t) kb * sizeof(VLA_W8);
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
    char *       buf      = VLA_FN(vla_scratch)(ad_bytes + (priv ? (size_t) ty * 4 * VLA_ROWS * sizeof(float) : 0));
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
            const VLA_W8 * b_ptr = (const VLA_W8 *) vx + x * nb;
            for (int l0 = 0; l0 < nb; l0 += kb) {
                const int l1 = l0 + kb < nb ? l0 + kb : nb;
                for (int y = y0; y < y1; y++) {
                    const vla_block_q8_0x4 * a_ptr = (const vla_block_q8_0x4 *) vy + y * nb;
#if !VLA_HALF || VLA_DOTK
                    if (vla_dot) {
                        VLA_SLICES_DOT(b_ptr, a_ptr, (const float (*)[4]) ad[y - y0], l0, l1, nb,
                                       s + (size_t) (y * 4) * bs + (size_t) x * VLA_ROWS, bs,
                                       priv ? ps + (size_t) ((y - y0) * 4) * VLA_ROWS : s + (size_t) (y * 4) * bs + (size_t) x * VLA_ROWS,
                                       priv ? VLA_ROWS : bs);
                        continue;
                    }
#endif
#if !VLA_DOTK
                    // wide slices only where an e32m2 slice is shorter than the row group (VLEN < 1024); at
                    // VLEN 1024 it already covers all 64 rows and the sum buffer would only add work
                    if (vla_wide && __riscv_vsetvlmax_e32m2() < VLA_ROWS) {
                        VLA_FN(vla_slices_m4)(b_ptr, a_ptr, (const float (*)[4]) ad[y - y0], l0, l1, nb,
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
                            const vfloat32m2_t d_w  = VLA_DW_M2(b_ptr[l].d + r0, vl);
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
#endif  // !VLA_DOTK
                }
            }
        }
    }
#if !defined(VLA_SCRATCH_TLS)
    free(ad);
    free(ps);
#endif
}

#if !VLA_DOTK
void VLA_FN(vla_gemv_q8_0_q8_0_blocked)(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    const int nb = n / QK8_0;
    assert(n % QK8_0 == 0 && nb > 0);
    assert(nr == 1);
    assert(nc % VLA_ROWS == 0);
    (void) bs;
    (void) nr;

    const int          kb    = vla_k_chunk_w(nb, sizeof(VLA_W8), sizeof(block_q8_0));
    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / VLA_ROWS; x++) {
        const VLA_W8 * b_ptr = (const VLA_W8 *) vx + x * nb;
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
                    const vfloat32m4_t d_w = VLA_DW_M4(b_ptr[l].d + r0, vl);
                    const float d_a = vla_fp16_to_fp32(a_ptr[l].d);
                    sumf = __riscv_vfmacc_vv_f32m4(sumf, __riscv_vfcvt_f_x_v_f32m4(sumi, vl), __riscv_vfmul_vf_f32m4(d_w, d_a, vl), vl);
                }
                __riscv_vse32_v_f32m4(out, sumf, vl);
                r0 += (int) vl;
            }
        }
    }
}

static void VLA_FN(vla_q4_slices_m2)(const VLA_W4 * b_ptr, const vla_block_q8_0x4 * a_ptr, const float (*ad)[4], int l0,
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
            const vfloat32m2_t d_w  = VLA_DW_M2(b_ptr[l].d + r0, vl);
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

static void VLA_FN(vla_q4_slices_m4)(const VLA_W4 * b_ptr, const vla_block_q8_0x4 * a_ptr, const float (*ad)[4], int l0,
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
#if VLA_HALF
            // FP16 scales: converted before the products, while the integer sums hold no data yet (after them,
            // the conversion temporaries made GCC spill one register group per k-block)
            const vfloat32m4_t d_w  = VLA_DW_M4(b_ptr[l].d + r0, vl);
#endif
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
#if !VLA_HALF
            const vfloat32m4_t d_w  = VLA_DW_M4(b_ptr[l].d + r0, vl);
#endif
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

static void VLA_FN(vla_q4_slices16_m2)(const VLA_W4 * b_ptr, const vla_block_q8_0x4 * a_ptr, const float (*ad)[4],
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
            const vfloat32m2_t d_w  = VLA_DW_M2(b_ptr[l].d + r0, vl);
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

static void VLA_FN(vla_q4_slices16_m4)(const VLA_W4 * b_ptr, const vla_block_q8_0x4 * a_ptr, const float (*ad)[4],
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
#if VLA_HALF
            // FP16 scales: converted before the products, while the integer sums hold no data yet (after them,
            // the conversion temporaries made GCC spill one register group per k-block)
            const vfloat32m4_t d_w  = VLA_DW_M4(b_ptr[l].d + r0, vl);
#endif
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
#if !VLA_HALF
            const vfloat32m4_t d_w  = VLA_DW_M4(b_ptr[l].d + r0, vl);
#endif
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

void VLA_FN(vla_gemm_q4_0_q8_0_blocked)(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    const int nb = n / QK8_0;
    assert(n % QK8_0 == 0 && nb > 0);
    assert(nr % 4 == 0);
    assert(nc % VLA_ROWS == 0);
    const size_t wblk = sizeof(VLA_W4), ablk = sizeof(vla_block_q8_0x4);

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
    char *       buf      = VLA_FN(vla_scratch)(ad_bytes + (priv ? (size_t) ty * 4 * VLA_ROWS * sizeof(float) : 0));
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
            const VLA_W4 * b_ptr = (const VLA_W4 *) vx + x * nb;
            for (int l0 = 0; l0 < nb; l0 += kb) {
                const int l1 = l0 + kb < nb ? l0 + kb : nb;
                for (int y = y0; y < y1; y++) {
                    const vla_block_q8_0x4 * a_ptr = (const vla_block_q8_0x4 *) vy + y * nb;
                    float * out = s + (size_t) (y * 4) * bs + (size_t) x * VLA_ROWS;
                    float * tmp = priv ? ps + (size_t) ((y - y0) * 4) * VLA_ROWS : out;
                    (vla_q4_acc16 ? (wide ? VLA_FN(vla_q4_slices16_m4) : VLA_FN(vla_q4_slices16_m2))
                                  : (wide ? VLA_FN(vla_q4_slices_m4) : VLA_FN(vla_q4_slices_m2)))(b_ptr, a_ptr, (const float (*)[4]) ad[y - y0], l0, l1, nb,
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

void VLA_FN(vla_gemv_q4_0_q8_0_blocked)(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc) {
    const int nb = n / QK8_0;
    assert(n % QK8_0 == 0 && nb > 0);
    assert(nr == 1);
    assert(nc % VLA_ROWS == 0);
    (void) bs;
    (void) nr;

    const int          kb    = vla_k_chunk_w(nb, sizeof(VLA_W4), sizeof(block_q8_0));
    const block_q8_0 * a_ptr = (const block_q8_0 *) vy;
    for (int x = 0; x < nc / VLA_ROWS; x++) {
        const VLA_W4 * b_ptr = (const VLA_W4 *) vx + x * nb;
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
                    const vfloat32m4_t d_w = VLA_DW_M4(b_ptr[l].d + r0, vl);
                    const float        d_a = vla_fp16_to_fp32(a_ptr[l].d);
                    sumf = __riscv_vfmacc_vf_f32m4(sumf, d_a, __riscv_vfmul_vv_f32m4(__riscv_vfcvt_f_x_v_f32m4(sumi, vl), d_w, vl), vl);
                }
                __riscv_vse32_v_f32m4(out, sumf, vl);
                r0 += (int) vl;
            }
        }
    }
}

#endif  // !VLA_DOTK