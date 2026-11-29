// VLEN-agnostic register-tiled Q8_0 x Q8_0 matmul for RVV 1.0, no Zvfh/Zfh needed.
// Design: kernel-study/docs/vla-tiled-kernel/hypothesis-card.md
//
// Weights are repacked once into groups of VLA_ROWS rows. For each 32-value block the
// group stores 64 FP32 scales and the quants interleaved by row: qs[i*64 + r] is value i
// of row r. The kernel walks a group in slices of VLEN/16 rows; every slice is one
// unit-stride vector load per value position.
#pragma once

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define GGML_COMMON_DECL_C
#include "ggml-common.h"

#define VLA_ROWS 64

typedef struct {
    float  d[VLA_ROWS];
    int8_t qs[QK8_0 * VLA_ROWS];
} vla_block_q8_0x64;

// Same layout as llama.cpp's block_q8_0x4 (repack.h): 4 tokens, value i of token t at qs[i*4 + t].
typedef struct {
    ggml_half d[4];
    int8_t    qs[QK8_0 * 4];
} vla_block_q8_0x4;

// Exact FP16 -> FP32 in integer arithmetic (no Zfh).
static inline float vla_fp16_to_fp32(ggml_half h) {
    const uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    const uint32_t exp  = (h >> 10) & 0x1f;
    uint32_t       man  = h & 0x3ff;
    uint32_t       bits;
    if (exp == 0x1f) {
        bits = sign | 0x7f800000u | (man << 13);
    } else if (exp != 0) {
        bits = sign | ((exp + 112) << 23) | (man << 13);
    } else if (man == 0) {
        bits = sign;
    } else {
        // subnormal: normalize so the leading one reaches bit 10
        int shift = -1;
        do {
            man <<= 1;
            shift++;
        } while (!(man & 0x400));
        bits = sign | ((uint32_t)(112 - shift) << 23) | ((man & 0x3ff) << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

// 1 if a weight matrix of rows x k can use this kernel.
int vla_q8_0_supported(int64_t rows, int64_t k);

// src: rows x (k/32) block_q8_0, row-major. dst: (rows/64) x (k/32) groups.
void vla_repack_q8_0(vla_block_q8_0x64 * dst, const block_q8_0 * src, int64_t rows, int64_t k);

// Same argument convention as ggml_gemm_q8_0_16x1_q8_0: n = k, s[token * bs + row],
// vx = repacked weights, vy = nr/4 groups of k/32 vla_block_q8_0x4, nr % 4 == 0,
// nc = rows, nc % 64 == 0.
void vla_gemm_q8_0_q8_0(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);

// One token: vy = k/32 block_q8_0, s[row]. Walks slices of VLEN/8 rows (LMUL 4).
void vla_gemv_q8_0_q8_0(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);

// Cache-blocked versions (idea B), bit-identical results. gemm walks blocks of tokens whose
// activations fill at most half of L2, and both walk k in chunks so one row group's weights stay
// in L1 across all slices (and token groups); k-chunks use a quarter of L1. Partial sums wait
// in s between chunks.
// Sizes come from vla_q8_set_cache (default 32 KiB L1, 512 KiB L2 per thread).
void vla_q8_set_cache(size_t l1_bytes, size_t l2_bytes);
// Token-blocking rule of the blocked gemm: 1 (default) = block only when it moves fewer bytes than
// re-reading activations per row group (cost rule); 0 = always block by the L2 rule (E7b, ablation).
void vla_q8_set_token_rule(int rule);
// 2 = sharing-aware rule (2026-11-06): no k-chunks or token blocks when one row group fits in L2/2;
// else L1 k-chunks and equal token blocks whose partial sums + chunk data fit in L2/2. The L2 size
// given to vla_q8_set_cache is the per-thread share of a shared L2.
// 1 = the blocked gemm keeps partial sums between k-chunks in a private contiguous buffer and writes s
// once (avoids L2 set conflicts of s's token rows when rows * 4 B is a multiple of 2 KiB); 0 = in s.
void vla_q8_set_psum_private(int on);
// Blocking sweep only: force the gemm's token block (4-token groups) and k-chunk (blocks); 0 = rule.
// 1: blocked gemm with VLEN/8-row slices (e32m4, sums in a slice buffer) instead of VLEN/16 (ablation, 2026-11-08).
void vla_q8_set_wide(int on);
// Zvqdotq kernels (draft extension, 2026-11-08): weights from vla_repack_q8_0_dot; vla_q8_set_dot(1) makes the
// blocked gemm use vqdot with activations in llama.cpp's 4x4 layout; vla_gemv_q8_0_q8_0_dot = blocked gemv with vqdot.
void vla_q8_set_dot(int on);
void vla_repack_q8_0_dot(vla_block_q8_0x64 * dst, const block_q8_0 * src, int64_t rows, int64_t k);
void vla_gemv_q8_0_q8_0_dot(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void vla_q8_force_blocking(int ty, int kb);
void vla_gemm_q8_0_q8_0_blocked(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void vla_gemv_q8_0_q8_0_blocked(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
// Slice-outer gemm: one VLEN/16-row slice over all tokens and the full k, partial sums in registers
// (small weight working set per thread, for small k); bit-identical to vla_gemm_q8_0_q8_0.
void vla_gemm_q8_0_q8_0_sliceouter(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
// Blocked gemv with two products summed in int16 (decode datapath, R2). PRECONDITION: activation
// quants in [-127, 127], as llama.cpp's quantizers produce; then bit-identical to the blocked gemv.
void vla_gemv_q8_0_q8_0_pair(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);

// Same contract; slices of VLEN/16 rows (LMUL 2), the E6 gemv, kept for ablation.
void vla_gemv_q8_0_q8_0_m2(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);

// Same contract; the E4 inner loop (vwmul + vwadd.wv per product), kept for ablation.
void vla_gemm_q8_0_q8_0_base(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void vla_gemv_q8_0_q8_0_base(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);

// Q4_0 weights x Q8_0 activations (2026-11-08): 64-row groups, FP32 scales, signed nibbles (qs[j*64 + r]: value j in the
// low nibble, value j + 16 in the high nibble of row r). Same blocking and switches as the Q8_0 blocked kernels;
// bit-identical to ggml_vec_dot_q4_0_q8_0 (its FP order: cvt(sumi) * d_w, then fma with d_a).
typedef struct {
    float   d[VLA_ROWS];
    uint8_t qs[QK4_0 / 2 * VLA_ROWS];
} vla_block_q4_0x64;

int  vla_q4_0_supported(int64_t rows, int64_t k);
void vla_repack_q4_0(vla_block_q4_0x64 * dst, const block_q4_0 * src, int64_t rows, int64_t k);
void vla_gemm_q4_0_q8_0_blocked(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void vla_gemv_q4_0_q8_0_blocked(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
// 1: int16 accumulation (nibbles split at e8, separate low / high int16 sums, as upstream's 16x1), bit-identical
void vla_q4_set_acc16(int on);

// FP16-scale layouts (2026-11-08): the same 64-row groups with the block scales kept as FP16, as in the GGUF file
// (34 / 18 B per 32 values instead of 36 / 20). The kernels convert a slice's scales to FP32 in registers with RVV 1.0
// integer ops and one exact FP32 multiply (no Zvfh / Zvfhmin), so their outputs are bit-identical to the FP32-scale
// kernels. Same contracts and switches as the kernels without _h (no Zvqdotq variant).
typedef struct {
    ggml_half d[VLA_ROWS];
    int8_t    qs[QK8_0 * VLA_ROWS];
} vla_block_q8_0x64h;

typedef struct {
    ggml_half d[VLA_ROWS];
    uint8_t   qs[QK4_0 / 2 * VLA_ROWS];
} vla_block_q4_0x64h;

void vla_repack_q8_0_h(vla_block_q8_0x64h * dst, const block_q8_0 * src, int64_t rows, int64_t k);
// Zvqdotq with FP16 weight scales (2026-11-09): dot layout + FP16 scales; gemm = blocked gemm (rule 2 etc., set as for
// vlaq, incl. vla_q8_set_dot(1)) with vqdot slices, gemv = vla_gemv_q8_0_q8_0_dot with in-register scale conversion
void vla_repack_q8_0_dot_h(vla_block_q8_0x64h * dst, const block_q8_0 * src, int64_t rows, int64_t k);
void vla_gemm_q8_0_q8_0_blocked_hd(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void vla_gemv_q8_0_q8_0_dot_h(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void vla_repack_q4_0_h(vla_block_q4_0x64h * dst, const block_q4_0 * src, int64_t rows, int64_t k);
void vla_gemm_q8_0_q8_0_blocked_h(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void vla_gemv_q8_0_q8_0_blocked_h(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void vla_gemm_q4_0_q8_0_blocked_h(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void vla_gemv_q4_0_q8_0_blocked_h(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
// The in-register conversion on its own (n FP16 bit patterns -> FP32), for the exhaustive test.
void vla_fp16_to_fp32_rvv(float * dst, const ggml_half * src, size_t n);

