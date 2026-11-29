// Contract conformance suite (2026-11-13): the independent scalar specification of the contract's canonical results.
// Plain C99: no vector code, no Zfh, no ggml. Every rule is written out with explicit fmaf / float / double operations
// (build with -ffp-contract=off so the compiler adds no fusion of its own). It is built for rv64gc and run on a CPU
// WITHOUT the V extension (qemu -cpu rv64,v=false), and it also builds natively on any IEEE-754 host.
// The only library function whose bits are not fixed by IEEE 754 is expf (flash attention rescaling between KV tiles);
// the canonical result is defined with the C library's expf, here the same static glibc the harness links.
//
// The rules (the contract as a specification; MUL_MAT rules are the ones in determinism/spec.py):
//   F16 MUL_MAT (R3)  : b = fp16(B) (RNE); out = fold over k = 0..K-1 of acc = fma(a_k, b_k, acc), acc0 = +0
//   Q8_0 MUL_MAT      : activations per 32-block: amax = max|x|, d = amax/127, id = d ? 1/d : 0, da = fp16(d),
//                       q = roundf(x*id) (ties away; out-of-range as RISC-V: saturate to int32, keep the low 8 bits);
//                       out = fold over blocks l of acc = fma(f32(sumi_l), f32(dw_l)*f32(da_l), acc), acc0 = +0
//   F32 dot (R1 + R2) : 16 lanes, element i goes to lane i % 16: lane = fma(x_i, y_i, lane); then s = +0,
//                       s += lane_j for j = 0..15 (F32); used by ggml_vec_dot_f32 and F32 MUL_MAT
//   F16 dot (R1 + R2) : the same with x, y = F16 values (products exact in F32)
//   softmax sum (R2)  : y_i = expf_poly(x_i - max); sum = fold in F64 over i of sum += (double) y_i
//   cvar (R2)         : y_i = x_i - mean; sum = fold in F64 of sum += (double) (y_i * y_i); returns sum / n
//   RMSNorm           : sum = fold in F64 of sum += (double) (x_i * x_i); scale = 1/sqrtf((float)(sum/n) + eps); y = x*scale
//   flash attention (R5): per query row and head, KV positions in tiles of 64, see ref_fa below -- ONLY when the
//                       value head size DV is a multiple of 4. Otherwise the fork keeps upstream's condition
//                       (use_tiled &= DV % GGML_F32_EPR == 0) and runs the per-query path with FP16 accumulators:
//                       see ref_fa_pq (found by this suite, 2026-11-13)
// usage: cref CASES OUT.bin [DUMP_DIR]   (DUMP_DIR: also write each case's inputs, for determinism/spec.py's rules)
#include "conf_common.h"

#include <math.h>

// Mutation check (run.sh): CREF_MUT=<name> changes ONE rule; the suite must then see the contract's outputs differ
// from this mutated specification, which shows that the comparison is sensitive to that rule.
static const char * g_mut = "";
#define MUT(name) (strcmp(g_mut, name) == 0)

// ---------- exact FP16 <-> FP32 in integer arithmetic ----------
static float h2f(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000) << 16;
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
        int shift = -1;
        do {
            man <<= 1;
            shift++;
        } while (!(man & 0x400));
        bits = sign | ((uint32_t) (112 - shift) << 23) | ((man & 0x3ff) << 13);
    }
    return conf_bits_f32(bits);
}

// FP32 -> FP16, round to nearest even, overflow to infinity, gradual underflow
static uint16_t f2h(float f) {
    const uint32_t x    = conf_f32_bits(f);
    const uint16_t sign = (uint16_t) ((x >> 16) & 0x8000);
    const uint32_t e    = (x >> 23) & 0xff;
    uint32_t       m    = x & 0x7fffff;
    if (e == 0xff) {
        return (uint16_t) (sign | 0x7c00 | (m ? 0x200 : 0));  // inf / canonical NaN
    }
    if (e == 0 && m == 0) {
        return sign;
    }
    // value = 1.m * 2^(e-127) (subnormal FP32 inputs are far below the FP16 range: they round to zero)
    int32_t ex = (int32_t) e - 127;
    if (e == 0) {
        return sign;  // < 2^-126, rounds to +-0
    }
    m |= 0x800000;  // 24-bit significand, value = m * 2^(ex-23)
    if (ex > 15) {
        return (uint16_t) (sign | 0x7c00);
    }
    int shift;      // number of low bits to drop from m
    uint32_t hexp;  // FP16 exponent field
    if (ex >= -14) {
        shift = 13;
        hexp  = (uint32_t) (ex + 15);
    } else {
        // subnormal result: unit = 2^-24, m * 2^(ex-23) / 2^-24 = m * 2^(ex+1)
        shift = -(ex + 1);
        hexp  = 0;
        if (shift > 25) {
            return sign;  // below half of the smallest subnormal
        }
    }
    uint32_t       q    = m >> shift;
    const uint32_t rem  = m & ((1u << shift) - 1);
    const uint32_t half = 1u << (shift - 1);
    if (rem > half || (rem == half && (q & 1))) {
        q++;
    }
    // q has the implicit bit at 0x400 for normal results; a carry out of the significand moves into the exponent
    uint32_t r = hexp ? ((hexp - 1) << 10) + q : q;
    if (r >= 0x7c00) {
        r = 0x7c00;
    }
    return (uint16_t) (sign | r);
}

// ---------- rules ----------
static void ref_f16gemm(const conf_case * c, uint32_t * out, const uint16_t * A, const float * B) {
    const int64_t M = c->p[0], N = c->p[1], K = c->p[2];
    float * a = malloc(sizeof(float) * (size_t) (M * K)), *b = malloc(sizeof(float) * (size_t) K);
    for (int64_t i = 0; i < M * K; i++) a[i] = h2f(A[i]);
    for (int64_t n = 0; n < N; n++) {
        for (int64_t k = 0; k < K; k++) b[k] = h2f(f2h(B[n * K + k]));
        for (int64_t m = 0; m < M; m++) {
            float acc = 0.0f;
            if (MUT("f16_rev")) {
                for (int64_t k = K - 1; k >= 0; k--) acc = fmaf(a[m * K + k], b[k], acc);
            } else {
                for (int64_t k = 0; k < K; k++) acc = fmaf(a[m * K + k], b[k], acc);
            }
            out[n * M + m] = conf_f32_bits(acc);
        }
    }
    free(a);
    free(b);
}

// roundf, then to int8 as the contract's quantisers do on RISC-V (vfcvt.rtz + saturating fix-up + truncating narrow):
// in range it is plain roundf; +inf and NaN give int32 max -> low byte -1; -inf gives int32 min -> low byte 0
static int8_t q8_round(float v) {
    if (v != v || v >= 2147483648.0f) return (int8_t) -1;
    if (v <= -2147483648.0f) return 0;
    const float t = (float) (int32_t) v;  // truncation
    int32_t     i = (int32_t) v;
    const float frac = v - t;
    if (frac >= 0.5f) i++;
    if (frac <= -0.5f) i--;
    return (int8_t) (uint8_t) (i & 0xff);
}

static void ref_q8mm(const conf_case * c, uint32_t * out, const uint8_t * W, const float * X) {
    const int64_t R = c->p[0], K = c->p[1], T = c->p[2], nb = K / 32;
    int8_t * q  = malloc((size_t) K);
    float *  da = malloc(sizeof(float) * (size_t) nb);
    for (int64_t t = 0; t < T; t++) {
        const float * x = X + t * K;
        for (int64_t l = 0; l < nb; l++) {
            float amax = 0.0f;
            for (int i = 0; i < 32; i++) {
                const float v = fabsf(x[l * 32 + i]);
                if (v > amax) amax = v;
            }
            const float d  = amax / 127.0f;
            const float id = d ? 1.0f / d : 0.0f;
            da[l] = h2f(f2h(d));
            for (int i = 0; i < 32; i++) {
                const float v = x[l * 32 + i] * id;
                q[l * 32 + i] = MUT("q8_rne") && fabsf(v) < 1000.0f ? (int8_t) nearbyintf(v) : q8_round(v);
            }
        }
        for (int64_t r = 0; r < R; r++) {
            float acc = 0.0f;
            for (int64_t l0 = 0; l0 < nb; l0++) {
                const int64_t   l   = MUT("q8_rev") ? nb - 1 - l0 : l0;
                const uint8_t * blk = W + (r * nb + l) * 34;
                uint16_t dw;
                memcpy(&dw, blk, 2);
                int32_t sumi = 0;
                for (int i = 0; i < 32; i++) sumi += (int32_t) (int8_t) blk[2 + i] * (int32_t) q[l * 32 + i];
                if (MUT("q8_unfused")) {
                    const float t = (float) sumi * (h2f(dw) * da[l]);
                    acc = acc + t;
                } else {
                    acc = fmaf((float) sumi, h2f(dw) * da[l], acc);
                }
            }
            out[t * R + r] = conf_f32_bits(acc);
        }
    }
    free(q);
    free(da);
}

// R1 + R2: the canonical dot shape (16 lanes, element i in lane i % 16, lanes added in order)
static float dot16(const float * x, const float * y, int64_t n) {
    const int L = MUT("dot_8lanes") ? 8 : 16;
    float lane[16];
    for (int j = 0; j < 16; j++) lane[j] = 0.0f;
    for (int64_t i = 0; i < n; i++) {
        if (MUT("dot_unfused")) {
            const float t = x[i] * y[i];
            lane[i % L] = lane[i % L] + t;
        } else {
            lane[i % L] = fmaf(x[i], y[i], lane[i % L]);
        }
    }
    if (MUT("dot_pairwise")) {
        for (int w = 1; w < 16; w *= 2) {
            for (int j = 0; j + w < 16; j += 2 * w) lane[j] += lane[j + w];
        }
        return 0.0f + lane[0];
    }
    float s = 0.0f;
    for (int j = 0; j < L; j++) s += lane[j];
    return s;
}

static void ref_f32mm(const conf_case * c, uint32_t * out, const float * A, const float * B) {
    const int64_t M = c->p[0], N = c->p[1], K = c->p[2];
    for (int64_t n = 0; n < N; n++) {
        for (int64_t m = 0; m < M; m++) {
            // ggml_vec_dot_f32 returns (float) (0.0 + (double) s); the sgemm path stores s: the same value
            const double sumf = 0.0 + (double) dot16(A + m * K, B + n * K, K);
            out[n * M + m] = conf_f32_bits((float) sumf);
        }
    }
}

// llama.cpp's vector expf (vec.h ggml_v_expf_m2), one lane, written with scalar fma: the polynomial is part of the
// canonical result. volatile-free; every operation is one IEEE FP32 operation.
static float expf_poly(float x) {
    const float r = 0x1.8p23f;
    const float z = fmaf(0x1.715476p+0f, x, r);
    const float n = z - r;
    const float b = fmaf(-0x1.7f7d1cp-20f, n, fmaf(-0x1.62e4p-1f, n, x));
    const uint32_t e = conf_f32_bits(z) << 23;
    const float k = conf_bits_f32(e + 0x3f800000u);
    const int   c = fabsf(n) > 126.0f;
    const float u = b * b;
    const float j = fmaf(fmaf(fmaf(0x1.0e4020p-7f, b, 0x1.573e2ep-5f), u, fmaf(0x1.555e66p-3f, b, 0x1.fffdb6p-2f)), u,
                         b * 0x1.ffffecp-1f);
    if (!c) {
        return fmaf(j, k, k);
    }
    const uint32_t d  = n <= 0.0f ? 0x82000000u : 0;
    const float    s1 = conf_bits_f32(d + 0x7f000000u);
    const float    s2 = conf_bits_f32(e - d);
    if (fabsf(n) > 192.0f) {
        return s1 * s1;
    }
    return fmaf(s2, j, s2) * s1;
}

// y = expf_poly(x - max), returns the ordered F64 sum
static double ref_soft_max(int64_t n, float * y, const float * x, float max) {
    double sum = 0.0;
    float  sum32 = 0.0f;
    for (int64_t i = 0; i < n; i++) {
        y[i] = expf_poly(x[i] - max);
        sum += (double) y[i];
        sum32 += y[i];
    }
    return MUT("sm_f32sum") ? (double) sum32 : sum;
}

static void put_f64(uint32_t * out, double v) {
    uint64_t u;
    memcpy(&u, &v, 8);
    out[0] = (uint32_t) u;
    out[1] = (uint32_t) (u >> 32);
}

// Flash attention, the contract's always-tiled path (ops.cpp ggml_compute_forward_flash_attn_ext_tiled with
// GGML_RVV_DET): each query row is independent. KV positions in tiles of 64; the last tile is padded (K = V = 0,
// score -inf). Per tile: score_tk = fold over dk of fma(q_dk, k_dk, acc) (acc0 = +0), times scale, plus mask;
// running maximum M with rescaling by expf(Mold - Mnew); weights = expf_poly(score - M); S += ordered F64 sum;
// out_d = fold over the 64 positions of fma(w_tk, v_tk_d, acc). Finally out *= 1/S.
// A tile in which this row is fully masked changes nothing for the row (see NOTES.md: signed-zero corner).
static void ref_fa(const conf_case * c, uint32_t * out, const float * Q, const uint16_t * Kt, const uint16_t * Vt,
                   const uint16_t * mask) {
    const int64_t DK = c->p[0], DV = c->p[1], NQ = c->p[2], NKV = c->p[3], NH = c->p[4], NHKV = c->p[5];
    const float scale = 1.0f / sqrtf((float) DK);
    float * vkq = malloc(sizeof(float) * (size_t) DV);
    float   kq[64], m32[64];
    for (int64_t iq = 0; iq < NQ; iq++) {
        for (int64_t h = 0; h < NH; h++) {
            const int64_t   hk = h / (NH / NHKV);
            const float *   q  = Q + (h * NQ + iq) * DK;          // q[dk], tensor [DK, NQ, NH]
            const uint16_t * kt = Kt + hk * NKV * DK;              // [DK, NKV, NHKV]
            const uint16_t * vt = Vt + hk * NKV * DV;
            float S = 0.0f, Mx = -INFINITY;
            for (int64_t d = 0; d < DV; d++) vkq[d] = 0.0f;
            for (int64_t ic = 0; ic < NKV; ic += 64) {
                const int kv_tile = (int) (NKV - ic < 64 ? NKV - ic : 64);
                if (mask) {
                    int all_masked = 1;
                    for (int tk = 0; tk < 64; tk++) {
                        m32[tk] = tk < kv_tile ? 1.0f * h2f(mask[iq * NKV + ic + tk]) : -INFINITY;
                        if (tk < kv_tile && m32[tk] != -INFINITY) all_masked = 0;
                    }
                    if (all_masked) {
                        continue;
                    }
                }
                for (int tk = 0; tk < 64; tk++) {
                    float acc = 0.0f;
                    if (tk < kv_tile && MUT("fa_kq_rev")) {
                        for (int64_t dk = DK - 1; dk >= 0; dk--) acc = fmaf(q[dk], h2f(kt[(ic + tk) * DK + dk]), acc);
                    } else if (tk < kv_tile) {
                        for (int64_t dk = 0; dk < DK; dk++) acc = fmaf(q[dk], h2f(kt[(ic + tk) * DK + dk]), acc);
                    }
                    acc *= scale;
                    if (tk >= kv_tile) acc = -INFINITY;
                    if (mask) acc += m32[tk];
                    kq[tk] = acc;
                }
                float tile_max = -INFINITY;
                for (int tk = 0; tk < 64; tk++) tile_max = tile_max > kq[tk] ? tile_max : kq[tk];
                if (tile_max == -INFINITY) {
                    continue;
                }
                const float Mnew = fmaxf(Mx, tile_max);
                if (Mnew > Mx) {
                    const float ms = expf(Mx - Mnew);
                    for (int64_t d = 0; d < DV; d++) vkq[d] *= ms;
                    S *= ms;
                }
                Mx = Mnew;
                S = (float) ((double) S + ref_soft_max(64, kq, kq, Mnew));
                for (int64_t d = 0; d < DV; d++) {
                    float acc = vkq[d];
                    for (int tk0 = 0; tk0 < 64; tk0++) {
                        const int tk = MUT("fa_v_rev") ? 63 - tk0 : tk0;
                        acc = fmaf(kq[tk], tk < kv_tile ? h2f(vt[(ic + tk) * DV + d]) : 0.0f, acc);
                    }
                    vkq[d] = acc;
                }
            }
            const float S_inv = S == 0.0f ? 0.0f : 1.0f / S;
            for (int64_t d = 0; d < DV; d++) out[(iq * NH + h) * DV + d] = conf_f32_bits(vkq[d] * S_inv);
        }
    }
    free(vkq);
}

// FP16 fused multiply-add y + a*x with ONE rounding to FP16 (vfmacc at SEW 16), without Zfh: the product of two
// FP16 values is exact in FP32; the sum is rounded to odd in FP32 (TwoSum), then to nearest-even in FP16 (FP32 has
// 13 more bits than FP16, so the double rounding is exact).
static uint16_t h_fma(uint16_t a, uint16_t x, uint16_t y) {
    const float p  = h2f(a) * h2f(x);  // exact
    const float yf = h2f(y);
    float       sm = yf + p;
    const float bp = sm - yf;
    const float e  = (yf - (sm - bp)) + (p - bp);  // exact error of sm
    if (e != 0.0f && !(conf_f32_bits(sm) & 1)) {
        // the exact sum lies strictly between sm and its neighbour towards e: take the one with an odd last bit
        const int away = (e > 0.0f) == (sm > 0.0f);
        sm = conf_bits_f32(conf_f32_bits(sm) + (away ? 1u : (uint32_t) -1));
    }
    return f2h(sm);
}

#ifndef REF_PQ_FUSED
#define REF_PQ_FUSED 1  // S = S*ms + vs is one fmadd.s in the fork build (GCC contracts it; checked in the binary)
#endif

// Flash attention when DV % 4 != 0: llama.cpp's per-query path (ops.cpp ..._flash_attn_ext_f16_one_chunk), which the
// fork's R5 does not replace in that case. Q is rounded to FP16; score = canonical F16 dot (R1 + R2) * scale + mask;
// online softmax one KV position at a time with libm expf; the output accumulates in FP16 (one rounding per fused
// multiply-add); S in FP32.
static void ref_fa_pq(const conf_case * c, uint32_t * out, const float * Q, const uint16_t * Kt, const uint16_t * Vt,
                      const uint16_t * mask) {
    const int64_t DK = c->p[0], DV = c->p[1], NQ = c->p[2], NKV = c->p[3], NH = c->p[4], NHKV = c->p[5];
    const float scale = 1.0f / sqrtf((float) DK);
    uint16_t * vkq = malloc(2 * (size_t) DV);
    float *    qf  = malloc(4 * (size_t) DK), *kf = malloc(4 * (size_t) DK);
    for (int64_t iq = 0; iq < NQ; iq++) {
        for (int64_t h = 0; h < NH; h++) {
            const int64_t    hk = h / (NH / NHKV);
            const float *    q  = Q + (h * NQ + iq) * DK;
            const uint16_t * kt = Kt + hk * NKV * DK;
            const uint16_t * vt = Vt + hk * NKV * DV;
            float S = 0.0f, Mx = -INFINITY;
            for (int64_t d = 0; d < DV; d++) vkq[d] = 0;
            for (int64_t dk = 0; dk < DK; dk++) qf[dk] = h2f(f2h(q[dk]));
            for (int64_t ic = 0; ic < NKV; ic++) {
                const float mv = mask ? 1.0f * h2f(mask[iq * NKV + ic]) : 0.0f;
                if (mv == -INFINITY) {
                    continue;
                }
                for (int64_t dk = 0; dk < DK; dk++) kf[dk] = h2f(kt[ic * DK + dk]);
                const double sumf = 0.0 + (double) dot16(kf, qf, DK);
                float sc = (float) sumf;
                sc = sc * scale;
                sc += mv;
                const float Mold = Mx;
                float ms = 1.0f, vs = 1.0f;
                if (sc > Mx) {
                    Mx = sc;
                    ms = expf(Mold - Mx);
                    const float msh = h2f(f2h(ms));
                    for (int64_t d = 0; d < DV; d++) vkq[d] = f2h(h2f(vkq[d]) * msh);  // exact product, one rounding
                } else {
                    vs = expf(sc - Mx);
                }
                const uint16_t vsh = f2h(vs);
                for (int64_t d = 0; d < DV; d++) {
                    // mutation: accumulate with two FP16 roundings (multiply, then add) instead of one
                    vkq[d] = MUT("fapq_2round") ? f2h(h2f(vkq[d]) + h2f(f2h(h2f(vsh) * h2f(vt[ic * DV + d]))))
                                                : h_fma(vsh, vt[ic * DV + d], vkq[d]);
                }
#if REF_PQ_FUSED
                if (MUT("fapq_unfused")) {
                    S = S * ms;
                    S = S + vs;
                } else {
                    S = fmaf(S, ms, vs);
                }
#else
                S = S * ms;
                S = S + vs;
#endif
            }
            const float S_inv = S == 0.0f ? 0.0f : 1.0f / S;
            for (int64_t d = 0; d < DV; d++) out[(iq * NH + h) * DV + d] = conf_f32_bits(h2f(vkq[d]) * S_inv);
        }
    }
    free(vkq);
    free(qf);
    free(kf);
}

static void dump(const char * dir, int64_t idx, const char * name, const void * data, size_t bytes) {
    if (!dir) {
        return;
    }
    char path[1024];
    snprintf(path, sizeof(path), "%s/%05lld.%s", dir, (long long) idx, name);
    FILE * f = fopen(path, "wb");
    if (!f || fwrite(data, 1, bytes, f) != bytes) {
        perror(path);
        exit(2);
    }
    fclose(f);
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s CASES OUT.bin [DUMP_DIR]\n", argv[0]);
        return 2;
    }
    FILE * fc = fopen(argv[1], "r"), *fo = fopen(argv[2], "wb");
    const char * dd = argc > 3 ? argv[3] : NULL;
    if (getenv("CREF_MUT")) {
        g_mut = getenv("CREF_MUT");
    }
    if (!fc || !fo) {
        perror("open");
        return 2;
    }
    conf_case c;
    int64_t   idx = 0;
    while (conf_read_case(fc, &c)) {
        const int64_t nw  = conf_out_words(&c);
        uint32_t *    out = calloc((size_t) nw, 4);
        const int64_t * p = c.p;
        if (!strcmp(c.kind, "f16gemm")) {
            uint16_t * A = malloc(2 * (size_t) (p[0] * p[2]));
            float *    B = malloc(4 * (size_t) (p[1] * p[2]));
            conf_in_f16gemm(&c, A, B);
            dump(dd, idx, "a.f16", A, 2 * (size_t) (p[0] * p[2]));
            dump(dd, idx, "b.f32", B, 4 * (size_t) (p[1] * p[2]));
            ref_f16gemm(&c, out, A, B);
            free(A);
            free(B);
        } else if (!strcmp(c.kind, "q8mm")) {
            uint8_t * W = malloc(34 * (size_t) (p[0] * (p[1] / 32)));
            float *   X = malloc(4 * (size_t) (p[2] * p[1]));
            conf_in_q8mm(&c, W, X);
            dump(dd, idx, "w.q8", W, 34 * (size_t) (p[0] * (p[1] / 32)));
            dump(dd, idx, "x.f32", X, 4 * (size_t) (p[2] * p[1]));
            ref_q8mm(&c, out, W, X);
            free(W);
            free(X);
        } else if (!strcmp(c.kind, "f32mm")) {
            float * A = malloc(4 * (size_t) (p[0] * p[2])), *B = malloc(4 * (size_t) (p[1] * p[2]));
            conf_in_f32mm(&c, A, B);
            dump(dd, idx, "a.f32", A, 4 * (size_t) (p[0] * p[2]));
            dump(dd, idx, "b.f32", B, 4 * (size_t) (p[1] * p[2]));
            ref_f32mm(&c, out, A, B);
            free(A);
            free(B);
        } else if (!strcmp(c.kind, "fa")) {
            float *    Q  = malloc(4 * (size_t) (p[0] * p[2] * p[4]));
            uint16_t * Kt = malloc(2 * (size_t) (p[0] * p[3] * p[5]));
            uint16_t * Vt = malloc(2 * (size_t) (p[1] * p[3] * p[5]));
            uint16_t * mk = c.flavor / 10 ? malloc(2 * (size_t) (p[2] * p[3])) : NULL;
            conf_in_fa(&c, Q, Kt, Vt, mk);
            (p[1] % 4 == 0 ? ref_fa : ref_fa_pq)(&c, out, Q, Kt, Vt, mk);
            free(Q);
            free(Kt);
            free(Vt);
            free(mk);
        } else if (!strcmp(c.kind, "dotf32")) {
            float * x = malloc(4 * (size_t) p[0]), *y = malloc(4 * (size_t) p[0]);
            for (int64_t r = 0; r < p[1]; r++) {
                conf_in_dotf32(&c, r, x, y);
                if (r == 0) {
                    dump(dd, idx, "x.f32", x, 4 * (size_t) p[0]);
                    dump(dd, idx, "y.f32", y, 4 * (size_t) p[0]);
                }
                const double sumf = 0.0 + (double) dot16(x, y, p[0]);
                out[r] = conf_f32_bits((float) sumf);
            }
            free(x);
            free(y);
        } else if (!strcmp(c.kind, "dotf16")) {
            uint16_t * x = malloc(2 * (size_t) p[0]), *y = malloc(2 * (size_t) p[0]);
            float *    xf = malloc(4 * (size_t) p[0]), *yf = malloc(4 * (size_t) p[0]);
            for (int64_t r = 0; r < p[1]; r++) {
                conf_in_dotf16(&c, r, x, y);
                if (r == 0) {
                    dump(dd, idx, "x.f16", x, 2 * (size_t) p[0]);
                    dump(dd, idx, "y.f16", y, 2 * (size_t) p[0]);
                }
                for (int64_t i = 0; i < p[0]; i++) {
                    xf[i] = h2f(x[i]);
                    yf[i] = h2f(y[i]);
                }
                const double sumf = 0.0 + (double) dot16(xf, yf, p[0]);
                out[r] = conf_f32_bits((float) sumf);
            }
            free(x);
            free(y);
            free(xf);
            free(yf);
        } else if (!strcmp(c.kind, "softmax") || !strcmp(c.kind, "cvar")) {
            const int64_t n = p[0];
            float * x = malloc(4 * (size_t) n), *y = malloc(4 * (size_t) n);
            for (int64_t r = 0; r < p[1]; r++) {
                conf_in_vec(&c, r, x);
                double sum = 0.0;
                if (c.kind[0] == 's') {
                    float max = -INFINITY;
                    for (int64_t i = 0; i < n; i++) max = max > x[i] ? max : x[i];
                    sum = ref_soft_max(n, y, x, max);
                } else {
                    const float mean = conf_in_scalar(&c, r);
                    float sum32 = 0.0f;
                    for (int64_t i = 0; i < n; i++) {
                        y[i] = x[i] - mean;
                        const float sq = y[i] * y[i];
                        sum += (double) sq;
                        sum32 += sq;
                    }
                    if (MUT("cvar_f32sum")) sum = (double) sum32;
                    sum = sum / (double) n;  // ggml_vec_cvar_f32 returns sum/n
                }
                memcpy(out + r * (n + 2), y, 4 * (size_t) n);
                put_f64(out + r * (n + 2) + n, sum);
            }
            free(x);
            free(y);
        } else if (!strcmp(c.kind, "rmsnorm")) {
            const int64_t n = p[0];
            float * x = malloc(4 * (size_t) n);
            for (int64_t r = 0; r < p[1]; r++) {
                conf_in_vec(&c, r, x);
                double sum = 0.0;
                float  sum32 = 0.0f;
                for (int64_t i = 0; i < n; i++) {
                    const float sq = x[i] * x[i];
                    sum += (double) sq;
                    sum32 += sq;
                }
                if (MUT("rms_f32sum")) sum = (double) sum32;
                const float mean  = (float) (sum / (double) n);
                const float scale = 1.0f / sqrtf(mean + 1e-6f);
                for (int64_t i = 0; i < n; i++) out[r * n + i] = conf_f32_bits(x[i] * scale);
            }
            free(x);
        }
        if (fwrite(out, 4, (size_t) nw, fo) != (size_t) nw) {
            perror("write");
            return 2;
        }
        free(out);
        idx++;
    }
    fclose(fo);
    fprintf(stderr, "cref: %lld cases\n", (long long) idx);
    return 0;
}
