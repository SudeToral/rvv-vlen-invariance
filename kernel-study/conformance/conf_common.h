// Contract conformance suite (2026-11-13): code shared by the kernel harness (harness.cpp, RVV, calls the fork's
// kernels) and the scalar reference (cref.c, no V extension). Plain C99, no libm, no FP that could differ between
// platforms: inputs are built from integers with exact operations only, so both programs see the same bits.
//
// Case list (cases.txt, one case per line, written by gen_cases.py):
//   kind flavor seed nth p0 p1 p2 p3 p4 p5
// kinds and parameters (outputs are 32-bit words, in this order):
//   f16gemm  M N K          MUL_MAT, F16 weights A[M][K] x F32 B[N][K]   -> N*M f32, out[n*M + m]
//   q8mm     R K T          MUL_MAT, Q8_0 weights W[R][K/32 blocks] x F32 X[T][K] -> T*R f32, out[t*R + r]
//   f32mm    M N K          MUL_MAT, F32 A[M][K] x F32 B[N][K]           -> N*M f32
//   fa       DK DV NQ NKV NH NHKV   FLASH_ATTN_EXT, F32 Q, F16 K/V; p-list continues with mask type in `flavor2`
//                                   (flavor / 10: 0 no mask, 1 causal, 2 causal + holes, 3 first tile masked)
//                                                                        -> NQ*NH*DV f32, out[(q*NH + h)*DV + d]
//   dotf32   n reps         ggml_vec_dot_f32, reps independent vectors   -> reps f32
//   dotf16   n reps         ggml_vec_dot_f16                             -> reps f32
//   softmax  n reps         ggml_vec_soft_max_f32(n, y, x, max(x))       -> reps * (n f32 + f64 sum as 2 words, low first)
//   cvar     n reps         ggml_vec_cvar_f32(n, y, x, mean)             -> reps * (n f32 + f64 sum)
//   rmsnorm  n rows         RMS_NORM, eps 1e-6                           -> rows*n f32
// flavor % 10: 0 ordinary, 1 mixed magnitudes, 2 with zeros / subnormals / tiny blocks, 3 extreme (overflow, -128)
#pragma once

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CONF_MAXP 6

typedef struct {
    char     kind[16];
    int      flavor;
    uint64_t seed;
    int      nth;
    int64_t  p[CONF_MAXP];
} conf_case;

static inline int conf_read_case(FILE * f, conf_case * c) {
    char line[512];
    for (;;) {
        if (!fgets(line, sizeof(line), f)) {
            return 0;
        }
        if (line[0] == '#' || line[0] == '\n') {
            continue;
        }
        long long p[CONF_MAXP] = { 0 };
        unsigned long long seed;
        const int n = sscanf(line, "%15s %d %llu %d %lld %lld %lld %lld %lld %lld", c->kind, &c->flavor, &seed, &c->nth,
                             &p[0], &p[1], &p[2], &p[3], &p[4], &p[5]);
        if (n < 5) {
            fprintf(stderr, "bad case line: %s", line);
            exit(2);
        }
        c->seed = seed;
        for (int i = 0; i < CONF_MAXP; i++) {
            c->p[i] = p[i];
        }
        return 1;
    }
}

// number of 32-bit output words of a case
static inline int64_t conf_out_words(const conf_case * c) {
    const int64_t * p = c->p;
    if (!strcmp(c->kind, "f16gemm") || !strcmp(c->kind, "f32mm")) return p[0] * p[1];
    if (!strcmp(c->kind, "q8mm")) return p[0] * p[2];
    if (!strcmp(c->kind, "fa")) return p[2] * p[4] * p[1];
    if (!strcmp(c->kind, "dotf32") || !strcmp(c->kind, "dotf16")) return p[1];
    if (!strcmp(c->kind, "softmax") || !strcmp(c->kind, "cvar")) return p[1] * (p[0] + 2);
    if (!strcmp(c->kind, "rmsnorm")) return p[0] * p[1];
    fprintf(stderr, "unknown kind %s\n", c->kind);
    exit(2);
}

// ---- deterministic generator (splitmix64) ----
typedef struct { uint64_t s; } conf_rng;

static inline conf_rng conf_rng_init(uint64_t seed, uint64_t stream) {
    conf_rng r = { seed * 0x9E3779B97F4A7C15ull + stream * 0xD1B54A32D192ED03ull + 0x2545F4914F6CDD1Dull };
    return r;
}

static inline uint64_t conf_next(conf_rng * r) {
    uint64_t z = (r->s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline uint32_t conf_below(conf_rng * r, uint32_t n) {  // [0, n)
    return (uint32_t) ((conf_next(r) >> 32) * (uint64_t) n >> 32);
}

static inline float conf_bits_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline uint32_t conf_f32_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

// sign, biased exponent field e (1..254), random 23-bit mantissa
static inline float conf_f32_exp(conf_rng * r, int e) {
    const uint64_t z = conf_next(r);
    return conf_bits_f32((uint32_t) (z >> 63) << 31 | (uint32_t) e << 23 | (uint32_t) (z & 0x7fffff));
}

// one F32 value. flavor 0: uniform in [-1, 1) on a 2^-23 grid, times 2^sh. 1: exponent uniform in [lo, hi].
// 2: 1/8 subnormal, 1/8 +-0, 1/8 tiny normal (2^-100 .. 2^-60), else as 1. 3: exponent uniform in [lo, hi + 28].
static inline float conf_f32(conf_rng * r, int flavor, int sh, int lo, int hi) {
    if (flavor == 0) {
        const uint64_t z = conf_next(r);
        const int32_t m = (int32_t) (z & 0xffffff) - 0x800000;
        // exact: |m| <= 2^23, the scale is a power of two (sh in [-64, 64])
        float v = (float) m * 0x1p-23f;
        for (int i = 0; i < sh; i++) v *= 2.0f;
        for (int i = 0; i > sh; i--) v *= 0.5f;
        return v;
    }
    if (flavor == 2) {
        const uint32_t c = conf_below(r, 8);
        const uint64_t z = conf_next(r);
        if (c == 0) return conf_bits_f32((uint32_t) (z >> 63) << 31 | (uint32_t) (z & 0x7fffff));  // subnormal or 0
        if (c == 1) return conf_bits_f32((uint32_t) (z >> 63) << 31);                               // +-0
        if (c == 2) return conf_f32_exp(r, 27 + (int) conf_below(r, 41));                           // 2^-100 .. 2^-60
    }
    if (flavor == 3) {
        hi += 28;
    }
    return conf_f32_exp(r, 127 + lo + (int) conf_below(r, (uint32_t) (hi - lo + 1)));
}

// n F32 values; flavor 2 also makes whole 32-value blocks special, for the Q8_0 activation quantiser:
// zero (1/16); tiny or subnormal, so that the block maximum is subnormal or 1/d overflows (1/16); exact rounding ties
// (2/16: maximum 127 * 2^k and the other values (m + 0.5) * 2^k, so x * (1/d) = m + 0.5 exactly).
// flavor 12 = the element-wise flavor 2 without those blocks
static inline void conf_fill_f32(conf_rng * r, float * x, int64_t n, int flavor, int sh, int lo, int hi) {
    const int blocks = flavor == 2, ef = flavor == 12 ? 2 : flavor;
    for (int64_t i = 0; i < n; i++) {
        if (blocks && i % 32 == 0) {
            const uint32_t c = conf_below(r, 16);
            if (c < 4) {
                const int64_t e  = i + 32 < n ? i + 32 : n;
                const int     k  = (int) conf_below(r, 17) - 8;
                float         sc = 1.0f;
                for (int j = 0; j < k; j++) sc *= 2.0f;
                for (int j = 0; j > k; j--) sc *= 0.5f;
                for (int64_t i0 = i; i < e; i++) {
                    const uint64_t z = conf_next(r);
                    if (c == 0) {
                        x[i] = 0.0f;
                    } else if (c == 1) {
                        x[i] = conf_bits_f32((uint32_t) (z >> 63) << 31 | (uint32_t) (z & 0x3ffffff));  // < 2^-123
                    } else if (i == i0) {
                        x[i] = ((z >> 63) ? -127.0f : 127.0f) * sc;
                    } else {
                        x[i] = ((float) ((int) (z % 254) - 127) + 0.5f) * sc;  // (m + 0.5) * 2^k, m in [-127, 126]
                    }
                }
                i--;
                continue;
            }
        }
        x[i] = conf_f32(r, ef, sh, lo, hi);
    }
}

// one F16 bit pattern (never inf/NaN). flavor 0: exponent field in [lo, hi]; 1: [1, 22]; 2: 1/8 subnormal, 1/8 +-0,
// else [1, 22]; 3: [1, 30]
static inline uint16_t conf_f16(conf_rng * r, int flavor, int lo, int hi) {
    const uint64_t z = conf_next(r);
    const uint16_t sign = (uint16_t) ((z >> 63) << 15), man = (uint16_t) (z & 0x3ff);
    if (flavor == 2) {
        const uint32_t c = conf_below(r, 8);
        if (c == 0) return (uint16_t) (sign | man);
        if (c == 1) return sign;
    }
    if (flavor == 1 || flavor == 2) { lo = 1; hi = 22; }
    if (flavor == 3) { lo = 1; hi = 30; }
    return (uint16_t) (sign | (uint16_t) ((lo + (int) conf_below(r, (uint32_t) (hi - lo + 1))) << 10) | man);
}

// Q8_0 weights as in a GGUF file: per 32 values a 34-byte block (FP16 scale, 32 int8). flavor 0/1: scale exponent
// field in [5, 12], values in [-127, 127]; 2: 1/8 of the scales zero or subnormal; 3: scale field in [1, 20] and
// values in [-128, 127] (-128 never comes out of llama.cpp's quantiser)
static inline void conf_fill_q8(conf_rng * r, uint8_t * w, int64_t nblocks, int flavor) {
    for (int64_t b = 0; b < nblocks; b++) {
        uint8_t * blk = w + b * 34;
        const uint16_t d = (uint16_t) ((flavor == 2 ? conf_f16(r, 2, 0, 0) : flavor == 3 ? conf_f16(r, 0, 1, 20) : conf_f16(r, 0, 5, 12)) & 0x7fff);
        memcpy(blk, &d, 2);
        for (int i = 0; i < 32; i++) {
            int v = (int) conf_below(r, flavor == 3 ? 256 : 255) - (flavor == 3 ? 128 : 127);
            blk[2 + i] = (uint8_t) (int8_t) v;
        }
    }
}

// ---- per-kind input builders: the ONLY place inputs are defined (harness and reference call the same code) ----
// Streams: 1 = first operand, 2 = second, 3 = third, 4 = mask.

static inline void conf_in_f16gemm(const conf_case * c, uint16_t * A, float * B) {
    const int64_t M = c->p[0], N = c->p[1], K = c->p[2];
    const int fl = c->flavor % 10;
    conf_rng ra = conf_rng_init(c->seed, 1), rb = conf_rng_init(c->seed, 2);
    for (int64_t i = 0; i < M * K; i++) A[i] = conf_f16(&ra, fl, 9, 15);
    conf_fill_f32(&rb, B, N * K, fl == 2 ? 12 : fl, 0, -12, 4);  // 12: element-wise flavour 2 without block patterns
}

static inline void conf_in_q8mm(const conf_case * c, uint8_t * W, float * X) {
    const int64_t R = c->p[0], K = c->p[1], T = c->p[2];
    const int fl = c->flavor % 10;
    conf_rng rw = conf_rng_init(c->seed, 1), rx = conf_rng_init(c->seed, 2);
    conf_fill_q8(&rw, W, R * (K / 32), fl);
    conf_fill_f32(&rx, X, T * K, fl, 0, -12, 4);
}

static inline void conf_in_f32mm(const conf_case * c, float * A, float * B) {
    const int64_t M = c->p[0], N = c->p[1], K = c->p[2];
    const int fl = c->flavor % 10;
    conf_rng ra = conf_rng_init(c->seed, 1), rb = conf_rng_init(c->seed, 2);
    conf_fill_f32(&ra, A, M * K, fl == 2 ? 12 : fl, 0, -12, 12);
    conf_fill_f32(&rb, B, N * K, fl == 2 ? 12 : fl, 0, -12, 12);
}

// mask: F16 bit patterns, 0 or -inf (0xfc00), mask[q*NKV + kv]. type 1: causal (query q sees kv <= NKV - NQ + q);
// 2: causal plus random holes (position 0 always visible); 3: causal and the first 64 positions hidden from every
// query when NKV > 64 + NQ (a tile every row skips)
static inline void conf_in_fa(const conf_case * c, float * Q, uint16_t * Kt, uint16_t * Vt, uint16_t * mask) {
    const int64_t DK = c->p[0], DV = c->p[1], NQ = c->p[2], NKV = c->p[3], NH = c->p[4], NHKV = c->p[5];
    const int fl = c->flavor % 10, mt = c->flavor / 10;
    conf_rng rq = conf_rng_init(c->seed, 1), rk = conf_rng_init(c->seed, 2), rv = conf_rng_init(c->seed, 3),
             rm = conf_rng_init(c->seed, 4);
    // ordinary: Q in [-4, 4); mixed: exponents -6 .. 4, so some rows have very peaked or underflowing softmax
    conf_fill_f32(&rq, Q, DK * NQ * NH, fl == 2 ? 12 : fl == 3 ? 1 : fl, 2, -6, fl == 3 ? 7 : 4);
    for (int64_t i = 0; i < DK * NKV * NHKV; i++) Kt[i] = conf_f16(&rk, fl == 3 ? 1 : fl, 11, 15);
    for (int64_t i = 0; i < DV * NKV * NHKV; i++) Vt[i] = conf_f16(&rv, fl, 11, 15);
    if (mt == 0) {
        return;
    }
    for (int64_t q = 0; q < NQ; q++) {
        for (int64_t kv = 0; kv < NKV; kv++) {
            int vis = kv <= NKV - NQ + q;
            if (mt == 2 && kv != 0 && conf_below(&rm, 4) == 0) vis = 0;
            if (mt == 3 && NKV > 64 + NQ && kv < 64) vis = 0;
            mask[q * NKV + kv] = vis ? 0 : 0xfc00;
        }
    }
}

static inline void conf_in_dotf32(const conf_case * c, int64_t rep, float * x, float * y) {
    const int fl = c->flavor % 10;
    conf_rng rx = conf_rng_init(c->seed, 1 + 16 * (uint64_t) rep), ry = conf_rng_init(c->seed, 2 + 16 * (uint64_t) rep);
    conf_fill_f32(&rx, x, c->p[0], fl == 2 ? 12 : fl, 0, -12, 12);
    conf_fill_f32(&ry, y, c->p[0], fl == 2 ? 12 : fl, 0, -12, 12);
}

static inline void conf_in_dotf16(const conf_case * c, int64_t rep, uint16_t * x, uint16_t * y) {
    const int fl = c->flavor % 10;
    conf_rng rx = conf_rng_init(c->seed, 1 + 16 * (uint64_t) rep), ry = conf_rng_init(c->seed, 2 + 16 * (uint64_t) rep);
    for (int64_t i = 0; i < c->p[0]; i++) x[i] = conf_f16(&rx, fl, 9, 15);
    for (int64_t i = 0; i < c->p[0]; i++) y[i] = conf_f16(&ry, fl, 9, 15);
}

// the scalar argument of cvar (its "mean"): any value will do, uniform in [-1, 1)
static inline float conf_in_scalar(const conf_case * c, int64_t rep) {
    conf_rng r = conf_rng_init(c->seed, 3 + 16 * (uint64_t) rep);
    return conf_f32(&r, 0, 0, 0, 0);
}

// softmax / cvar / rmsnorm input: ordinary = [-8, 8); mixed = exponents -12 .. 6
static inline void conf_in_vec(const conf_case * c, int64_t rep, float * x) {
    const int fl = c->flavor % 10;
    conf_rng rx = conf_rng_init(c->seed, 1 + 16 * (uint64_t) rep);
    conf_fill_f32(&rx, x, c->p[0], fl == 2 ? 12 : fl, 3, -12, 6);
}
