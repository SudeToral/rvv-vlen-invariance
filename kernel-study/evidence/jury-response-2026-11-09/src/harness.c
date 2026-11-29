// Correctness harness for vla_q8 against an independent scalar reference and the real
// llama.cpp kernels (linked from the pinned build's libggml-cpu.a, not copied).
//
// usage: harness            all tests; exit 1 if any vla_q8 kernel (C, cache-blocked C under three
//                           cache settings x two token rules, C with the LMUL 2 gemv, E4 base, pair
//                           gemv on activations in [-127, 127]) is not bit-identical
// Build: vla-kernel/build.sh. Run under qemu-riscv64 at any VLEN.
#define _GNU_SOURCE
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include <riscv_vector.h>

#include "ggml.h"
#include "vla_q8.h"

// llama.cpp kernels under comparison (C linkage in libggml-cpu.a). The 16x1 repack kernels
// and their activation quantizer exist only in Zvfh builds, hence weak.
void ggml_cpu_init(void);
void ggml_vec_dot_q8_0_q8_0(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void ggml_vec_dot_q4_0_q8_0(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void quantize_row_q8_0(const float * x, void * y, int64_t k);
__attribute__((weak)) void ggml_gemm_q8_0_16x1_q8_0(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
__attribute__((weak)) void ggml_gemv_q8_0_16x1_q8_0(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
__attribute__((weak)) void ggml_quantize_mat_q8_0_4x1(const float * x, void * vy, int64_t k);
__attribute__((weak)) void ggml_gemm_q4_0_16x1_q8_0(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
__attribute__((weak)) void ggml_gemv_q4_0_16x1_q8_0(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
// llama.cpp PR #20723 (2026-11-09, jury review): the same kernels for N = 8 / 32 / 64 rows (VLEN 128 / 512 / 1024);
// present only when the harness is linked against that PR's build (rv64-pr20723)
typedef void (*nx1_fn)(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
#define NX1_DECL(q, nn) \
    __attribute__((weak)) void ggml_gemm_##q##_##nn##x1_q8_0(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc); \
    __attribute__((weak)) void ggml_gemv_##q##_##nn##x1_q8_0(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
NX1_DECL(q8_0, 8) NX1_DECL(q8_0, 32) NX1_DECL(q8_0, 64) NX1_DECL(q4_0, 8) NX1_DECL(q4_0, 32) NX1_DECL(q4_0, 64)

// layout of llama.cpp's block_q8_0x16 (repack.h: block<8, 16>)
typedef struct {
    ggml_half d[16];
    int8_t    qs[QK8_0 * 16];
} base_block_q8_0x16;

// layout of llama.cpp's block_q4_0x16 (repack.h: block<4, 16>; make_block_q4_0x16 with interleave 1, nibbles ^ 0x88)
typedef struct {
    ggml_half d[16];
    uint8_t   qs[QK4_0 / 2 * 16];
} base_block_q4_0x16;

_Static_assert(sizeof(base_block_q8_0x16) == 16 * 2 + 512, "block_q8_0x16 layout");
_Static_assert(sizeof(vla_block_q8_0x4) == 4 * 2 + 128, "block_q8_0x4 layout");

// ---------------------------------------------------------------------------------------
// random data (xorshift32, fixed seed, as in study.c)

static uint32_t state = UINT32_C(0x19b4a73d);

static uint32_t random_u32(void) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

// P_HIGHSUM (2026-11-08, Q4_0 FP-order check only) is outside P_COUNT so the random cases keep their data
enum pattern { P_RANDOM, P_MIN, P_MAX, P_ALTERNATE, P_ZERO_SCALE, P_TINY_SCALE, P_HUGE_SCALE, P_COUNT, P_HIGHSUM = P_COUNT };
static const char * pattern_names[P_COUNT + 1] = {
    "random", "all-128", "all127", "alternating", "zero-scales", "subnormal-scales", "max-scales", "high-sum"
};

static ggml_half random_scale(enum pattern p) {
    switch (p) {
        case P_ZERO_SCALE: return (random_u32() & 1) ? 0x0000 : 0x8000;
        case P_TINY_SCALE: return (ggml_half) ((random_u32() & 0x8000) | (1 + random_u32() % 0x3ff));
        case P_HUGE_SCALE: return (ggml_half) ((random_u32() & 0x8000) | 0x7bff);
        default: {
            // any finite FP16 half of the time, typical model scales otherwise
            if (random_u32() & 1) {
                ggml_half h;
                do { h = (ggml_half) random_u32(); } while (((h >> 10) & 0x1f) == 0x1f);
                return h;
            }
            return (ggml_half) ((random_u32() & 0x8000) | (0x1400 + random_u32() % 0x1000));
        }
    }
}

static void fill_blocks(block_q8_0 * b, int64_t count, enum pattern p) {
    for (int64_t j = 0; j < count; j++) {
        b[j].d = random_scale(p);
        for (int i = 0; i < QK8_0; i++) {
            switch (p) {
                case P_MIN:       b[j].qs[i] = -128; break;
                case P_MAX:       b[j].qs[i] = 127; break;
                case P_ALTERNATE: b[j].qs[i] = (int8_t) (((i + j) & 1) ? 127 : -128); break;
                default:          b[j].qs[i] = (int8_t) random_u32(); break;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// independent reference: written from the Q8_0 definition, own FP16 decoding (ldexp)

static float ref_fp16_to_fp32(ggml_half h) {
    const int sign = (h & 0x8000) ? -1 : 1;
    const int exp  = (h >> 10) & 0x1f;
    const int man  = h & 0x3ff;
    if (exp == 0x1f) {
        return man ? NAN : sign * INFINITY;
    }
    if (exp == 0) {
        return (float) (sign * ldexp(man, -24));
    }
    return (float) (sign * ldexp(1024 + man, exp - 25));
}

// contract: per block exact int sum, d = d_w * d_a in FP32, acc = fma(sum, d, acc), blocks in order
static void reference(float * out, const block_q8_0 * w, const block_q8_0 * a, int64_t rows, int64_t tokens, int64_t nb) {
    for (int64_t t = 0; t < tokens; t++) {
        for (int64_t r = 0; r < rows; r++) {
            float acc = 0.0f;
            for (int64_t l = 0; l < nb; l++) {
                const block_q8_0 * x = &w[r * nb + l];
                const block_q8_0 * y = &a[t * nb + l];
                int32_t sum = 0;
                for (int i = 0; i < QK8_0; i++) {
                    sum += (int32_t) x->qs[i] * (int32_t) y->qs[i];
                }
                const float d = ref_fp16_to_fp32(x->d) * ref_fp16_to_fp32(y->d);
                acc = fmaf((float) sum, d, acc);
            }
            out[t * rows + r] = acc;
        }
    }
}

// Q8_0 FP-order discriminator (2026-11-08, review M1 of the paper-package review): the same data under two other FP
// orders, (1) unfused acc + sum * d (two roundings; volatile keeps GCC from contracting it) and (2) vec_dot q4_0's order
// fma(sum * d_w, d_a, acc). Info only, plus a guard: the Q8_0 cases must be able to tell the reference's order apart.
static uint64_t q8alt_diff[2], q8alt_out;
static void reference_q8_alt(const float * ref, const block_q8_0 * w, const block_q8_0 * a, int64_t rows, int64_t tokens,
                             int64_t nb) {
    for (int64_t t = 0; t < tokens; t++) {
        for (int64_t r = 0; r < rows; r++) {
            float acc1 = 0.0f, acc2 = 0.0f;
            for (int64_t l = 0; l < nb; l++) {
                const block_q8_0 * x = &w[r * nb + l];
                const block_q8_0 * y = &a[t * nb + l];
                int32_t sum = 0;
                for (int i = 0; i < QK8_0; i++) {
                    sum += (int32_t) x->qs[i] * (int32_t) y->qs[i];
                }
                const float dw = ref_fp16_to_fp32(x->d), da = ref_fp16_to_fp32(y->d);
                volatile float p = (float) sum * (dw * da);
                acc1 = acc1 + p;
                volatile float q = (float) sum * dw;
                acc2 = fmaf(q, da, acc2);
            }
            const float o = ref[t * rows + r];
            q8alt_diff[0] += memcmp(&acc1, &o, 4) != 0 && !(isnan(acc1) && isnan(o));
            q8alt_diff[1] += memcmp(&acc2, &o, 4) != 0 && !(isnan(acc2) && isnan(o));
            q8alt_out++;
        }
    }
}

// Q4_0 (2026-11-08): weights with random or extreme nibbles; reference written from the Q4_0 definition
// (value = nibble - 8, low nibbles = values 0-15, high nibbles = 16-31) in ggml_vec_dot_q4_0_q8_0's FP order:
// acc = fma(cvt(sum) * d_w, d_a, acc)
static void fill_blocks_q4(block_q4_0 * b, int64_t count, enum pattern p) {
    for (int64_t j = 0; j < count; j++) {
        b[j].d = random_scale(p);
        for (int i = 0; i < QK4_0 / 2; i++) {
            switch (p) {
                case P_MIN:       b[j].qs[i] = 0x00; break;  // all values -8
                case P_MAX:       b[j].qs[i] = 0xff; break;  // all values 7
                case P_ALTERNATE: b[j].qs[i] = ((i + j) & 1) ? 0xf0 : 0x0f; break;
                default:          b[j].qs[i] = (uint8_t) random_u32(); break;
            }
        }
    }
}

static void reference_q4(float * out, const block_q4_0 * w, const block_q8_0 * a, int64_t rows, int64_t tokens, int64_t nb) {
    for (int64_t t = 0; t < tokens; t++) {
        for (int64_t r = 0; r < rows; r++) {
            float acc = 0.0f;
            for (int64_t l = 0; l < nb; l++) {
                const block_q4_0 * x = &w[r * nb + l];
                const block_q8_0 * y = &a[t * nb + l];
                int32_t sum = 0;
                for (int i = 0; i < QK4_0 / 2; i++) {
                    sum += ((int32_t) (x->qs[i] & 0x0f) - 8) * (int32_t) y->qs[i];
                    sum += ((int32_t) (x->qs[i] >> 4) - 8) * (int32_t) y->qs[i + 16];
                }
                acc = fmaf((float) sum * ref_fp16_to_fp32(x->d), ref_fp16_to_fp32(y->d), acc);
            }
            out[t * rows + r] = acc;
        }
    }
}

// the same in the order of upstream's 16x1 q4_0 kernel: acc = fma(cvt(sum), d_w * d_a, acc), where the FP16 x FP16
// product is exact in FP32. Both orders agree whenever cvt(sum) * d_w is exact, i.e. for small |sum|.
static void reference_q4_x16(float * out, const block_q4_0 * w, const block_q8_0 * a, int64_t rows, int64_t tokens, int64_t nb) {
    for (int64_t t = 0; t < tokens; t++) {
        for (int64_t r = 0; r < rows; r++) {
            float acc = 0.0f;
            for (int64_t l = 0; l < nb; l++) {
                const block_q4_0 * x = &w[r * nb + l];
                const block_q8_0 * y = &a[t * nb + l];
                int32_t sum = 0;
                for (int i = 0; i < QK4_0 / 2; i++) {
                    sum += ((int32_t) (x->qs[i] & 0x0f) - 8) * (int32_t) y->qs[i];
                    sum += ((int32_t) (x->qs[i] >> 4) - 8) * (int32_t) y->qs[i + 16];
                }
                acc = fmaf((float) sum, ref_fp16_to_fp32(x->d) * ref_fp16_to_fp32(y->d), acc);
            }
            out[t * rows + r] = acc;
        }
    }
}

// high-|sum| data (review M1): activations |a| in [100, 127] with a sign per (block, position) shared by all tokens;
// weight nibbles 7 / -8 with the same sign (1 in 8 random), so |block sum| is ~2.5e4 and cvt(sum) * d_w rounds
static void fill_highsum(block_q4_0 * w, int64_t rows, block_q8_0 * a, int64_t tokens, int64_t nb) {
    uint32_t * sign = malloc((size_t) nb * sizeof(uint32_t));
    for (int64_t l = 0; l < nb; l++) sign[l] = random_u32();
    for (int64_t t = 0; t < tokens; t++) {
        for (int64_t l = 0; l < nb; l++) {
            block_q8_0 * y = &a[t * nb + l];
            y->d = random_scale(P_RANDOM);
            for (int i = 0; i < QK8_0; i++) {
                const int m = 100 + (int) (random_u32() % 28);
                y->qs[i] = (int8_t) (((sign[l] >> i) & 1) ? -m : m);
            }
        }
    }
    for (int64_t r = 0; r < rows; r++) {
        for (int64_t l = 0; l < nb; l++) {
            block_q4_0 * x = &w[r * nb + l];
            x->d = random_scale(P_RANDOM);
            uint8_t nib[QK4_0];
            for (int i = 0; i < QK4_0; i++) {
                nib[i] = (random_u32() % 8 == 0) ? (uint8_t) (random_u32() & 15) : ((sign[l] >> i) & 1) ? 0 : 15;
            }
            for (int i = 0; i < QK4_0 / 2; i++) x->qs[i] = (uint8_t) (nib[i] | (nib[i + 16] << 4));
        }
    }
    free(sign);
}

// ---------------------------------------------------------------------------------------
// guarded buffers: data ends at a PROT_NONE page, so any read or write past the end faults

struct guarded { char * mapping; size_t length; void * data; };

static struct guarded guarded_alloc(size_t size) {
    const size_t page    = (size_t) sysconf(_SC_PAGESIZE);
    const size_t payload = (size + page - 1) / page * page;
    const size_t length  = payload + 2 * page;
    char * base = mmap(NULL, length, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (base == MAP_FAILED || (payload && mprotect(base + page, payload, PROT_READ | PROT_WRITE) != 0)) {
        perror("mmap/mprotect");
        exit(2);
    }
    return (struct guarded) { base, length, base + page + payload - size };
}

static void guarded_free(struct guarded g) {
    munmap(g.mapping, g.length);
}

// ---------------------------------------------------------------------------------------
// comparison bookkeeping

struct stats { const char * name; uint64_t cases, outputs, mismatches; float max_rel; };

static struct stats st_vla    = { "vla_q8 (new)", 0, 0, 0, 0 };
static struct stats st_blk    = { "vla_q8 blocked", 0, 0, 0, 0 };
static struct stats st_m2     = { "vla_q8 gemv m2", 0, 0, 0, 0 };
static struct stats st_so     = { "vla_q8 sliceouter", 0, 0, 0, 0 };
static struct stats st_base   = { "vla_q8 E4 base", 0, 0, 0, 0 };
static struct stats st_pair   = { "vla_q8 gemv pair", 0, 0, 0, 0 };
static struct stats st_pair_x = { "pair, -128 acts", 0, 0, 0, 0 };  // precondition violated: info only
static struct stats st_x16    = { "ggml 16x1 repack", 0, 0, 0, 0 };
static struct stats st_vecdot = { "ggml vec_dot", 0, 0, 0, 0 };
static struct stats st_dot    = { "vla_q8 Zvqdotq", 0, 0, 0, 0 };  // HARNESS_DOT=1, needs a CPU with x-zvqdotq
static struct stats st_doth   = { "vla_q8 Zvqdotq h", 0, 0, 0, 0 };  // the same with FP16 weight scales (2026-11-09)
static struct stats st_q4     = { "vla Q4_0 blocked", 0, 0, 0, 0 };
static struct stats st_vdq4   = { "ggml vec_dot q4_0", 0, 0, 0, 0 };
// FP-order check (review M1): high-|sum| Q4_0 cases; 16x1 q4_0 compared with both references (info only)
static struct stats st_q4hs   = { "Q4_0 high-sum", 0, 0, 0, 0 };
// FP16-scale layouts (2026-11-08): same cases and switches as the FP32-scale kernels above
static struct stats st_blkh   = { "blocked, FP16 sc.", 0, 0, 0, 0 };
static struct stats st_q4h    = { "Q4_0, FP16 sc.", 0, 0, 0, 0 };
static struct stats st_q4hsh  = { "Q4_0 hi-sum FP16", 0, 0, 0, 0 };
static struct stats st_vdq4hs = { "vec_dot q4 hi-sum", 0, 0, 0, 0 };
static struct stats st_refdif = { "ref vs ref_16x1", 0, 0, 0, 0 };
static struct stats st_x16vd  = { "16x1 q4 vs ref", 0, 0, 0, 0 };
static struct stats st_x16o   = { "16x1 q4 vs ref16", 0, 0, 0, 0 };
static int          run_dot;
static unsigned case_number;

static uint64_t compare(struct stats * st, const float * got, const float * ref, int64_t n) {
    uint64_t bad = 0;
    for (int64_t i = 0; i < n; i++) {
        if (memcmp(&got[i], &ref[i], sizeof(float)) != 0) {
            bad++;
            const float rel = fabsf(got[i] - ref[i]) / fmaxf(fabsf(ref[i]), 1e-30f);
            if (!(rel <= st->max_rel)) {
                st->max_rel = isnan(rel) ? INFINITY : rel;
            }
        }
    }
    st->cases++;
    st->outputs += (uint64_t) n;
    st->mismatches += bad;
    return bad;
}

typedef void (*kernel_fn)(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);

// gemm for 4-token groups, gemv for the remaining tokens (as llama.cpp splits them)
static void run_vla(struct stats * st, kernel_fn gemm, kernel_fn gemv, const void * wr, const vla_block_q8_0x4 * x4,
                    const block_q8_0 * a, float * out, const float * ref, int64_t rows, int64_t k, int64_t tokens,
                    enum pattern p) {
    const int64_t nb = k / QK8_0;
    const int64_t nr4 = tokens - tokens % 4;
    for (int64_t i = 0; i < rows * tokens; i++) out[i] = NAN;
    if (nr4 > 0) {
        gemm((int) k, out, (size_t) rows, wr, x4, (int) nr4, (int) rows);
    }
    for (int64_t t = nr4; t < tokens; t++) {
        gemv((int) k, out + t * rows, (size_t) rows, wr, a + t * nb, 1, (int) rows);
    }
    const uint64_t bad = compare(st, out, ref, rows * tokens);
    if (bad) {
        fprintf(stderr, "FAIL %s case=%u rows=%" PRId64 " k=%" PRId64 " tokens=%" PRId64 " pattern=%s mismatches=%" PRIu64 "\n",
                st->name, case_number, rows, k, tokens, pattern_names[p], bad);
        for (int64_t i = 0, shown = 0; i < rows * tokens && shown < 5; i++) {
            if (memcmp(&out[i], &ref[i], sizeof(float))) {
                fprintf(stderr, "  token=%" PRId64 " row=%" PRId64 " got=%.9g ref=%.9g\n", i / rows, i % rows, out[i], ref[i]);
                shown++;
            }
        }
    }
}

// gemv only, for the tokens after the last 4-token group: a = their blocks, ref = reference rows
// of those tokens
static void run_gemv(struct stats * st, kernel_fn gemv, const void * wr, const block_q8_0 * a, float * out,
                     const float * ref, int64_t rows, int64_t k, int64_t tail, enum pattern p) {
    const int64_t nb = k / QK8_0;
    for (int64_t i = 0; i < rows * tail; i++) out[i] = NAN;
    for (int64_t t = 0; t < tail; t++) {
        gemv((int) k, out + t * rows, (size_t) rows, wr, a + t * nb, 1, (int) rows);
    }
    const uint64_t bad = compare(st, out, ref, rows * tail);
    if (bad && st != &st_pair_x) {
        fprintf(stderr, "FAIL %s case=%u rows=%" PRId64 " k=%" PRId64 " tail=%" PRId64 " pattern=%s mismatches=%" PRIu64 "\n",
                st->name, case_number, rows, k, tail, pattern_names[p], bad);
    }
}

static int run_x16;  // whether the Nx1 baseline is valid on this build/VLEN (N = 16 upstream; 8/16/32/64 with PR #20723)
static int    xn = 16;  // rows per Nx1 block = VLEN / 16
static nx1_fn x_gemm8, x_gemv8, x_gemm4, x_gemv4;

static void check_case(int64_t rows, int64_t k, int64_t tokens, enum pattern p) {
    const int64_t nb = k / QK8_0;
    const int64_t nr4 = tokens - tokens % 4;
    case_number++;

    block_q8_0 * w = malloc((size_t) (rows * nb) * sizeof(block_q8_0));
    block_q8_0 * a = malloc((size_t) (tokens * nb) * sizeof(block_q8_0));
    float * ref    = malloc((size_t) (rows * tokens) * sizeof(float));
    fill_blocks(w, rows * nb, p);
    fill_blocks(a, tokens * nb, p);
    reference(ref, w, a, rows, tokens, nb);
    reference_q8_alt(ref, w, a, rows, tokens, nb);

    // activations: 4-token groups for gemm, plain blocks (guarded) for gemv tails and vec_dot
    struct guarded ga  = guarded_alloc((size_t) (tokens * nb) * sizeof(block_q8_0));
    struct guarded gx4 = guarded_alloc((size_t) ((nr4 / 4) * nb) * sizeof(vla_block_q8_0x4));
    memcpy(ga.data, a, (size_t) (tokens * nb) * sizeof(block_q8_0));
    vla_block_q8_0x4 * x4 = gx4.data;
    for (int64_t y = 0; y < nr4 / 4; y++) {
        for (int64_t l = 0; l < nb; l++) {
            for (int t = 0; t < 4; t++) {
                const block_q8_0 * src = &a[(y * 4 + t) * nb + l];
                x4[y * nb + l].d[t] = src->d;
                for (int i = 0; i < QK8_0; i++) {
                    x4[y * nb + l].qs[i * 4 + t] = src->qs[i];
                }
            }
        }
    }

    // output with a sentinel, so unwritten values are caught too
    struct guarded go = guarded_alloc((size_t) (rows * tokens) * sizeof(float));
    float * out = go.data;

    // --- new kernel (C), its cache-blocked version, and C's LMUL 2 gemv and the E4 kernel kept for ablation
    struct guarded gw = guarded_alloc((size_t) ((rows / VLA_ROWS) * nb) * sizeof(vla_block_q8_0x64));
    vla_repack_q8_0(gw.data, w, rows, k);
    struct guarded gwh = guarded_alloc((size_t) ((rows / VLA_ROWS) * nb) * sizeof(vla_block_q8_0x64h));
    vla_repack_q8_0_h(gwh.data, w, rows, k);
    run_vla(&st_vla, vla_gemm_q8_0_q8_0, vla_gemv_q8_0_q8_0, gw.data, x4, ga.data, out, ref, rows, k, tokens, p);
    // blocked: default sizes; tiny caches (1 k-block per chunk, 1 token group per block); a middle
    // setting (3 k-blocks per chunk at the L1/4 rule, token blocks of 32768 / (nb * 136) groups) for
    // partial chunks; each under all three token rules (the cost rule usually turns small blocks off;
    // rule 2 drops k-chunks when a row group fits in L2/2 and splits tokens into equal blocks)
    static const size_t cache_cfg[][2] = { { 32 << 10, 512 << 10 }, { 1, 1 }, { 3 * 4 * (2304 + 136), 64 << 10 } };
    // rule 3 here = rule 2 with private partial sums (vla_q8_set_psum_private); rules 4 and 5 = rules 2 and 3 with
    // wide slices (vla_q8_set_wide, 2026-11-08)
    for (int rule = 0; rule <= 5; rule++) {
        vla_q8_set_token_rule(rule < 2 ? rule : 2);
        vla_q8_set_psum_private(rule == 3 || rule == 5);
        vla_q8_set_wide(rule >= 4);
        for (size_t c = 0; c < sizeof(cache_cfg) / sizeof(cache_cfg[0]); c++) {
            vla_q8_set_cache(cache_cfg[c][0], cache_cfg[c][1]);
            run_vla(&st_blk, vla_gemm_q8_0_q8_0_blocked, vla_gemv_q8_0_q8_0_blocked, gw.data, x4, ga.data, out, ref, rows, k, tokens, p);
            run_vla(&st_blkh, vla_gemm_q8_0_q8_0_blocked_h, vla_gemv_q8_0_q8_0_blocked_h, gwh.data, x4, ga.data, out, ref, rows, k, tokens, p);
        }
    }
    guarded_free(gwh);
    vla_q8_set_token_rule(1);
    vla_q8_set_psum_private(0);
    vla_q8_set_wide(0);
    vla_q8_set_cache(32 << 10, 512 << 10);
    run_vla(&st_m2, vla_gemm_q8_0_q8_0, vla_gemv_q8_0_q8_0_m2, gw.data, x4, ga.data, out, ref, rows, k, tokens, p);
    run_vla(&st_so, vla_gemm_q8_0_q8_0_sliceouter, vla_gemv_q8_0_q8_0_blocked, gw.data, x4, ga.data, out, ref, rows, k, tokens, p);
    run_vla(&st_base, vla_gemm_q8_0_q8_0_base, vla_gemv_q8_0_q8_0_base, gw.data, x4, ga.data, out, ref, rows, k, tokens, p);

    // Q4_0 kernels (2026-11-08): weights from the same RNG position, restored afterwards so the other cases keep their
    // data; blocked gemm + gemv under rules 2 / 2 + private sums, three cache settings, narrow and wide slices
    {
        const uint32_t saved = state;
        block_q4_0 * w4    = malloc((size_t) (rows * nb) * sizeof(block_q4_0));
        float *      ref4  = malloc((size_t) (rows * tokens) * sizeof(float));
        fill_blocks_q4(w4, rows * nb, p);
        state = saved;
        reference_q4(ref4, w4, a, rows, tokens, nb);
        struct guarded gw4 = guarded_alloc((size_t) ((rows / VLA_ROWS) * nb) * sizeof(vla_block_q4_0x64));
        vla_repack_q4_0(gw4.data, w4, rows, k);
        struct guarded gw4h = guarded_alloc((size_t) ((rows / VLA_ROWS) * nb) * sizeof(vla_block_q4_0x64h));
        vla_repack_q4_0_h(gw4h.data, w4, rows, k);
        vla_q8_set_token_rule(2);
        for (int v = 0; v < 8; v++) {  // private sums x wide x int16 accumulation
            vla_q8_set_psum_private(v & 1);
            vla_q8_set_wide((v >> 1) & 1);
            vla_q4_set_acc16(v >> 2);
            for (size_t c = 0; c < sizeof(cache_cfg) / sizeof(cache_cfg[0]); c++) {
                vla_q8_set_cache(cache_cfg[c][0], cache_cfg[c][1]);
                run_vla(&st_q4, vla_gemm_q4_0_q8_0_blocked, vla_gemv_q4_0_q8_0_blocked, gw4.data, x4, ga.data, out, ref4, rows, k, tokens, p);
                run_vla(&st_q4h, vla_gemm_q4_0_q8_0_blocked_h, vla_gemv_q4_0_q8_0_blocked_h, gw4h.data, x4, ga.data, out, ref4, rows, k, tokens, p);
            }
        }
        guarded_free(gw4h);
        vla_q8_set_token_rule(1);
        vla_q8_set_psum_private(0);
        vla_q8_set_wide(0);
        vla_q4_set_acc16(0);
        vla_q8_set_cache(32 << 10, 512 << 10);
        for (int64_t t = 0; t < tokens; t++) {
            for (int64_t r = 0; r < rows; r++) {
                ggml_vec_dot_q4_0_q8_0((int) k, &out[t * rows + r], 0, &w4[r * nb], 0, (block_q8_0 *) ga.data + t * nb, 0, 1);
            }
        }
        compare(&st_vdq4, out, ref4, rows * tokens);
        guarded_free(gw4);
        free(ref4);
        free(w4);
    }

    // Zvqdotq kernels (2026-11-08): dot weight layout, activations in llama.cpp's 4x4 layout (qs[g*16 + t*4 + q] =
    // value 4g+q of token t); blocked gemm under rules 2 / 2 + private sums and all three cache settings
    if (run_dot) {
        struct guarded gwd = guarded_alloc((size_t) ((rows / VLA_ROWS) * nb) * sizeof(vla_block_q8_0x64));
        vla_repack_q8_0_dot(gwd.data, w, rows, k);
        // the same with FP16 weight scales (2026-11-09)
        struct guarded gwdh = guarded_alloc((size_t) ((rows / VLA_ROWS) * nb) * sizeof(vla_block_q8_0x64h));
        vla_repack_q8_0_dot_h(gwdh.data, w, rows, k);
        struct guarded gx44 = guarded_alloc((size_t) ((nr4 / 4) * nb) * sizeof(vla_block_q8_0x4));
        vla_block_q8_0x4 * x44 = gx44.data;
        for (int64_t y = 0; y < nr4 / 4; y++) {
            for (int64_t l = 0; l < nb; l++) {
                for (int t = 0; t < 4; t++) {
                    const block_q8_0 * src = &a[(y * 4 + t) * nb + l];
                    x44[y * nb + l].d[t] = src->d;
                    for (int i = 0; i < QK8_0; i++) {
                        x44[y * nb + l].qs[(i / 4) * 16 + t * 4 + i % 4] = src->qs[i];
                    }
                }
            }
        }
        vla_q8_set_dot(1);
        vla_q8_set_token_rule(2);
        for (int priv = 0; priv <= 1; priv++) {
            vla_q8_set_psum_private(priv);
            for (size_t c = 0; c < sizeof(cache_cfg) / sizeof(cache_cfg[0]); c++) {
                vla_q8_set_cache(cache_cfg[c][0], cache_cfg[c][1]);
                run_vla(&st_dot, vla_gemm_q8_0_q8_0_blocked, vla_gemv_q8_0_q8_0_dot, gwd.data, x44, ga.data, out, ref, rows, k, tokens, p);
                run_vla(&st_doth, vla_gemm_q8_0_q8_0_blocked_hd, vla_gemv_q8_0_q8_0_dot_h, gwdh.data, x44, ga.data, out, ref, rows, k, tokens, p);
            }
        }
        guarded_free(gwdh);
        vla_q8_set_dot(0);
        vla_q8_set_token_rule(1);
        vla_q8_set_psum_private(0);
        vla_q8_set_cache(32 << 10, 512 << 10);
        guarded_free(gx44);
        guarded_free(gwd);
    }

    // pair gemv: needs activations in [-127, 127] (what llama.cpp's quantizers produce, E5), so it
    // is checked on a copy with -128 -> -127 and its own reference; weights keep -128 (all-128 gives
    // the worst case 2 * 128 * 127). On the raw activations it may overflow: counted, not a failure.
    if (tokens > nr4) {
        const int64_t tail = tokens - nr4;
        block_q8_0 * ac    = malloc((size_t) (tokens * nb) * sizeof(block_q8_0));
        float *      ref_c = malloc((size_t) (rows * tokens) * sizeof(float));
        memcpy(ac, a, (size_t) (tokens * nb) * sizeof(block_q8_0));
        for (int64_t j = 0; j < tokens * nb; j++) {
            for (int i = 0; i < QK8_0; i++) ac[j].qs[i] = ac[j].qs[i] == -128 ? -127 : ac[j].qs[i];
        }
        reference(ref_c, w, ac, rows, tokens, nb);
        struct guarded gc = guarded_alloc((size_t) (tail * nb) * sizeof(block_q8_0));
        memcpy(gc.data, ac + nr4 * nb, (size_t) (tail * nb) * sizeof(block_q8_0));
        // only the gemv tokens: gemm is not part of this variant; default and middle cache setting
        // (k-chunks of nb and of 3 blocks)
        for (size_t c = 0; c < sizeof(cache_cfg) / sizeof(cache_cfg[0]); c++) {
            vla_q8_set_cache(cache_cfg[c][0], cache_cfg[c][1]);
            run_gemv(&st_pair, vla_gemv_q8_0_q8_0_pair, gw.data, gc.data, out, ref_c + nr4 * rows, rows, k, tail, p);
        }
        memcpy(gc.data, a + nr4 * nb, (size_t) (tail * nb) * sizeof(block_q8_0));
        run_gemv(&st_pair_x, vla_gemv_q8_0_q8_0_pair, gw.data, gc.data, out, ref + nr4 * rows, rows, k, tail, p);
        vla_q8_set_cache(32 << 10, 512 << 10);
        guarded_free(gc);
        free(ac);
        free(ref_c);
    }
    guarded_free(gw);

    // --- llama.cpp repack 16x1 (only where llama.cpp itself would use it)
    if (run_x16) {
        // block<8, N>: ggml_half d[N] then int8 qs[32 * N], qs[i * N + r] = value i of row r (make_block_q8_0xMx1)
        const size_t bsz = (size_t) xn * 2 + (size_t) QK8_0 * xn;
        struct guarded gb = guarded_alloc((size_t) ((rows / xn) * nb) * bsz);
        for (int64_t g = 0; g < rows / xn; g++) {
            for (int64_t l = 0; l < nb; l++) {
                char * blk = (char *) gb.data + (size_t) (g * nb + l) * bsz;
                for (int r = 0; r < xn; r++) {
                    const block_q8_0 * src = &w[(g * xn + r) * nb + l];
                    memcpy(blk + 2 * r, &src->d, 2);
                    for (int i = 0; i < QK8_0; i++) {
                        ((int8_t *) (blk + 2 * xn))[i * xn + r] = src->qs[i];
                    }
                }
            }
        }
        for (int64_t i = 0; i < rows * tokens; i++) out[i] = NAN;
        if (nr4 > 0) {
            x_gemm8((int) k, out, (size_t) rows, gb.data, x4, (int) nr4, (int) rows);
        }
        for (int64_t t = nr4; t < tokens; t++) {
            x_gemv8((int) k, out + t * rows, (size_t) rows, gb.data, (block_q8_0 *) ga.data + t * nb, 1, (int) rows);
        }
        compare(&st_x16, out, ref, rows * tokens);
        guarded_free(gb);
    }

    // --- llama.cpp vec_dot, one row x one token per call, as the fallback path does
    for (int64_t t = 0; t < tokens; t++) {
        for (int64_t r = 0; r < rows; r++) {
            ggml_vec_dot_q8_0_q8_0((int) k, &out[t * rows + r], 0, &w[r * nb], 0, (block_q8_0 *) ga.data + t * nb, 0, 1);
        }
    }
    compare(&st_vecdot, out, ref, rows * tokens);

    guarded_free(go);
    guarded_free(gx4);
    guarded_free(ga);
    free(ref);
    free(a);
    free(w);
}

// Q4_0 FP-order check (review M1): ours (all 8 variants x 3 cache settings) and vec_dot q4_0 must equal the
// vec_dot-order reference; the two references must differ on high-sum data (else the test cannot see FP order);
// upstream 16x1 q4_0 (VLEN 256 + Zvfh build) is compared with both references, as information
static void check_q4_fporder(int64_t rows, int64_t k, int64_t tokens, enum pattern p) {
    const int64_t nb = k / QK8_0;
    const int64_t nr4 = tokens - tokens % 4;
    case_number++;
    block_q4_0 * w4  = malloc((size_t) (rows * nb) * sizeof(block_q4_0));
    block_q8_0 * a   = malloc((size_t) (tokens * nb) * sizeof(block_q8_0));
    float *      ref = malloc((size_t) (rows * tokens) * sizeof(float));
    float *      r16 = malloc((size_t) (rows * tokens) * sizeof(float));
    if (p == P_HIGHSUM) {
        fill_highsum(w4, rows, a, tokens, nb);
    } else {
        fill_blocks_q4(w4, rows * nb, p);
        fill_blocks(a, tokens * nb, p);
    }
    reference_q4(ref, w4, a, rows, tokens, nb);
    reference_q4_x16(r16, w4, a, rows, tokens, nb);
    compare(&st_refdif, r16, ref, rows * tokens);

    struct guarded ga  = guarded_alloc((size_t) (tokens * nb) * sizeof(block_q8_0));
    struct guarded gx4 = guarded_alloc((size_t) ((nr4 / 4) * nb) * sizeof(vla_block_q8_0x4));
    memcpy(ga.data, a, (size_t) (tokens * nb) * sizeof(block_q8_0));
    vla_block_q8_0x4 * x4 = gx4.data;
    for (int64_t y = 0; y < nr4 / 4; y++) {
        for (int64_t l = 0; l < nb; l++) {
            for (int t = 0; t < 4; t++) {
                const block_q8_0 * src = &a[(y * 4 + t) * nb + l];
                x4[y * nb + l].d[t] = src->d;
                for (int i = 0; i < QK8_0; i++) x4[y * nb + l].qs[i * 4 + t] = src->qs[i];
            }
        }
    }
    struct guarded go = guarded_alloc((size_t) (rows * tokens) * sizeof(float));
    float * out = go.data;

    static const size_t cache_cfg[][2] = { { 32 << 10, 512 << 10 }, { 1, 1 }, { 3 * 4 * (2304 + 136), 64 << 10 } };
    struct guarded gw4 = guarded_alloc((size_t) ((rows / VLA_ROWS) * nb) * sizeof(vla_block_q4_0x64));
    vla_repack_q4_0(gw4.data, w4, rows, k);
    struct guarded gw4h = guarded_alloc((size_t) ((rows / VLA_ROWS) * nb) * sizeof(vla_block_q4_0x64h));
    vla_repack_q4_0_h(gw4h.data, w4, rows, k);
    vla_q8_set_token_rule(2);
    for (int v = 0; v < 8; v++) {
        vla_q8_set_psum_private(v & 1);
        vla_q8_set_wide((v >> 1) & 1);
        vla_q4_set_acc16(v >> 2);
        for (size_t c = 0; c < sizeof(cache_cfg) / sizeof(cache_cfg[0]); c++) {
            vla_q8_set_cache(cache_cfg[c][0], cache_cfg[c][1]);
            run_vla(&st_q4hs, vla_gemm_q4_0_q8_0_blocked, vla_gemv_q4_0_q8_0_blocked, gw4.data, x4, ga.data, out, ref, rows, k, tokens, p);
            run_vla(&st_q4hsh, vla_gemm_q4_0_q8_0_blocked_h, vla_gemv_q4_0_q8_0_blocked_h, gw4h.data, x4, ga.data, out, ref, rows, k, tokens, p);
        }
    }
    guarded_free(gw4h);
    vla_q8_set_token_rule(1);
    vla_q8_set_psum_private(0);
    vla_q8_set_wide(0);
    vla_q4_set_acc16(0);
    vla_q8_set_cache(32 << 10, 512 << 10);
    guarded_free(gw4);

    for (int64_t t = 0; t < tokens; t++) {
        for (int64_t r = 0; r < rows; r++) {
            ggml_vec_dot_q4_0_q8_0((int) k, &out[t * rows + r], 0, &w4[r * nb], 0, (block_q8_0 *) ga.data + t * nb, 0, 1);
        }
    }
    compare(&st_vdq4hs, out, ref, rows * tokens);

    if (run_x16 && x_gemm4 && x_gemv4) {
        // block<4, N>: ggml_half d[N] then 16 * N nibble bytes, qs[i] = byte i / N of row i % N, ^ 0x88
        const size_t bsz = (size_t) xn * 2 + (size_t) QK4_0 / 2 * xn;
        struct guarded gb = guarded_alloc((size_t) ((rows / xn) * nb) * bsz);
        for (int64_t g = 0; g < rows / xn; g++) {
            for (int64_t l = 0; l < nb; l++) {
                char * blk = (char *) gb.data + (size_t) (g * nb + l) * bsz;
                for (int r = 0; r < xn; r++) memcpy(blk + 2 * r, &w4[(g * xn + r) * nb + l].d, 2);
                for (int i = 0; i < QK4_0 / 2 * xn; i++) {
                    ((uint8_t *) (blk + 2 * xn))[i] = w4[(g * xn + i % xn) * nb + l].qs[i / xn] ^ 0x88;
                }
            }
        }
        for (int64_t i = 0; i < rows * tokens; i++) out[i] = NAN;
        if (nr4 > 0) {
            x_gemm4((int) k, out, (size_t) rows, gb.data, x4, (int) nr4, (int) rows);
        }
        for (int64_t t = nr4; t < tokens; t++) {
            x_gemv4((int) k, out + t * rows, (size_t) rows, gb.data, (block_q8_0 *) ga.data + t * nb, 1, (int) rows);
        }
        compare(&st_x16vd, out, ref, rows * tokens);
        compare(&st_x16o, out, r16, rows * tokens);
        guarded_free(gb);
    }
    guarded_free(go);
    guarded_free(gx4);
    guarded_free(ga);
    free(r16);
    free(ref);
    free(a);
    free(w4);
}

// ---------------------------------------------------------------------------------------
// side checks

static int check_fp16(void) {
    int bad = 0;
    for (uint32_t h = 0; h < 0x10000; h++) {
        const float a = vla_fp16_to_fp32((ggml_half) h);
        const float b = ref_fp16_to_fp32((ggml_half) h);
        const float c = ggml_fp16_to_fp32((ggml_fp16_t) h);
        if (isnan(b)) {
            bad += !isnan(a) || !isnan(c);
        } else {
            bad += memcmp(&a, &b, 4) != 0 || memcmp(&b, &c, 4) != 0;
        }
    }
    printf("fp16->fp32: all 65536 inputs, kernel vs reference vs ggml: %s\n", bad ? "MISMATCH" : "identical");
    // in-register conversion of the FP16-scale kernels (2026-11-08): every bit of every result, NaN payloads included,
    // must equal the scalar conversion; inputs in an unaligned odd-length buffer so vl tails are exercised too
    static ggml_half hs[0x10000 + 1];
    static float     fs[0x10000 + 1];
    for (uint32_t h = 0; h < 0x10000; h++) hs[h + 1] = (ggml_half) h;
    vla_fp16_to_fp32_rvv(fs + 1, hs + 1, 0x10000);
    int rvv_bad = 0, rvv_infnan = 0;
    for (uint32_t h = 0; h < 0x10000; h++) {
        const float a = vla_fp16_to_fp32((ggml_half) h);
        const int   d = memcmp(&a, &fs[h + 1], 4) != 0;
        rvv_bad += d;
        rvv_infnan += d && ((h >> 10) & 0x1f) == 0x1f;
    }
    printf("fp16->fp32 in registers (FP16-scale kernels): all 65536 inputs, bitwise vs scalar: %d differ (%d of them "
           "inf/NaN)\n", rvv_bad, rvv_infnan);
    bad += rvv_bad;
    return bad;
}

static int check_supported(void) {
    const int64_t yes[][2] = { {64, 32}, {128, 896}, {896, 896}, {4864, 896}, {151936, 896}, {896, 4864} };
    const int64_t no[][2]  = { {16, 32}, {96, 896}, {65, 896}, {64, 33}, {0, 32}, {64, 0} };
    int bad = 0;
    for (size_t i = 0; i < sizeof(yes) / sizeof(yes[0]); i++) bad += !vla_q8_0_supported(yes[i][0], yes[i][1]);
    for (size_t i = 0; i < sizeof(no) / sizeof(no[0]); i++)   bad += vla_q8_0_supported(no[i][0], no[i][1]);
    printf("supported(): model shapes accepted, rows %% 64 != 0 rejected: %s\n", bad ? "WRONG" : "ok");
    return bad;
}

// informational: the repack path (4x1, scalar roundf) and the vec_dot path (RVV) quantize
// activations separately; any difference changes end-to-end results but not kernel results
static void check_quantizers(void) {
    if (!ggml_quantize_mat_q8_0_4x1) {
        printf("quantizers (info): no 4x1 quantizer in this build (no repack path)\n");
        return;
    }
    const int64_t k = 896, nb = k / QK8_0;
    float * x = malloc(4 * k * sizeof(float));
    block_q8_0 row[4 * 28];
    vla_block_q8_0x4 mat[28];
    uint64_t qs_diff = 0, d_diff = 0;
    for (int rep = 0; rep < 50; rep++) {
        for (int64_t i = 0; i < 4 * k; i++) {
            x[i] = ((int32_t) random_u32() / 2147483648.0f) * ((rep % 5) + 0.5f);
            if (rep % 7 == 0 && i % 33 == 0) x[i] = roundf(x[i] * 4) / 4;  // exact halves
        }
        for (int t = 0; t < 4; t++) quantize_row_q8_0(x + t * k, row + t * nb, k);
        ggml_quantize_mat_q8_0_4x1(x, mat, k);
        for (int64_t l = 0; l < nb; l++) {
            for (int t = 0; t < 4; t++) {
                d_diff += mat[l].d[t] != row[t * nb + l].d;
                for (int i = 0; i < QK8_0; i++) qs_diff += mat[l].qs[i * 4 + t] != row[t * nb + l].qs[i];
            }
        }
    }
    printf("quantizers (info): quantize_row_q8_0 vs quantize_mat_q8_0_4x1 on 50x4x896 values: "
           "%" PRIu64 " quant and %" PRIu64 " scale differences\n", qs_diff, d_diff);
    free(x);
}

static void report(const struct stats * s) {
    printf("  %-18s cases=%-5" PRIu64 " outputs=%-9" PRIu64 " not bit-identical=%-8" PRIu64 " max rel diff=%.3g\n",
           s->name, s->cases, s->outputs, s->mismatches, (double) s->max_rel);
}

int main(int argc, char ** argv) {
    (void) argv;
    if (argc != 1) {
        fprintf(stderr, "usage: harness\n");
        return 2;
    }
    ggml_cpu_init();
    run_dot = getenv("HARNESS_DOT") != NULL;
    const size_t vlen = __riscv_vlenb() * 8;
#if defined(BASE_ZVFH)
    const char * base = "default (Zvfh)";
#else
    const char * base = "nozvfh";
#endif
    // llama.cpp has the 16x1 kernels only in Zvfh builds and selects them only at VLEN 256
    xn = vlen / 16;
    switch (vlen) {
        case 128:  x_gemm8 = ggml_gemm_q8_0_8x1_q8_0;  x_gemv8 = ggml_gemv_q8_0_8x1_q8_0;  x_gemm4 = ggml_gemm_q4_0_8x1_q8_0;  x_gemv4 = ggml_gemv_q4_0_8x1_q8_0;  break;
        case 256:  x_gemm8 = ggml_gemm_q8_0_16x1_q8_0; x_gemv8 = ggml_gemv_q8_0_16x1_q8_0; x_gemm4 = ggml_gemm_q4_0_16x1_q8_0; x_gemv4 = ggml_gemv_q4_0_16x1_q8_0; break;
        case 512:  x_gemm8 = ggml_gemm_q8_0_32x1_q8_0; x_gemv8 = ggml_gemv_q8_0_32x1_q8_0; x_gemm4 = ggml_gemm_q4_0_32x1_q8_0; x_gemv4 = ggml_gemv_q4_0_32x1_q8_0; break;
        case 1024: x_gemm8 = ggml_gemm_q8_0_64x1_q8_0; x_gemv8 = ggml_gemv_q8_0_64x1_q8_0; x_gemm4 = ggml_gemm_q4_0_64x1_q8_0; x_gemv4 = ggml_gemv_q4_0_64x1_q8_0; break;
    }
    run_x16 = x_gemm8 && x_gemv8;
    if (run_x16) printf("Nx1 baseline: N = %d (%s)\n", xn, vlen == 256 ? "upstream 16x1 or PR #20723" : "PR #20723");
    printf("VLEN=%zu slice rows=%zu baseline build=%s seed=0x%08" PRIx32 "\n", vlen, vlen / 16, base, state);

    int bad = check_fp16() + check_supported();
    check_quantizers();
    state = UINT32_C(0x19b4a73d);  // same kernel cases whether or not the quantizer check ran

    // model shapes (Qwen2.5-0.5B: k 896/4864, rows 128..4864) and token tails 1..9, 128
    static const int64_t shapes[][3] = {
        {64, 32, 1}, {64, 32, 3}, {64, 32, 4}, {64, 32, 5}, {128, 64, 8}, {64, 896, 4},
        {128, 896, 5}, {896, 896, 9}, {64, 4864, 4}, {192, 4864, 7}, {4864, 896, 4},
        {128, 896, 128}, {896, 896, 128},
        // partial final token blocks at default sizes: rule 0 blocks 12+12+8 groups (+2 gemv
        // tokens); rule 1 blocks 68+7 groups (review R6); rule 2 at the middle setting 13+13+11
        {64, 4864, 130}, {64, 896, 302}, {64, 4864, 150},
    };
    for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); i++) {
        check_case(shapes[i][0], shapes[i][1], shapes[i][2], P_RANDOM);
    }
    for (int p = 1; p < P_COUNT; p++) {
        check_case(128, 96, 5, (enum pattern) p);
        check_case(64, 4864, 4, (enum pattern) p);
    }
    for (int i = 0; i < 200; i++) {
        const int64_t rows   = VLA_ROWS * (1 + random_u32() % 3);
        const int64_t k      = QK8_0 * (1 + random_u32() % 40);
        const int64_t tokens = 1 + random_u32() % 9;
        check_case(rows, k, tokens, (enum pattern) (random_u32() % P_COUNT));
    }

    // Q4_0 FP-order check (review M1), after all other cases so their data is unchanged: first plain random data
    // (where the two FP orders are expected to agree), then high-|sum| data
    const uint64_t refdif_rand0 = st_refdif.mismatches, refdif_out0 = st_refdif.outputs;
    static const int64_t fp_shapes[][3] = { {64, 896, 5}, {128, 896, 9}, {896, 896, 8}, {64, 4864, 4}, {192, 4864, 7} };
    for (size_t i = 0; i < sizeof(fp_shapes) / sizeof(fp_shapes[0]); i++) {
        check_q4_fporder(fp_shapes[i][0], fp_shapes[i][1], fp_shapes[i][2], P_RANDOM);
    }
    const uint64_t refdif_rand = st_refdif.mismatches - refdif_rand0, refdif_rand_out = st_refdif.outputs - refdif_out0;
    const uint64_t x16vd_rand = st_x16vd.mismatches, x16o_rand = st_x16o.mismatches;
    for (size_t i = 0; i < sizeof(fp_shapes) / sizeof(fp_shapes[0]); i++) {
        check_q4_fporder(fp_shapes[i][0], fp_shapes[i][1], fp_shapes[i][2], P_HIGHSUM);
    }

    printf("results vs independent reference (bit-identical required for all vla_q8 kernels):\n");
    report(&st_vla);
    report(&st_blk);
    report(&st_m2);
    report(&st_so);
    report(&st_base);
    report(&st_pair);
    printf("  (info) pair gemv on raw activations incl. -128 (precondition violated): %" PRIu64 " of %" PRIu64
           " outputs differ\n", st_pair_x.mismatches, st_pair_x.outputs);
    if (run_x16) report(&st_x16); else printf("  %-18s skipped (not built or not selected by llama.cpp here)\n", st_x16.name);
    report(&st_vecdot);
    report(&st_q4);
    report(&st_vdq4);
    bad += st_q4.mismatches != 0;
    bad += st_vdq4.mismatches != 0;
    report(&st_q4hs);
    report(&st_vdq4hs);
    printf("  (info) Q8_0 FP orders: reference (fma(sum, d_w*d_a)) vs unfused acc+sum*d differ in %" PRIu64 ", vs fma(sum*d_w, "
           "d_a) in %" PRIu64 " of %" PRIu64 " outputs (all Q8_0 cases)\n", q8alt_diff[0], q8alt_diff[1], q8alt_out);
    bad += q8alt_diff[0] == 0 || q8alt_diff[1] == 0;  // the Q8_0 cases must be able to see FP order
    report(&st_blkh);
    report(&st_q4h);
    report(&st_q4hsh);
    bad += st_blkh.mismatches != 0 || st_blkh.cases == 0;
    bad += st_q4h.mismatches != 0 || st_q4h.cases == 0;
    bad += st_q4hsh.mismatches != 0 || st_q4hsh.cases == 0;
    bad += st_q4hs.mismatches != 0;
    bad += st_vdq4hs.mismatches != 0;
    printf("  (info) Q4_0 FP orders vec_dot vs 16x1, references differ: random data %" PRIu64 " of %" PRIu64
           ", high-sum data %" PRIu64 " of %" PRIu64 " outputs\n", refdif_rand, refdif_rand_out,
           st_refdif.mismatches - refdif_rand, st_refdif.outputs - refdif_rand_out);
    bad += st_refdif.mismatches - refdif_rand == 0;  // the high-sum check must be able to see FP order
    if (st_x16o.cases) {
        printf("  (info) upstream 16x1 q4_0 differs from vec_dot-order ref: random %" PRIu64 ", high-sum %" PRIu64
               "; from 16x1-order ref: random %" PRIu64 ", high-sum %" PRIu64 " (outputs %" PRIu64 ")\n",
               x16vd_rand, st_x16vd.mismatches - x16vd_rand, x16o_rand, st_x16o.mismatches - x16o_rand, st_x16o.outputs);
    } else {
        printf("  (info) upstream 16x1 q4_0 skipped (not built or not selected by llama.cpp here)\n");
    }
    if (run_dot) report(&st_dot); else printf("  %-18s skipped (HARNESS_DOT unset)\n", st_dot.name);
    bad += st_dot.mismatches != 0;
    if (run_dot) report(&st_doth); else printf("  %-18s skipped (HARNESS_DOT unset)\n", st_doth.name);
    bad += st_doth.mismatches != 0;

    bad += st_vla.mismatches != 0;
    bad += st_blk.mismatches != 0;
    bad += st_m2.mismatches != 0;
    bad += st_so.mismatches != 0;
    bad += st_base.mismatches != 0;
    bad += st_pair.mismatches != 0;
    printf("%s: %u cases\n", bad ? "FAIL" : "PASS", case_number);
    return bad ? 1 : 0;
}
