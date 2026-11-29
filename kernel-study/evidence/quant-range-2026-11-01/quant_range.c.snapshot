// E5: do llama.cpp's activation quantizers ever emit -128 (or anything outside [-127, 127])?
//
// Both quantizers compute d = amax / 127, id = 1 / d, q = round(x * id) in FP32; they differ
// only in the rounding of ties (RVV vfncvt: to even; scalar 4x1: roundf, away from zero).
// Part 1 checks the rounding argument on every positive float amax (pure FP32 arithmetic,
// same operations as both quantizers). Parts 2-4 call the real compiled quantizers from the
// pinned libggml-cpu.a.
//
// usage: quant_range [part...]    parts: math binade edges ties special (default: all)
// Build: quant-range/build.sh. Run under qemu-riscv64 at any VLEN. Exit 1 on any violation.
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ggml.h"
#define GGML_COMMON_DECL_C
#include "ggml-common.h"

void ggml_cpu_init(void);
void quantize_row_q8_0(const float * x, void * y, int64_t k);
// exists only in Zvfh builds (repack path), hence weak
__attribute__((weak)) void ggml_quantize_mat_q8_0_4x1(const float * x, void * vy, int64_t k);

typedef struct {
    ggml_half d;
    int8_t    qs[QK8_0];
} q8_block;

typedef struct {
    ggml_half d[4];
    int8_t    qs[QK8_0 * 4];  // element i of row t at qs[i * 4 + t]
} q8_block_x4;

_Static_assert(sizeof(q8_block) == 34, "block_q8_0 layout");
_Static_assert(sizeof(q8_block_x4) == 136, "block_q8_0x4 layout");

static float from_bits(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static uint32_t to_bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static uint32_t state = UINT32_C(0x19b4a73d);

static uint32_t random_u32(void) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static int failures = 0;

// ---------------------------------------------------------------------------------------
// Part 1: for every positive finite amax, p = fl(amax * fl(1 / fl(amax / 127))) is the largest
// |x * id| in the block (rounding is monotone and |x| <= amax). q stays in [-127, 127] iff
// p < 127.5 (127.5 itself rounds to 128 under both tie rules).

static void part_math(void) {
    float pmax = 0.0f, pmin = INFINITY;
    uint32_t pmax_at = 0, pmin_at = 0;
    uint64_t finite = 0, id_inf = 0, d_zero = 0, above_127 = 0;
    uint32_t first_inf = 0, last_inf = 0;
    for (uint32_t u = 1; u < 0x7f800000u; u++) {
        volatile float a = from_bits(u);
        const float d = a / ((1 << 7) - 1);
        const float id = d ? 1.0f / d : 0.0f;
        if (d == 0.0f) { d_zero++; continue; }
        if (isinf(id)) {
            if (!id_inf) first_inf = u;
            last_inf = u;
            id_inf++;
            continue;
        }
        const float p = a * id;
        finite++;
        if (p > 127.0f) above_127++;
        if (p > pmax) { pmax = p; pmax_at = u; }
        if (p < pmin) { pmin = p; pmin_at = u; }
    }
    printf("math: %" PRIu64 " amax with finite id; p in [%.9g, %.9g] (at amax=%a / %a); "
           "%" PRIu64 " with p > 127\n", finite, (double) pmin, (double) pmax,
           (double) from_bits(pmin_at), (double) from_bits(pmax_at), above_127);
    printf("math: %" PRIu64 " amax with d == 0 (q all 0); %" PRIu64 " with id == inf, amax in [%a, %a]\n",
           d_zero, id_inf, (double) from_bits(first_inf), (double) from_bits(last_inf));
    if (pmax >= 127.5f) { printf("math: VIOLATION p >= 127.5\n"); failures++; }
}

// ---------------------------------------------------------------------------------------
// Parts 2-4: real quantizers. Each 4x32 batch is quantized by quantize_row_q8_0 (one block per
// row, RVV) and by ggml_quantize_mat_q8_0_4x1 (scalar, if present).

struct qstats {
    uint64_t values, out_of_range, minus128, row_vs_mat, scale_diff;
    int qmin, qmax;
};

static void qstats_init(struct qstats * s) { memset(s, 0, sizeof(*s)); s->qmin = 127; s->qmax = -127; }

static void note(struct qstats * s, int q) {
    s->values++;
    if (q < s->qmin) s->qmin = q;
    if (q > s->qmax) s->qmax = q;
    if (q == -128) s->minus128++;
    if (q < -127 || q > 127) s->out_of_range++;
}

static void quantize_batch(const float x[4][QK8_0], struct qstats * row_s, struct qstats * mat_s,
                           int8_t q_row[4][QK8_0], int8_t q_mat[4][QK8_0]) {
    q8_block row[4];
    for (int t = 0; t < 4; t++) quantize_row_q8_0(x[t], &row[t], QK8_0);
    for (int t = 0; t < 4; t++) {
        for (int i = 0; i < QK8_0; i++) {
            q_row[t][i] = row[t].qs[i];
            note(row_s, row[t].qs[i]);
        }
    }
    if (!ggml_quantize_mat_q8_0_4x1) return;
    q8_block_x4 mat;
    ggml_quantize_mat_q8_0_4x1(&x[0][0], &mat, QK8_0);
    for (int t = 0; t < 4; t++) {
        for (int i = 0; i < QK8_0; i++) {
            q_mat[t][i] = mat.qs[i * 4 + t];
            note(mat_s, q_mat[t][i]);
            row_s->row_vs_mat += q_mat[t][i] != q_row[t][i];
        }
        row_s->scale_diff += mat.d[t] != row[t].d;
    }
}

static void report(const char * part, const struct qstats * row_s, const struct qstats * mat_s) {
    printf("%s: quantize_row_q8_0 (RVV): %" PRIu64 " values, q in [%d, %d], -128: %" PRIu64
           ", outside [-127,127]: %" PRIu64 "\n", part, row_s->values, row_s->qmin, row_s->qmax,
           row_s->minus128, row_s->out_of_range);
    if (ggml_quantize_mat_q8_0_4x1) {
        printf("%s: quantize_mat_q8_0_4x1 (scalar): %" PRIu64 " values, q in [%d, %d], -128: %" PRIu64
               ", outside [-127,127]: %" PRIu64 "; differs from RVV in %" PRIu64 " values, %" PRIu64
               " scales\n", part, mat_s->values, mat_s->qmin, mat_s->qmax, mat_s->minus128,
               mat_s->out_of_range, row_s->row_vs_mat, row_s->scale_diff);
    } else {
        printf("%s: quantize_mat_q8_0_4x1 not in this build\n", part);
    }
    // finite inputs: both quantizers must agree on every scale
    if (row_s->out_of_range || mat_s->out_of_range || row_s->scale_diff) {
        printf("%s: VIOLATION\n", part);
        failures++;
    }
}

// one row per amax: the extremes -amax and +amax, values just inside, and random values in
// [-amax, amax] (so the block maximum is exactly amax)
static void fill_row(float * x, float a) {
    x[0] = -a;
    x[1] = a;
    x[2] = -nextafterf(a, 0.0f);
    x[3] = nextafterf(a, 0.0f);
    for (int i = 4; i < QK8_0; i++) {
        const float r = (int32_t) random_u32() / 2147483648.0f;  // [-1, 1)
        x[i] = a * r;
    }
}

// all amax with bit patterns in [lo, hi), four per batch
static void sweep(const char * part, uint32_t lo, uint32_t hi, int check_extremes) {
    struct qstats row_s, mat_s;
    qstats_init(&row_s);
    qstats_init(&mat_s);
    float x[4][QK8_0];
    int8_t q_row[4][QK8_0], q_mat[4][QK8_0];
    uint64_t not_127 = 0;
    for (uint32_t u = lo; u < hi; u += 4) {
        for (int t = 0; t < 4; t++) fill_row(x[t], from_bits(u + t < hi ? u + t : lo));
        quantize_batch(x, &row_s, &mat_s, q_row, q_mat);
        // with a finite, normal scale the extremes must map to exactly -127 and 127
        if (check_extremes) {
            for (int t = 0; t < 4; t++) not_127 += q_row[t][0] != -127 || q_row[t][1] != 127;
        }
    }
    report(part, &row_s, &mat_s);
    if (check_extremes) {
        printf("%s: rows where +-amax did not map to +-127: %" PRIu64 "\n", part, not_127);
        if (not_127) failures++;
    }
}

// Part 2: every amax in [1, 2). Scaling amax by 2^e scales d by 2^e and id by 2^-e exactly
// while d and id stay normal, so this binade stands for all of them.
static void part_binade(void) {
    sweep("binade [1,2)", to_bits(1.0f), to_bits(2.0f), 1);
}

// Part 4 (edges): smallest amax (d subnormal or zero, id possibly inf), largest binade
static void part_edges(void) {
    sweep("edges amax < 2^-120", 1, to_bits(0x1p-120f), 0);
    sweep("edges largest binade", to_bits(0x1p127f), 0x7f800000u, 1);
}

// Part 3: exact ties. amax = 127 * 2^e gives d = 2^e, id = 2^-e exactly, so x = (n + 0.5) * 2^e
// makes x * id an exact tie for every n in [-127, 126]. The scalar and RVV rules must differ
// on odd/even n but both stay in range.
static void part_ties(void) {
    struct qstats row_s, mat_s;
    qstats_init(&row_s);
    qstats_init(&mat_s);
    float x[4][QK8_0];
    int8_t q_row[4][QK8_0], q_mat[4][QK8_0];
    uint64_t ties = 0, expected_bad = 0;
    for (int e = -100; e <= 100; e += 10) {
        const float s = ldexpf(1.0f, e);
        for (int n0 = -127; n0 <= 126; n0 += 4 * (QK8_0 - 1)) {
            for (int t = 0; t < 4; t++) {
                x[t][0] = 127.0f * s;  // sets amax; other elements stay below it
                for (int i = 1; i < QK8_0; i++) {
                    const int n = n0 + t * (QK8_0 - 1) + (i - 1);
                    x[t][i] = n <= 126 ? (n + 0.5f) * s : 0.0f;
                }
            }
            quantize_batch(x, &row_s, &mat_s, q_row, q_mat);
            for (int t = 0; t < 4; t++) {
                for (int i = 1; i < QK8_0; i++) {
                    const int n = n0 + t * (QK8_0 - 1) + (i - 1);
                    if (n > 126) continue;
                    ties++;
                    const float h = n + 0.5f;
                    expected_bad += q_row[t][i] != (int) rintf(h) ||
                                    (ggml_quantize_mat_q8_0_4x1 && q_mat[t][i] != (int) roundf(h));
                }
            }
        }
    }
    report("ties", &row_s, &mat_s);
    printf("ties: %" PRIu64 " exact ties; results not matching (RVV = to even, scalar = away from zero): %" PRIu64 "\n",
           ties, expected_bad);
    if (expected_bad) failures++;
}

// Part 4 (special): non-finite inputs. Not produced by a healthy model; recorded so the
// contract of the int16 kernel can name them.
static void part_special(void) {
    const struct { const char * name; float v; } cases[] = {
        { "+inf", INFINITY }, { "-inf", -INFINITY }, { "nan", NAN }, { "-nan", -NAN },
    };
    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
        float x[4][QK8_0];
        int8_t q_row[4][QK8_0], q_mat[4][QK8_0];
        struct qstats row_s, mat_s;
        qstats_init(&row_s);
        qstats_init(&mat_s);
        for (int t = 0; t < 4; t++) {
            for (int i = 0; i < QK8_0; i++) x[t][i] = (i % 3 - 1) * 0.5f;  // -0.5, 0, 0.5
        }
        x[0][0] = cases[c].v;          // first element
        x[1][QK8_0 - 1] = cases[c].v;  // last element (reduction order may matter)
        x[2][5] = cases[c].v;
        x[3][5] = cases[c].v;
        x[3][6] = -1.0f;
        quantize_batch(x, &row_s, &mat_s, q_row, q_mat);
        printf("special %-4s: RVV q[0..3] = %d %d %d %d, -128: %" PRIu64 "; scalar q[0..3] = ",
               cases[c].name, q_row[0][0], q_row[0][1], q_row[0][2], q_row[0][3], row_s.minus128);
        if (ggml_quantize_mat_q8_0_4x1) {
            printf("%d %d %d %d, -128: %" PRIu64 "; scales differ in %" PRIu64 "/4 rows\n", q_mat[0][0], q_mat[0][1],
                   q_mat[0][2], q_mat[0][3], mat_s.minus128, row_s.scale_diff);
        } else {
            printf("n/a\n");
        }
    }
}

int main(int argc, char ** argv) {
    ggml_cpu_init();
    const struct { const char * name; void (*fn)(void); } parts[] = {
        { "math", part_math }, { "binade", part_binade }, { "edges", part_edges },
        { "ties", part_ties }, { "special", part_special },
    };
    for (size_t p = 0; p < sizeof(parts) / sizeof(parts[0]); p++) {
        int run = argc == 1;
        for (int i = 1; i < argc; i++) run |= strcmp(argv[i], parts[p].name) == 0;
        if (run) { parts[p].fn(); fflush(stdout); }
    }
    printf("%s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
