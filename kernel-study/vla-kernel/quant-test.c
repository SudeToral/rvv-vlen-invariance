// RVV 4x1 / 4x4 activation quantizers (fork, 2026-11-08) vs llama.cpp's scalar generic versions, byte for byte
// (scales and values), on random data over many magnitudes, exact ties (x * id = n + 0.5), scales d that are exact
// FP16 rounding ties (round-half-even vs other modes differ there), zero, subnormal and signed-zero blocks; generic is
// run before and after the RVV call, and frm must be unchanged by every call. Both versions come from the same fork libggml-cpu.a. Exit 1 on any difference.
// Build and run: vla-kernel/quant-test.sh (inside the VM).
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <riscv_vector.h>

void ggml_cpu_init(void);
void ggml_quantize_mat_q8_0_4x1(const float * x, void * vy, int64_t k);
void ggml_quantize_mat_q8_0_4x1_generic(const float * x, void * vy, int64_t k);
void ggml_quantize_mat_q8_0_4x4(const float * x, void * vy, int64_t k);
void ggml_quantize_mat_q8_0_4x4_generic(const float * x, void * vy, int64_t k);

static uint32_t state = UINT32_C(0x19b4a73d);

static uint32_t random_u32(void) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static float random_unit(void) { return (int32_t) random_u32() / 2147483648.0f; }

enum kind { K_RANDOM, K_TIES, K_TIES_HALF, K_ZERO, K_SUBNORMAL, K_SIGNED_ZERO, K_ONE_BIG, K_FP16_TIE, K_COUNT };
static const char * kind_names[K_COUNT] = { "random", "ties(d=1)", "ties(d=1/2)", "zero", "subnormal", "signed-zero", "one-big", "fp16-tie-d" };

// one 32-value block of row r
static void fill_block(float * b, enum kind kd) {
    const float scale = ldexpf(1.0f, (int) (random_u32() % 200) - 100);  // 2^-100 .. 2^99
    for (int j = 0; j < 32; j++) {
        switch (kd) {
            case K_RANDOM:      b[j] = random_unit() * scale; break;
            // amax 127 -> d = 1, id = 1: x = n + 0.5 is an exact tie
            case K_TIES:        b[j] = (float) ((int) (random_u32() % 254) - 127) + ((j & 1) ? 0.5f : 0.0f); break;
            // amax 63.5 -> d = 0.5, id = 2: x * 2 = n + 0.5
            case K_TIES_HALF:   b[j] = ((float) ((int) (random_u32() % 254) - 127) + 0.5f) * 0.5f; break;
            case K_ZERO:        b[j] = 0.0f; break;
            case K_SUBNORMAL:   b[j] = ldexpf(random_unit(), -130); break;
            case K_SIGNED_ZERO: b[j] = (random_u32() & 1) ? -0.0f : 0.0f; break;
            case K_ONE_BIG:     b[j] = (j == (int) (random_u32() % 32)) ? 1e30f : random_unit(); break;
            case K_FP16_TIE:    b[j] = random_unit(); break;
            default: break;
        }
    }
    if (kd == K_TIES) b[random_u32() % 32] = 127.0f;
    if (kd == K_TIES_HALF) b[random_u32() % 32] = (random_u32() & 1) ? 63.5f : -63.5f;
    if (kd == K_FP16_TIE) {
        // d = (2^10 + m + 1/2) * 2^(e - 10): 12 significant bits, halfway between two FP16 values (normal for
        // e >= -14, subnormal FP16 below); amax = 127 * d is exact and amax / 127 gives d back
        float d;
        do {
            const int e = (int) (random_u32() % 30) - 20;
            d = ldexpf(1024.0f + (float) (random_u32() % 1024) + 0.5f, e - 10);
        } while ((127.0f * d) / 127.0f != d);
        const float amax = 127.0f * d;
        for (int j = 0; j < 32; j++) b[j] *= amax;
        b[random_u32() % 32] = (random_u32() & 1) ? amax : -amax;
    }
}

// negative control: the fork's RVV 4x1 code with round-to-nearest-even (rm 0) instead of rm 4; must differ on ties
static vint8m2_t row_rne(const float * x, uint8_t * d_out) {
    const size_t vl = __riscv_vsetvl_e32m8(32);
    const vfloat32m8_t v = __riscv_vle32_v_f32m8(x, vl);
    const float amax = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m8_f32m1(__riscv_vfabs_v_f32m8(v, vl), __riscv_vfmv_s_f_f32m1(0.0f, 1), vl));
    const float d = amax / 127.0f, id = d ? 1.0f / d : 0.0f;
    const _Float16 h = (_Float16) d;
    memcpy(d_out, &h, 2);
    return __riscv_vncvt_x_x_w_i8m2(__riscv_vfncvt_x_f_w_i16m4_rm(__riscv_vfmul_vf_f32m8(v, id, vl), 0, vl), vl);
}

static void quantize_4x1_rne(const float * x, uint8_t * y, int64_t k) {
    for (int64_t i = 0; i < k / 32; i++) {
        uint8_t * b = y + i * 136;
        const vint8m2_t q0 = row_rne(x + 0 * k + i * 32, b + 0), q1 = row_rne(x + 1 * k + i * 32, b + 2);
        const vint8m2_t q2 = row_rne(x + 2 * k + i * 32, b + 4), q3 = row_rne(x + 3 * k + i * 32, b + 6);
        __riscv_vsseg4e8_v_i8m2x4((int8_t *) b + 8, __riscv_vcreate_v_i8m2x4(q0, q1, q2, q3), __riscv_vsetvl_e8m2(32));
    }
}

static unsigned read_frm(void) {
    unsigned r;
    __asm__ volatile ("frrm %0" : "=r"(r));
    return r;
}

// info: the first version of the fork helper (static rounding mode rm 4); GCC may schedule other FP ops into its
// changed-frm window, so it can differ on FP16-tie scales depending on code layout
static vint8m2_t row_rm4(const float * x, uint8_t * d_out) {
    const size_t vl = __riscv_vsetvl_e32m8(32);
    const vfloat32m8_t v = __riscv_vle32_v_f32m8(x, vl);
    const float amax = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m8_f32m1(__riscv_vfabs_v_f32m8(v, vl), __riscv_vfmv_s_f_f32m1(0.0f, 1), vl));
    const float d = amax / 127.0f, id = d ? 1.0f / d : 0.0f;
    const _Float16 h = (_Float16) d;
    memcpy(d_out, &h, 2);
    return __riscv_vncvt_x_x_w_i8m2(__riscv_vfncvt_x_f_w_i16m4_rm(__riscv_vfmul_vf_f32m8(v, id, vl), 4, vl), vl);
}

static void quantize_4x1_rm4(const float * x, uint8_t * y, int64_t k) {
    for (int64_t i = 0; i < k / 32; i++) {
        uint8_t * b = y + i * 136;
        const vint8m2_t q0 = row_rm4(x + 0 * k + i * 32, b + 0), q1 = row_rm4(x + 1 * k + i * 32, b + 2);
        const vint8m2_t q2 = row_rm4(x + 2 * k + i * 32, b + 4), q3 = row_rm4(x + 3 * k + i * 32, b + 6);
        __riscv_vsseg4e8_v_i8m2x4((int8_t *) b + 8, __riscv_vcreate_v_i8m2x4(q0, q1, q2, q3), __riscv_vsetvl_e8m2(32));
    }
}

int main(void) {
    ggml_cpu_init();
    const int64_t ks[] = { 32, 64, 896, 4864 };
    uint64_t bytes = 0, diff41 = 0, diff44 = 0, blocks = 0, diff_rne = 0, diff_rm4 = 0, frm_changed = 0;
    const unsigned frm0 = read_frm();
    uint64_t per_kind[K_COUNT] = { 0 };
    for (int rep = 0; rep < 400; rep++) {
        const int64_t k = ks[rep % 4], nb = k / 32;
        float * x = malloc((size_t) (4 * k) * sizeof(float));
        for (int r = 0; r < 4; r++) {
            for (int64_t l = 0; l < nb; l++) {
                const enum kind kd = (enum kind) ((rep / 4 + l) % K_COUNT);
                fill_block(x + r * k + l * 32, kd);
                per_kind[kd]++;
            }
        }
        const size_t n = (size_t) nb * 136;
        uint8_t * a = malloc(n), * b = malloc(n), * c = malloc(n);
        memset(a, 0x55, n);
        memset(b, 0xaa, n);
        memset(c, 0x33, n);
        ggml_quantize_mat_q8_0_4x1_generic(x, b, k);
        frm_changed += read_frm() != frm0;
        ggml_quantize_mat_q8_0_4x1(x, a, k);
        frm_changed += read_frm() != frm0;
        ggml_quantize_mat_q8_0_4x1_generic(x, c, k);
        frm_changed += read_frm() != frm0;
        for (size_t i = 0; i < n; i++) diff41 += (a[i] != b[i]) + (a[i] != c[i]);
        memset(a, 0x55, n);
        quantize_4x1_rm4(x, a, k);
        for (size_t i = 0; i < n; i++) diff_rm4 += a[i] != b[i];
        memset(a, 0x55, n);
        quantize_4x1_rne(x, a, k);
        for (size_t i = 0; i < n; i++) diff_rne += a[i] != b[i];
        memset(a, 0x55, n);
        memset(b, 0xaa, n);
        ggml_quantize_mat_q8_0_4x4_generic(x, b, k);
        ggml_quantize_mat_q8_0_4x4(x, a, k);
        frm_changed += read_frm() != frm0;
        for (size_t i = 0; i < n; i++) diff44 += a[i] != b[i];
        bytes += n;
        blocks += (uint64_t) (4 * nb);
        free(a);
        free(b);
        free(c);
        free(x);
    }
    printf("blocks=%" PRIu64 " (", blocks);
    for (int i = 0; i < K_COUNT; i++) printf("%s %" PRIu64 "%s", kind_names[i], per_kind[i], i + 1 < K_COUNT ? ", " : ")\n");
    printf("4x1 RVV vs generic (run before and after): %" PRIu64 " of %" PRIu64 " byte comparisons differ\n", diff41, 2 * bytes);
    printf("4x4 RVV vs generic: %" PRIu64 " of %" PRIu64 " bytes differ\n", diff44, bytes);
    printf("negative control (4x1 with round-half-even): %" PRIu64 " bytes differ (must be > 0)\n", diff_rne);
    printf("frm changed by a call: %" PRIu64 " times (must be 0)\n", frm_changed);
    printf("(info) first fork version (rm 4 intrinsic, this compile): %" PRIu64 " bytes differ\n", diff_rm4);
    const int bad = diff41 || diff44 || diff_rne == 0 || frm_changed;
    printf("%s\n", bad ? "FAIL" : "PASS");
    return bad;
}
