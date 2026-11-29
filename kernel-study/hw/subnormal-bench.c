// Subnormal microbenchmark (2026-11-20). Hypothesis (JOURNAL 2026-11-20 ~08:40): the X60 decode slowdown is value-dependent,
// e.g. slow handling of subnormal operands/results in vector FP. Each test times the same instruction stream with normal
// operands and with subnormal operands (or subnormal results); a large ratio means a slow path for subnormals.
// Build (VM): riscv64-linux-gnu-gcc-14 -O2 -static -march=rv64gcv_zfh_zvfh -o subnormal-bench subnormal-bench.c
#include <riscv_vector.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#define N 1024            /* 4 KB of F32 per array: L1-resident, so memory is not the bottleneck */
#define REPS 20000

static float a[N], b[N], c[N], o[N];
static _Float16 ha[N], hb[N], ho[N];
static volatile float sink;

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

static void fill(float *x, float v) { for (int i = 0; i < N; i++) x[i] = v; }
static void hfill(_Float16 *x, float v) { for (int i = 0; i < N; i++) x[i] = (_Float16) v; }

// ---- kernels: each processes N elements once ----
static void k_fmacc(void) {      // o = a*b + c   (vfmacc.vv, F32)
    for (size_t i = 0, vl; i < N; i += vl) {
        vl = __riscv_vsetvl_e32m1(N - i);
        vfloat32m1_t va = __riscv_vle32_v_f32m1(a + i, vl), vb = __riscv_vle32_v_f32m1(b + i, vl), vc = __riscv_vle32_v_f32m1(c + i, vl);
        __riscv_vse32_v_f32m1(o + i, __riscv_vfmacc_vv_f32m1(vc, va, vb, vl), vl);
    }
}
static void k_fadd(void) {       // o = a + c     (vfadd.vv, F32)
    for (size_t i = 0, vl; i < N; i += vl) {
        vl = __riscv_vsetvl_e32m1(N - i);
        __riscv_vse32_v_f32m1(o + i, __riscv_vfadd_vv_f32m1(__riscv_vle32_v_f32m1(a + i, vl), __riscv_vle32_v_f32m1(c + i, vl), vl), vl);
    }
}
static void k_fredusum(void) {   // sum(a)        (vfredusum.vs, F32)
    vfloat32m1_t acc = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    for (size_t i = 0, vl; i < N; i += vl) {
        vl = __riscv_vsetvl_e32m1(N - i);
        acc = __riscv_vfredusum_vs_f32m1_f32m1(__riscv_vle32_v_f32m1(a + i, vl), acc, vl);
    }
    sink = __riscv_vfmv_f_s_f32m1_f32(acc);
}
static void k_wmacc(void) {      // o += ha*hb    (vfwmacc.vv, F16 -> F32)
    for (size_t i = 0, vl; i < N; i += vl) {
        vl = __riscv_vsetvl_e16mf2(N - i);
        vfloat16mf2_t x = __riscv_vle16_v_f16mf2(ha + i, vl), y = __riscv_vle16_v_f16mf2(hb + i, vl);
        vfloat32m1_t acc = __riscv_vle32_v_f32m1(c + i, vl);
        __riscv_vse32_v_f32m1(o + i, __riscv_vfwmacc_vv_f32m1(acc, x, y, vl), vl);
    }
}
static void k_hmul(void) {       // ho = ha*hb    (vfmul.vv, F16)
    for (size_t i = 0, vl; i < N; i += vl) {
        vl = __riscv_vsetvl_e16m1(N - i);
        __riscv_vse16_v_f16m1(ho + i, __riscv_vfmul_vv_f16m1(__riscv_vle16_v_f16m1(ha + i, vl), __riscv_vle16_v_f16m1(hb + i, vl), vl), vl);
    }
}
static void k_ncvt(void) {       // ho = (f16) a  (vfncvt.f.f.w, F32 -> F16; KV-cache store)
    for (size_t i = 0, vl; i < N; i += vl) {
        vl = __riscv_vsetvl_e32m2(N - i);
        __riscv_vse16_v_f16m1(ho + i, __riscv_vfncvt_f_f_w_f16m1(__riscv_vle32_v_f32m2(a + i, vl), vl), vl);
    }
}
static void k_wcvt(void) {       // o = (f32) ha  (vfwcvt.f.f.v, F16 -> F32; KV-cache load)
    for (size_t i = 0, vl; i < N; i += vl) {
        vl = __riscv_vsetvl_e16mf2(N - i);
        __riscv_vse32_v_f32m1(o + i, __riscv_vfwcvt_f_f_v_f32m1(__riscv_vle16_v_f16mf2(ha + i, vl), vl), vl);
    }
}
static void k_scalar_fma(void) { // scalar fmadd.s
    for (int i = 0; i < N; i++) o[i] = __builtin_fmaf(a[i], b[i], c[i]);
}

static double run(void (*k)(void)) {
    k();                                  // warm-up
    double best = 1e30;
    for (int t = 0; t < 3; t++) {         // best of 3
        double s = now();
        for (int r = 0; r < REPS; r++) k();
        double e = (now() - s) / ((double) REPS * N) * 1e9;
        if (e < best) best = e;
    }
    return best;                          // ns per element
}

struct setup { const char *name; float a, b, c; };

static void test(const char *kname, void (*k)(void), int half, struct setup norm, struct setup sub) {
    double t[2];
    struct setup s[2] = { norm, sub };
    for (int j = 0; j < 2; j++) {
        fill(a, s[j].a); fill(b, s[j].b); fill(c, s[j].c);
        hfill(ha, s[j].a); hfill(hb, s[j].b);
        t[j] = run(k);
    }
    printf("%-14s %-5s normal(%s) %7.3f ns/elem | subnormal(%s) %7.3f ns/elem | ratio %6.1fx\n",
           kname, half ? "F16" : "F32", norm.name, t[0], sub.name, t[1], t[1] / t[0]);
}

int main(void) {
    printf("N=%d REPS=%d, best of 3, ns per element; ratio = subnormal / normal time\n", N, REPS);
    // F32 normal min ~1.18e-38; 1e-40 is subnormal. 1e-20 * 1e-20 = 1e-40 gives a subnormal RESULT.
    struct setup n32  = { "1*1.0001+0.5", 1.0f, 1.0001f, 0.5f };
    struct setup in32 = { "in:1e-40", 1e-40f, 0.5f, 1e-40f };
    struct setup out32 = { "out:1e-20^2", 1e-20f, 1e-20f, 0.0f };
    test("vfmacc.vv", k_fmacc, 0, n32, in32);
    test("vfmacc.vv", k_fmacc, 0, n32, out32);
    test("vfadd.vv", k_fadd, 0, n32, in32);
    test("vfredusum", k_fredusum, 0, n32, in32);
    test("fmadd.s", k_scalar_fma, 0, n32, in32);
    test("fmadd.s", k_scalar_fma, 0, n32, out32);
    // F16 normal min ~6.1e-5; 1e-6 is subnormal in F16. 1e-3 * 1e-3 = 1e-6 gives a subnormal F16 RESULT.
    struct setup n16  = { "1*1.5", 1.0f, 1.5f, 0.5f };
    struct setup in16 = { "in:1e-6", 1e-6f, 0.5f, 0.0f };
    struct setup out16 = { "out:1e-3^2", 1e-3f, 1e-3f, 0.0f };
    test("vfwmacc.vv", k_wmacc, 1, n16, in16);
    test("vfmul.vv", k_hmul, 1, n16, in16);
    test("vfmul.vv", k_hmul, 1, n16, out16);
    test("vfncvt f32>f16", k_ncvt, 1, n16, in16);   // a = 1e-6 (normal F32) -> subnormal F16 result
    test("vfwcvt f16>f32", k_wcvt, 1, n16, in16);   // ha = 1e-6 (subnormal F16) -> normal F32
    return 0;
}
