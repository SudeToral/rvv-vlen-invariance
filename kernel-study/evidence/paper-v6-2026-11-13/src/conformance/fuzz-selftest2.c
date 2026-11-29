// Self-test of the fuzzing QEMU v2 (2026-11-13, determinism/qemu-fuzz-patch-v2.py). Prints one line per probe:
//   vsetvl results around VLMAX; unordered FP32 sums executed REP times with the same (vtype, vl); the same data with
//   another vl and another vtype (LMUL); a widening sum; the wide-precision probe; an ordered sum.
// fuzz-selftest.sh runs it under the mode matrix and checks the properties (same sum per (vtype, vl) in legal mode,
// different trees per seed, v1 mode reproduces the v1 binary, wide mode = f64 sum rounded once).
#include <riscv_vector.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static uint32_t bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static uint64_t bits64(double f) { uint64_t u; memcpy(&u, &f, 8); return u; }

// one execution per call: noinline and an opaque barrier, so the compiler cannot reuse an earlier reduction
#define NOINL __attribute__((noinline, noipa))
NOINL static float usum_m8(const float * p, size_t n) {
    const size_t vl = __riscv_vsetvl_e32m8(n);
    return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m8_f32m1(__riscv_vle32_v_f32m8(p, vl), __riscv_vfmv_v_f_f32m1(0.0f, 1), vl));
}
NOINL static float usum_m4(const float * p, size_t n) {
    const size_t vl = __riscv_vsetvl_e32m4(n);
    return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(__riscv_vle32_v_f32m4(p, vl), __riscv_vfmv_v_f_f32m1(0.0f, 1), vl));
}
NOINL static float usum_m4_masked(const float * p, size_t n) {
    const size_t vl = __riscv_vsetvl_e32m4(n);
    const vbool8_t m = __riscv_vmsne_vx_u32m4_b8(__riscv_vremu_vx_u32m4(__riscv_vid_v_u32m4(vl), 3, vl), 0, vl);
    return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1_m(m, __riscv_vle32_v_f32m4(p, vl), __riscv_vfmv_v_f_f32m1(0.0f, 1), vl));
}
NOINL static double wusum_m4(const float * p, size_t n) {
    const size_t vl = __riscv_vsetvl_e32m4(n);
    return __riscv_vfmv_f_s_f64m1_f64(__riscv_vfwredusum_vs_f32m4_f64m1(__riscv_vle32_v_f32m4(p, vl), __riscv_vfmv_v_f_f64m1(0.0, 1), vl));
}

int main(void) {
    for (size_t avl = 3; avl <= 9; avl++) printf("vsetvl_e32m1(%zu) = %zu\n", avl, __riscv_vsetvl_e32m1(avl));
    // 32 values with mixed magnitudes and signs: almost every tree gives another rounding
    float x[32];
    uint32_t st = 12345;
    for (int i = 0; i < 32; i++) {
        st = st * 1664525u + 1013904223u;
        const int e = (int) ((st >> 8) % 40);
        x[i] = (float) ((st >> 16) & 0xffff) / 65536.0f * (float) (1ull << e) * ((st & 1) ? -1.0f : 1.0f);
    }
    const vfloat32m1_t z = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    // (a) e32m8 vl 32, 8 executions; the ordered sum; a widening sum (e32m4 vl 16 -> f64)
    printf("usum m8 vl32 :");
    for (int r = 0; r < 8; r++) printf(" %08x", bits(usum_m8(x, 32)));
    printf("\n");
    {
        const size_t vl = __riscv_vsetvl_e32m8(32);
        printf("osum m8 vl32 : %08x\n", bits(__riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m8_f32m1(__riscv_vle32_v_f32m8(x, vl), z, vl))));
    }
    printf("wusum m4 vl16:");
    for (int r = 0; r < 4; r++) printf(" %016llx", (unsigned long long) bits64(wusum_m4(x, 16)));
    printf("\n");
    // (b) the first 16 values: e32m8 vl 16 and e32m4 vl 16 (same vl, different vtype), 4 executions each
    printf("usum m8 vl16 :");
    for (int r = 0; r < 4; r++) printf(" %08x", bits(usum_m8(x, 16)));
    printf("\n");
    printf("usum m4 vl16 :");
    for (int r = 0; r < 4; r++) printf(" %08x", bits(usum_m4(x, 16)));
    printf("\n");
    // (c) masked: the same 16 values with every third lane masked off, e32m4 vl 16, 4 executions
    printf("usum m4 mask :");
    for (int r = 0; r < 4; r++) printf(" %08x", bits(usum_m4_masked(x, 16)));
    printf("\n");
    // (d) wide probe: 1 + 3 * 2^-25 = 1 + 2^-23 after one rounding; every FP32 tree that adds 2^-25 to 1 first loses it
    {
        const float w[4] = { 1.0f, 0x1p-25f, 0x1p-25f, 0x1p-25f };
        const size_t vl = __riscv_vsetvl_e32m1(4);
        const vfloat32m1_t v = __riscv_vle32_v_f32m1(w, vl);
        printf("wide probe   : %08x (1+2^-23 = %08x, 1 = %08x)\n",
               bits(__riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(v, z, vl))), bits(1.0f + 0x1p-23f), bits(1.0f));
    }
    return 0;
}
