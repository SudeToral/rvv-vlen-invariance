// Misaligned-access probe (2026-11-20). Hypothesis (JOURNAL 2026-11-20 ~09:30): the X60 decode slowdown comes from
// misaligned memory accesses that trap and are emulated (slow) on X60 but not on X100.
// 1) asks the kernel (riscv_hwprobe) how it classifies misaligned scalar/vector access;
// 2) times aligned vs misaligned scalar lw/ld (inline asm, so the compiler cannot split them) and vector vle16/vle32/vle64.
// Build (VM): riscv64-linux-gnu-gcc-14 -O2 -static -march=rv64gcv_zfh_zvfh -o misalign-bench misalign-bench.c
#include <riscv_vector.h>
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

struct hwprobe { int64_t key; uint64_t value; };
static const char *perf_name(uint64_t v) {
    switch (v) { case 0: return "unknown"; case 1: return "EMULATED"; case 2: return "SLOW"; case 3: return "FAST"; case 4: return "UNSUPPORTED"; }
    return "?";
}

#define N 1024
static uint8_t buf[N * 8 + 64] __attribute__((aligned(64)));
static volatile uint64_t sink;
static sigjmp_buf jb;
static void on_sig(int s) { siglongjmp(jb, s); }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

typedef void (*kern)(const uint8_t *);
static void s_lw(const uint8_t *p) { uint64_t s = 0; for (int i = 0; i < N; i++) { int32_t x; __asm__ volatile("lw %0, 0(%1)" : "=r"(x) : "r"(p + 4 * i)); s += x; } sink = s; }
static void s_ld(const uint8_t *p) { uint64_t s = 0; for (int i = 0; i < N; i++) { uint64_t x; __asm__ volatile("ld %0, 0(%1)" : "=r"(x) : "r"(p + 8 * i)); s += x; } sink = s; }
static void v_le16(const uint8_t *p) { vuint16m1_t a = __riscv_vmv_v_x_u16m1(0, __riscv_vsetvlmax_e16m1());
    for (size_t i = 0, vl; i < N; i += vl) { vl = __riscv_vsetvl_e16m1(N - i); a = __riscv_vadd_vv_u16m1(a, __riscv_vle16_v_u16m1((const uint16_t *) (p + 2 * i), vl), vl); }
    sink = __riscv_vmv_x_s_u16m1_u16(a); }
static void v_le32(const uint8_t *p) { vuint32m1_t a = __riscv_vmv_v_x_u32m1(0, __riscv_vsetvlmax_e32m1());
    for (size_t i = 0, vl; i < N; i += vl) { vl = __riscv_vsetvl_e32m1(N - i); a = __riscv_vadd_vv_u32m1(a, __riscv_vle32_v_u32m1((const uint32_t *) (p + 4 * i), vl), vl); }
    sink = __riscv_vmv_x_s_u32m1_u32(a); }
static void v_le64(const uint8_t *p) { vuint64m1_t a = __riscv_vmv_v_x_u64m1(0, __riscv_vsetvlmax_e64m1());
    for (size_t i = 0, vl; i < N; i += vl) { vl = __riscv_vsetvl_e64m1(N - i); a = __riscv_vadd_vv_u64m1(a, __riscv_vle64_v_u64m1((const uint64_t *) (p + 8 * i), vl), vl); }
    sink = __riscv_vmv_x_s_u64m1_u64(a); }

// ns per element, or -1 if the access faults
static double timeit(kern k, int off) {
    const uint8_t *p = buf + off;
    int s = sigsetjmp(jb, 1);
    if (s) return -(double) s;
    k(p);                                            // warm-up (and fault probe)
    double t1 = now(); k(p); double one = now() - t1;
    long reps = one > 0 ? (long) (0.3 / one) : 1000; if (reps < 3) reps = 3; if (reps > 200000) reps = 200000;
    double best = 1e30;
    for (int t = 0; t < 3; t++) { double s0 = now(); for (long r = 0; r < reps; r++) k(p); double e = (now() - s0) / ((double) reps * N) * 1e9; if (e < best) best = e; }
    return best;
}

static void row(const char *name, kern k, int bad_off) {
    double a = timeit(k, 0), m = timeit(k, bad_off);
    if (m < 0) printf("%-8s aligned %8.3f ns/elem | misaligned(+%d) FAULTED (signal %d)\n", name, a, bad_off, (int) -m);
    else printf("%-8s aligned %8.3f ns/elem | misaligned(+%d) %9.3f ns/elem | ratio %8.1fx\n", name, a, bad_off, m, m / a);
}

int main(void) {
    signal(SIGBUS, on_sig); signal(SIGSEGV, on_sig); signal(SIGILL, on_sig);
    memset(buf, 1, sizeof buf);
    // riscv_hwprobe: key 5 = CPUPERF_0 (misaligned scalar perf, older kernels), 9 = MISALIGNED_SCALAR_PERF, 10 = MISALIGNED_VECTOR_PERF
    struct hwprobe q[3] = { {5, 0}, {9, 0}, {10, 0} };
    long r = syscall(258 /* __NR_riscv_hwprobe */, q, 3, 0, NULL, 0);
    printf("riscv_hwprobe rc=%ld\n", r);
    const char *nm[3] = { "CPUPERF_0 (misaligned scalar, old key)", "MISALIGNED_SCALAR_PERF", "MISALIGNED_VECTOR_PERF" };
    for (int i = 0; i < 3; i++) {
        if (q[i].key < 0) printf("  %-40s not supported by this kernel\n", nm[i]);
        else printf("  %-40s %llu = %s\n", nm[i], (unsigned long long) (q[i].value & 7), perf_name(q[i].value & 7));
    }
    row("lw", s_lw, 2);
    row("ld", s_ld, 4);
    row("vle16", v_le16, 1);
    row("vle32", v_le32, 2);
    row("vle64", v_le64, 4);
    return 0;
}
