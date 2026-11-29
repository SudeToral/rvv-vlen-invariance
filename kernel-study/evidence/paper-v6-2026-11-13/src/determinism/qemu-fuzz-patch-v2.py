#!/usr/bin/env python3
# Legal-implementation fuzzing QEMU, version 2 (2026-11-13, conformance worker; v1 = qemu-fuzz-patch.py is kept).
# Applies to a PRISTINE copy of the tree QEMU's vector_helper.c (~/src/qemu-tree, 8.2.2 + RQ-D5 pairwise
# vfred[w]usum), not on top of v1. Environment variables, read once per process:
#   RVV_FUZZ_VL=1     vsetvl with VLMAX < AVL < 2*VLMAX returns vl = ceil(AVL/2) (legal: ceil(AVL/2) <= vl <= VLMAX)
#   RVV_FUZZ_SEED=s   vfred[w]usum sums its elements and the scalar operand in a random binary tree;
#                     unset or 0 = the pairwise tree
#   RVV_FUZZ_LEGAL=1  (with RVV_FUZZ_SEED) the tree is a pure function of (s, vtype, vl), as RVV 1.0 requires
#                     ("The reduction tree structure must be deterministic for a given value in vtype and vl."):
#                     the generator is re-seeded from mix(s, vtype, vl) at every reduction, the leaves are all vl
#                     element slots plus the scalar, and a masked-off leaf is passed through (the spec lets a node
#                     copy its other input). Unset or 0 = the v1 behaviour: the tree is redrawn at every execution
#                     from a per-thread generator (NOT a legal implementation; kept to reproduce the q15 results).
#   RVV_FUZZ_WIDE=1   every tree node is computed in a wider format (f16 and f32 elements in f64, f64 in f128) and
#                     only the root is rounded to the destination format (legal: "A different floating-point range
#                     and precision may be chosen for the result of each operator"). Works with every tree mode.
# Tail/mask-agnostic elements set to all ones need no patch: cpu properties rvv_ta_all_1s / rvv_ma_all_1s.
# usage (inside the VM):
#   cp ~/src/qemu-tree/target/riscv/vector_helper.c ~/src/qemu-fuzz/target/riscv/vector_helper.c
#   python3 qemu-fuzz-patch-v2.py ~/src/qemu-fuzz/target/riscv/vector_helper.c && ninja -C ~/src/qemu-fuzz/build -j2
import sys

path = sys.argv[1]
s = open(path).read()


def sub(old, new):
    global s
    assert s.count(old) == 1, old[:60]
    s = s.replace(old, new)


sub("target_ulong HELPER(vsetvl)(CPURISCVState *env, target_ulong s1,",
    """/* RVV fuzzing v2 (2026-11-13): legal implementation freedoms chosen by environment variables */
static int rvv_fuzz_flag(const char *name, int *cache)
{
    if (*cache < 0) {
        const char *e = getenv(name);
        *cache = e && atoi(e) != 0;
    }
    return *cache;
}

static int rvv_fuzz_vl(void)
{
    static int v = -1;
    return rvv_fuzz_flag("RVV_FUZZ_VL", &v);
}

static int rvv_fuzz_legal(void)
{
    static int v = -1;
    return rvv_fuzz_flag("RVV_FUZZ_LEGAL", &v);
}

static int rvv_fuzz_wide(void)
{
    static int v = -1;
    return rvv_fuzz_flag("RVV_FUZZ_WIDE", &v);
}

static uint64_t rvv_fuzz_seed(void)
{
    static int init;
    static uint64_t seed;
    if (!init) {
        const char *e = getenv("RVV_FUZZ_SEED");
        seed = e ? strtoull(e, NULL, 0) : 0;
        init = 1;
    }
    return seed;
}

static __thread uint64_t rvv_fuzz_state;

/* xorshift64* step on *st (never zero), a number in [0, n) */
static uint32_t rvv_fuzz_next(uint64_t *st, uint32_t n)
{
    *st ^= *st >> 12;
    *st ^= *st << 25;
    *st ^= *st >> 27;
    return (uint32_t) ((*st * 0x2545F4914F6CDD1Dull) >> 32) % n;
}

/*
 * The generator a reduction draws its tree from: legal mode = a fresh one that depends only on
 * (seed, vtype, vl); v1 mode = the per-thread stream, which continues across reductions.
 */
static uint64_t *rvv_fuzz_stream(CPURISCVState *env, uint32_t vl, uint64_t *local)
{
    if (rvv_fuzz_legal()) {
        uint64_t z = rvv_fuzz_seed() * 0x9E3779B97F4A7C15ull;
        z ^= (uint64_t) env->vtype * 0xBF58476D1CE4E5B9ull;
        z ^= (uint64_t) vl * 0x94D049BB133111EBull;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        *local = z | 1;
        return local;
    }
    if (!rvv_fuzz_state) {
        rvv_fuzz_state = rvv_fuzz_seed() * 0x9E3779B97F4A7C15ull | 1;
    }
    return &rvv_fuzz_state;
}

target_ulong HELPER(vsetvl)(CPURISCVState *env, target_ulong s1,""")

sub("""    if (s1 <= vlmax) {
        vl = s1;
    } else {
        vl = vlmax;
    }""", """    if (s1 <= vlmax) {
        vl = s1;
    } else if (rvv_fuzz_vl() && s1 < 2 * (target_ulong) vlmax) {
        vl = (s1 + 1) / 2;   /* legal when AVL < 2 * VLMAX */
    } else {
        vl = vlmax;
    }""")

# the whole pairwise-tree macro of the tree QEMU is replaced
start = s.index("#define GEN_VEXT_FRED_TREE(NAME, TD, TS2, HD, HS2, WIDEN, ADD)")
end = s.index("/* Unordered sum */", start)
s = s[:start] + r"""static inline uint64_t fred_h2d(uint16_t a, float_status *s) { return float16_to_float64(a, true, s); }
static inline uint16_t fred_d2h(uint64_t a, float_status *s) { return float64_to_float16(a, true, s); }
static inline uint64_t fred_w2d(uint32_t a, float_status *s) { return float32_to_float64(a, s); }
static inline uint32_t fred_d2w(uint64_t a, float_status *s) { return float64_to_float32(a, s); }
static inline float128 fred_d2q(uint64_t a, float_status *s) { return float64_to_float128(a, s); }
static inline uint64_t fred_q2d(float128 a, float_status *s) { return float128_to_float64(a, s); }

/*
 * Sum B[0..n-1] into B[0]: the elements are B[0..n-2], the scalar operand is B[n-1], have[i] = 0 marks a
 * masked-off leaf (legal mode only). Random tree when RVV_FUZZ_SEED is set, else the RQ-D5 pairwise tree.
 */
#define RVV_FUZZ_TREE(B, ADDF)                                          \
    do {                                                                \
        if (rvv_fuzz_seed()) {                                          \
            uint64_t lst, *st = rvv_fuzz_stream(env, vl, &lst);         \
            uint32_t m = n;                                             \
            while (m > 1) {                                             \
                uint32_t a = rvv_fuzz_next(st, m);                      \
                uint32_t b = rvv_fuzz_next(st, m - 1);                  \
                if (b >= a) {                                           \
                    b++;                                                \
                }                                                       \
                if (have[a] && have[b]) {                               \
                    B[a] = ADDF(B[a], B[b], &env->fp_status);           \
                } else if (have[b]) {                                   \
                    B[a] = B[b];                                        \
                    have[a] = 1;                                        \
                }                                                       \
                m--;                                                    \
                B[b] = B[m];                                            \
                have[b] = have[m];                                      \
            }                                                           \
        } else {                                                        \
            for (w = 1; w < n - 1; w *= 2) {                            \
                for (i = 0; i + w < n - 1; i += 2 * w) {                \
                    B[i] = ADDF(B[i], B[i + w], &env->fp_status);       \
                }                                                       \
            }                                                           \
            if (n > 1) {                                                \
                B[0] = ADDF(B[n - 1], B[0], &env->fp_status);           \
            }                                                           \
        }                                                               \
    } while (0)

#define GEN_VEXT_FRED_TREE(NAME, TD, TS2, HD, HS2, WIDEN, ADD, WT, TOW, WADD, FROMW) \
void HELPER(NAME)(void *vd, void *v0, void *vs1,                        \
                  void *vs2, CPURISCVState *env,                        \
                  uint32_t desc)                                        \
{                                                                       \
    uint32_t vm = vext_vm(desc);                                        \
    uint32_t vl = env->vl;                                              \
    uint32_t esz = sizeof(TD);                                          \
    uint32_t vlenb = simd_maxsz(desc);                                  \
    uint32_t vta = vext_vta(desc);                                      \
    uint32_t i, w, n = 0;                                               \
    TD buf[RV_VLEN_MAX + 1];                                            \
    uint8_t have[RV_VLEN_MAX + 1];                                      \
    int legal = rvv_fuzz_seed() && rvv_fuzz_legal();                    \
                                                                        \
    for (i = env->vstart; i < vl; i++) {                                \
        if (!vm && !vext_elem_mask(v0, i)) {                            \
            if (legal) {                                                \
                have[n] = 0;                                            \
                buf[n++] = 0;                                           \
            }                                                           \
            continue;                                                   \
        }                                                               \
        have[n] = 1;                                                    \
        buf[n++] = WIDEN(*((TS2 *)vs2 + HS2(i)), &env->fp_status);      \
    }                                                                   \
    have[n] = 1;                                                        \
    buf[n++] = *((TD *)vs1 + HD(0));                                    \
    (void) w;                                                           \
    if (rvv_fuzz_wide()) {                                              \
        WT wb[RV_VLEN_MAX + 1];                                         \
        for (i = 0; i < n; i++) {                                       \
            wb[i] = TOW(buf[i], &env->fp_status);                       \
        }                                                               \
        RVV_FUZZ_TREE(wb, WADD);                                        \
        buf[0] = FROMW(wb[0], &env->fp_status);                         \
    } else {                                                            \
        RVV_FUZZ_TREE(buf, ADD);                                        \
    }                                                                   \
    *((TD *)vd + HD(0)) = buf[0];                                       \
    env->vstart = 0;                                                    \
    vext_set_elems_1s(vd, vta, esz, vlenb);                             \
}

""" + s[end:]

sub("GEN_VEXT_FRED_TREE(vfredusum_vs_h, uint16_t, uint16_t, H2, H2, fred_id16, float16_add)",
    "GEN_VEXT_FRED_TREE(vfredusum_vs_h, uint16_t, uint16_t, H2, H2, fred_id16, float16_add, uint64_t, fred_h2d, float64_add, fred_d2h)")
sub("GEN_VEXT_FRED_TREE(vfredusum_vs_w, uint32_t, uint32_t, H4, H4, fred_id32, float32_add)",
    "GEN_VEXT_FRED_TREE(vfredusum_vs_w, uint32_t, uint32_t, H4, H4, fred_id32, float32_add, uint64_t, fred_w2d, float64_add, fred_d2w)")
sub("GEN_VEXT_FRED_TREE(vfredusum_vs_d, uint64_t, uint64_t, H8, H8, fred_id64, float64_add)",
    "GEN_VEXT_FRED_TREE(vfredusum_vs_d, uint64_t, uint64_t, H8, H8, fred_id64, float64_add, float128, fred_d2q, float128_add, fred_q2d)")
sub("GEN_VEXT_FRED_TREE(vfwredusum_vs_h, uint32_t, uint16_t, H4, H2, fred_w16, float32_add)",
    "GEN_VEXT_FRED_TREE(vfwredusum_vs_h, uint32_t, uint16_t, H4, H2, fred_w16, float32_add, uint64_t, fred_w2d, float64_add, fred_d2w)")
sub("GEN_VEXT_FRED_TREE(vfwredusum_vs_w, uint64_t, uint32_t, H8, H4, fred_w32, float64_add)",
    "GEN_VEXT_FRED_TREE(vfwredusum_vs_w, uint64_t, uint32_t, H8, H4, fred_w32, float64_add, float128, fred_d2q, float128_add, fred_q2d)")

open(path, "w").write(s)
print("patched", path)
