#!/usr/bin/env python3
# Legal-implementation fuzzing QEMU (2026-11-12, jury idea "fuzz every implementation freedom"): patches a copy of the
# tree QEMU (~/src/qemu-tree, 8.2.2 + RQ-D5 pairwise vfred[w]usum) so that, chosen by environment variables, it takes
# other choices that RVV 1.0 leaves to the implementation:
#   RVV_FUZZ_VL=1     vsetvl with VLMAX < AVL < 2*VLMAX returns vl = ceil(AVL/2) (legal: ceil(AVL/2) <= vl <= VLMAX)
#   RVV_FUZZ_SEED=s   vfred[w]usum sums its elements and the scalar operand in a random order (a random binary tree,
#                     drawn per instruction from a per-thread generator seeded with s); unset or 0 = pairwise tree
# Tail/mask-agnostic elements set to all ones need no patch: cpu properties rvv_ta_all_1s / rvv_ma_all_1s.
# usage (inside the VM): python3 qemu-fuzz-patch.py ~/src/qemu-fuzz/target/riscv/vector_helper.c
import sys

path = sys.argv[1]
s = open(path).read()


def sub(old, new):
    global s
    assert s.count(old) == 1, old[:60]
    s = s.replace(old, new)


sub("target_ulong HELPER(vsetvl)(CPURISCVState *env, target_ulong s1,",
    """/* RVV fuzzing (2026-11-12): legal implementation freedoms chosen by environment variables */
static int rvv_fuzz_vl(void)
{
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("RVV_FUZZ_VL");
        v = e && atoi(e) != 0;
    }
    return v;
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

static uint32_t rvv_fuzz_rand(uint32_t n)
{
    if (!rvv_fuzz_state) {
        rvv_fuzz_state = rvv_fuzz_seed() * 0x9E3779B97F4A7C15ull | 1;
    }
    rvv_fuzz_state ^= rvv_fuzz_state >> 12;
    rvv_fuzz_state ^= rvv_fuzz_state << 25;
    rvv_fuzz_state ^= rvv_fuzz_state >> 27;
    return (uint32_t) ((rvv_fuzz_state * 0x2545F4914F6CDD1Dull) >> 32) % n;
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

sub("""    for (w = 1; w < n; w *= 2) {                                \\
        for (i = 0; i + w < n; i += 2 * w) {                    \\
            buf[i] = ADD(buf[i], buf[i + w], &env->fp_status);  \\
        }                                                       \\
    }                                                           \\
    if (n) {                                                    \\
        s1 = ADD(s1, buf[0], &env->fp_status);                  \\
    }                                                           \\""",
    """    if (rvv_fuzz_seed()) {                                      \\
        /* random binary tree over the elements and s1 */       \\
        buf[n++] = s1;                                          \\
        while (n > 1) {                                         \\
            uint32_t a = rvv_fuzz_rand(n), b = rvv_fuzz_rand(n - 1); \\
            if (b >= a) {                                       \\
                b++;                                            \\
            }                                                   \\
            buf[a] = ADD(buf[a], buf[b], &env->fp_status);      \\
            buf[b] = buf[--n];                                  \\
            if (a == n) {                                       \\
                a = b;                                          \\
            }                                                   \\
        }                                                       \\
        s1 = buf[0];                                            \\
    } else {                                                    \\
        for (w = 1; w < n; w *= 2) {                            \\
            for (i = 0; i + w < n; i += 2 * w) {                \\
                buf[i] = ADD(buf[i], buf[i + w], &env->fp_status); \\
            }                                                   \\
        }                                                       \\
        if (n) {                                                \\
            s1 = ADD(s1, buf[0], &env->fp_status);              \\
        }                                                       \\
    }                                                           \\""")

open(path, "w").write(s)
print("patched", path)
