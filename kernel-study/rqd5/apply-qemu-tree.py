# RQ-D5 (2026-11-10): make QEMU 8.2.2's unordered FP sum reductions (vfredusum, vfwredusum) use a pairwise tree
# instead of the sequential order QEMU shares with vfredosum. Both orders are legal by the RVV spec (v-spec.adoc
# "Vector Single-Width Floating-Point Reduction Instructions": the tree is implementation-defined but deterministic
# for a given vtype and vl). Ordered reductions (vfred[w]osum) are unchanged. Purpose: a second legal RVV
# implementation at the same VLEN, to test whether a program's result depends on the implementation.
# Tree: the active elements of vs2 (widened first for vfwredusum) in index order, summed pairwise
# (stride 1, 2, 4, ...), then vs1[0] + tree.
# usage: python3 apply-qemu-tree.py QEMU_SRC_DIR
import os
import sys

p = os.path.join(sys.argv[1], 'target/riscv/vector_helper.c')
s = open(p).read()
if 'GEN_VEXT_FRED_TREE' in s:
    sys.exit(0)

macro = r'''
/* RQ-D5: unordered sums as a pairwise tree (a legal vfredusum order) */
static inline uint16_t fred_id16(uint16_t a, float_status *s) { return a; }
static inline uint32_t fred_id32(uint32_t a, float_status *s) { return a; }
static inline uint64_t fred_id64(uint64_t a, float_status *s) { return a; }
static inline uint32_t fred_w16(uint16_t a, float_status *s) { return float16_to_float32(a, true, s); }
static inline uint64_t fred_w32(uint32_t a, float_status *s) { return float32_to_float64(a, s); }

#define GEN_VEXT_FRED_TREE(NAME, TD, TS2, HD, HS2, WIDEN, ADD)  \
void HELPER(NAME)(void *vd, void *v0, void *vs1,                \
                  void *vs2, CPURISCVState *env,                \
                  uint32_t desc)                                \
{                                                               \
    uint32_t vm = vext_vm(desc);                                \
    uint32_t vl = env->vl;                                      \
    uint32_t esz = sizeof(TD);                                  \
    uint32_t vlenb = simd_maxsz(desc);                          \
    uint32_t vta = vext_vta(desc);                              \
    uint32_t i, w, n = 0;                                       \
    TD buf[RV_VLEN_MAX];                                        \
    TD s1 = *((TD *)vs1 + HD(0));                               \
                                                                \
    for (i = env->vstart; i < vl; i++) {                        \
        if (!vm && !vext_elem_mask(v0, i)) {                    \
            continue;                                           \
        }                                                       \
        buf[n++] = WIDEN(*((TS2 *)vs2 + HS2(i)), &env->fp_status); \
    }                                                           \
    for (w = 1; w < n; w *= 2) {                                \
        for (i = 0; i + w < n; i += 2 * w) {                    \
            buf[i] = ADD(buf[i], buf[i + w], &env->fp_status);  \
        }                                                       \
    }                                                           \
    if (n) {                                                    \
        s1 = ADD(s1, buf[0], &env->fp_status);                  \
    }                                                           \
    *((TD *)vd + HD(0)) = s1;                                   \
    env->vstart = 0;                                            \
    vext_set_elems_1s(vd, vta, esz, vlenb);                     \
}

/* Unordered sum */'''

repl = [
    ('/* Unordered sum */', macro),
    ('GEN_VEXT_FRED(vfredusum_vs_h, uint16_t, uint16_t, H2, H2, float16_add)',
     'GEN_VEXT_FRED_TREE(vfredusum_vs_h, uint16_t, uint16_t, H2, H2, fred_id16, float16_add)'),
    ('GEN_VEXT_FRED(vfredusum_vs_w, uint32_t, uint32_t, H4, H4, float32_add)',
     'GEN_VEXT_FRED_TREE(vfredusum_vs_w, uint32_t, uint32_t, H4, H4, fred_id32, float32_add)'),
    ('GEN_VEXT_FRED(vfredusum_vs_d, uint64_t, uint64_t, H8, H8, float64_add)',
     'GEN_VEXT_FRED_TREE(vfredusum_vs_d, uint64_t, uint64_t, H8, H8, fred_id64, float64_add)'),
    ('GEN_VEXT_FRED(vfwredusum_vs_h, uint32_t, uint16_t, H4, H2, fwadd16)',
     'GEN_VEXT_FRED_TREE(vfwredusum_vs_h, uint32_t, uint16_t, H4, H2, fred_w16, float32_add)'),
    ('GEN_VEXT_FRED(vfwredusum_vs_w, uint64_t, uint32_t, H8, H4, fwadd32)',
     'GEN_VEXT_FRED_TREE(vfwredusum_vs_w, uint64_t, uint32_t, H8, H4, fred_w32, float64_add)'),
]
for old, new in repl:
    assert s.count(old) == 1, old
    s = s.replace(old, new)
open(p, 'w').write(s)
print('patched', p)
