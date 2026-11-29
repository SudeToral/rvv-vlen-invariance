# Adds the Zvqdotq vqdot.vv / vqdot.vx instructions (signed int8 4-way dot product into int32, SEW = 32) to a QEMU
# 8.2.2 source tree as experimental property x-zvqdotq (2026-11-08). Our own minimal implementation of the draft
# spec (github.com/riscv/riscv-dot-product, v0.0.2), following the semantics of M. Chou's QEMU series
# ("[PATCH v5 0/4] Add RISC-V Zvqdotq extension support", qemu-devel, 2026-01-08): vd[i] += sum_{j=0..3} vs1/rs1
# byte j * vs2 element-i byte j, all signed. Only the signed variants (the kernel needs vqdot.vx).
# usage: python3 apply-qemu.py QEMU_SRC_DIR   (tested on QEMU 8.2.2 and 10.1.2)
import sys, os
root = sys.argv[1]
tr = os.path.join(root, 'target/riscv')

def edit(path, old, new):
    p = os.path.join(tr, path)
    s = open(p).read()
    if new in s:
        return
    assert s.count(old) == 1, (path, old[:60])
    open(p, 'w').write(s.replace(old, new))

# config field: QEMU 8.2 declares it in cpu_cfg.h, QEMU 10.x in cpu_cfg_fields.h.inc
if os.path.exists(os.path.join(tr, 'cpu_cfg_fields.h.inc')):
    edit('cpu_cfg_fields.h.inc', 'BOOL_FIELD(ext_zvkb)\n', 'BOOL_FIELD(ext_zvkb)\nBOOL_FIELD(ext_zvqdotq)\n')
else:
    edit('cpu_cfg.h', '    bool ext_zvkb;\n', '    bool ext_zvkb;\n    bool ext_zvqdotq;\n')
edit('cpu.c', 'const RISCVCPUMultiExtConfig riscv_cpu_experimental_exts[] = {\n',
     'const RISCVCPUMultiExtConfig riscv_cpu_experimental_exts[] = {\n    MULTI_EXT_CFG_BOOL("x-zvqdotq", ext_zvqdotq, false),\n')
p = os.path.join(tr, 'insn32.decode')
s = open(p).read()
if 'vqdot_vv' not in s:
    s += ('\n# *** Zvqdotq (draft) vector dot product, signed only ***\n'
          'vqdot_vv    101100 . ..... ..... 010 ..... 1010111 @r_vm\n'
          'vqdot_vx    101100 . ..... ..... 110 ..... 1010111 @r_vm\n')
    open(p, 'w').write(s)
p = os.path.join(tr, 'helper.h')
s = open(p).read()
if 'vqdot_vv' not in s:
    s += ('\n/* Zvqdotq (draft) */\n'
          'DEF_HELPER_6(vqdot_vv, void, ptr, ptr, ptr, ptr, env, i32)\n'
          'DEF_HELPER_6(vqdot_vx, void, ptr, ptr, tl, ptr, env, i32)\n')
    open(p, 'w').write(s)
open(os.path.join(tr, 'insn_trans/trans_rvzvqdotq.c.inc'), 'w').write('''/*
 * Zvqdotq (draft v0.0.2) signed vector dot product, minimal implementation for kernel studies.
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
static bool vqdot_vv_check(DisasContext *s, arg_rmrr *a)
{
    return s->cfg_ptr->ext_zvqdotq && s->sew == MO_32 && opivv_check(s, a);
}

static bool vqdot_vx_check(DisasContext *s, arg_rmrr *a)
{
    return s->cfg_ptr->ext_zvqdotq && s->sew == MO_32 && opivx_check(s, a);
}

static bool trans_vqdot_vv(DisasContext *s, arg_rmrr *a)
{
    return vqdot_vv_check(s, a) && opivv_trans(a->rd, a->rs1, a->rs2, a->vm, gen_helper_vqdot_vv, s);
}

static bool trans_vqdot_vx(DisasContext *s, arg_rmrr *a)
{
    return vqdot_vx_check(s, a) && opivx_trans(a->rd, a->rs1, a->rs2, a->vm, gen_helper_vqdot_vx, s);
}
''')
edit('translate.c', '#include "insn_trans/trans_rvvk.c.inc"\n',
     '#include "insn_trans/trans_rvvk.c.inc"\n#include "insn_trans/trans_rvzvqdotq.c.inc"\n')
p = os.path.join(tr, 'vector_helper.c')
s = open(p).read()
if 'do_vqdot_vv' not in s:
    s += '''
/* Zvqdotq (draft): vd[i] += sum_{j=0..3} (int8) src1 byte j * (int8) vs2 element-i byte j, SEW = 32 */
static void do_vqdot_vv(void *vd, void *vs1, void *vs2, int i)
{
    const int8_t *b1 = (const int8_t *)vs1 + 4 * i, *b2 = (const int8_t *)vs2 + 4 * i;
    int32_t acc = ((int32_t *)vd)[H4(i)];
    for (int j = 0; j < 4; j++) {
        acc += (int32_t)b1[H1(4 * i + j) - 4 * i] * (int32_t)b2[H1(4 * i + j) - 4 * i];
    }
    ((int32_t *)vd)[H4(i)] = acc;
}
GEN_VEXT_VV(vqdot_vv, 4)

static void do_vqdot_vx(void *vd, target_long s1, void *vs2, int i)
{
    const int8_t *b2 = (const int8_t *)vs2 + 4 * i;
    const uint32_t x = (uint32_t)s1;
    int32_t acc = ((int32_t *)vd)[H4(i)];
    for (int j = 0; j < 4; j++) {
        acc += (int32_t)(int8_t)(x >> (8 * j)) * (int32_t)b2[H1(4 * i + j) - 4 * i];
    }
    ((int32_t *)vd)[H4(i)] = acc;
}
GEN_VEXT_VX(vqdot_vx, 4)
'''
    open(p, 'w').write(s)
print('patched', root)
