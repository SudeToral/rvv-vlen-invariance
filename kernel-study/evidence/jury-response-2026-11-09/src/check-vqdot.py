# Static check of the raw Zvqdotq words (review M4, 2026-11-08). GCC 14 does not know vqdot.vx, so vla_q8.c emits it as
# `.word` after intrinsics; nothing in C ties the instruction to the vtype it needs (SEW 32 and the slice's LMUL). This
# script proves it from the object's disassembly instead: a forward dataflow of vtype over each function's control flow
# (vtype unknown at entry and after any call or vsetvl with a register vtype), and at every vqdot word the vtype must be
# exactly e32 with the expected LMUL on every path. It also decodes each word (funct6 0x2c, vm 1, funct3 OPMVX, OP-V)
# and checks its registers against the fixed ones in vla_q8.c. vl is not checked here: a wrong vl changes outputs and
# the harness compares them bit for bit at VLEN 128-1024.
# usage: python3 -I check-vqdot.py OBJDUMP.dis   (objdump -d [--no-show-raw-insn] of vla_q8.o; exit 1 on any failure)
import re, sys

# function -> (LMUL, allowed (vd, vs2, rs1) triples); vla_slices_dot is inlined into the blocked gemm
EXPECT = {
    'vla_gemm_q8_0_q8_0_blocked': ('m2', {(8, 16, 5), (10, 16, 6), (12, 16, 7), (14, 16, 28)}),
    'vla_slices_dot': ('m2', {(8, 16, 5), (10, 16, 6), (12, 16, 7), (14, 16, 28)}),
    'vla_gemv_q8_0_q8_0_dot': ('m4', {(8, 16, 5)}),
    # FP16-scale Zvqdotq (2026-11-09): vla_slices_dot_h is inlined into the _hd gemm
    'vla_gemm_q8_0_q8_0_blocked_hd': ('m2', {(8, 16, 5), (10, 16, 6), (12, 16, 7), (14, 16, 28)}),
    'vla_slices_dot_h': ('m2', {(8, 16, 5), (10, 16, 6), (12, 16, 7), (14, 16, 28)}),
    'vla_gemv_q8_0_q8_0_dot_h': ('m4', {(8, 16, 5)}),
}
EXPECT_COUNT = {'vla_gemm_q8_0_q8_0_blocked': 4, 'vla_slices_dot': 4, 'vla_gemv_q8_0_q8_0_dot': 1,
                'vla_gemm_q8_0_q8_0_blocked_hd': 4, 'vla_slices_dot_h': 4, 'vla_gemv_q8_0_q8_0_dot_h': 1}

funcs, cur = {}, None
for line in open(sys.argv[1]):
    m = re.match(r'^[0-9a-f]+ <(.+)>:$', line)
    if m:
        if not m.group(1).startswith('.L'):
            cur = m.group(1)
            funcs[cur] = []
        continue
    m = re.match(r'^\s+([0-9a-f]+):\s+(?:[0-9a-f]{4,8}(?: [0-9a-f]{4})?\s+)?(\S+)\s*(.*)$', line)
    if m and cur:
        funcs[cur].append((int(m.group(1), 16), m.group(2), m.group(3).strip()))

BRANCH = re.compile(r'^(b[a-z]*|j)$')  # conditional branches (beq, bnez, bltu, ...) and j


def target(ops):
    m = re.search(r'\b([0-9a-f]+) <', ops)
    return int(m.group(1), 16) if m else None


def is_vqdot(mn, ops):
    if mn != '.word':
        return None
    w = int(ops.split()[0], 16)
    if w & 0x7f == 0x57 and (w >> 12) & 7 == 6 and (w >> 26) == 0x2c and (w >> 25) & 1:
        return ((w >> 7) & 31, (w >> 20) & 31, (w >> 15) & 31)
    return None


bad, found = 0, {}
for f, ins in funcs.items():
    words = [(k, is_vqdot(mn, ops)) for k, (a, mn, ops) in enumerate(ins) if is_vqdot(mn, ops)]
    if not words:
        continue
    found[f] = len(words)
    if f not in EXPECT:
        print('FAIL %s: %d vqdot words in an unexpected function' % (f, len(words)))
        bad += 1
        continue
    lmul, regs = EXPECT[f]
    idx = {a: k for k, (a, mn, ops) in enumerate(ins)}
    # successors of each instruction
    succ = []
    for k, (a, mn, ops) in enumerate(ins):
        nxt = [k + 1] if k + 1 < len(ins) else []
        if BRANCH.match(mn):
            t = target(ops)
            if t is None or t not in idx:
                succ.append(None)  # unknown target: treated as leaving the function
                continue
            succ.append([idx[t]] if mn == 'j' else nxt + [idx[t]])
        elif mn in ('ret', 'jr') or (mn == 'jalr' and not ops.startswith('ra')):
            succ.append([])
        else:
            succ.append(nxt)
    # forward dataflow: state = frozenset of vtype strings, 'TOP' = unknown
    TOP = 'TOP'
    state = [None] * len(ins)
    state[0] = frozenset([TOP])
    work = [0]
    while work:
        k = work.pop()
        a, mn, ops = ins[k]
        s = state[k]
        if mn in ('vsetvli', 'vsetivli'):
            p = ops.split(',')
            out = frozenset([p[2] + ',' + p[3]])  # e.g. e32,m2
        elif mn == 'vsetvl' or mn == 'jalr' or mn in ('call', 'jal'):
            out = frozenset([TOP])  # register vtype or a call: unknown
        else:
            out = s
        for n in succ[k] or []:
            new = out if state[n] is None else state[n] | out
            if new != state[n]:
                state[n] = new
                work.append(n)
    for k, r in words:
        s = state[k]
        ok = s == frozenset(['e32,' + lmul]) and r in regs
        print('%s %s +0x%x vqdot vd=v%d vs2=v%d rs1=x%d: vtype on all paths %s (want e32,%s)' % (
            'ok  ' if ok else 'FAIL', f, ins[k][0] - ins[0][0], r[0], r[1], r[2], sorted(s) if s else 'unreachable', lmul))
        bad += not ok
for f, n in EXPECT_COUNT.items():
    if f in found and found[f] != n:
        print('FAIL %s: %d vqdot words, expected %d' % (f, found[f], n))
        bad += 1
if not found:
    print('FAIL: no vqdot words found')
    bad += 1
print('%s: %d vqdot words in %s' % ('FAIL' if bad else 'PASS', sum(found.values()), ', '.join(sorted(found))))
sys.exit(1 if bad else 0)
