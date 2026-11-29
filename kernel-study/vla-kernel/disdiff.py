# Per-function comparison of two `objdump -d --no-show-raw-insn` outputs of the same source module (2026-11-08,
# FP16-scale refactor check). Local .L labels (kept as symbols on RISC-V) are merged into the preceding function;
# addresses and label numbers are removed, so only the instruction sequence of each function is compared.
# usage: python3 -I disdiff.py [--hunks] OLD.dis NEW.dis [function ...]   (exit 1 if any listed / common function differs)
import re, sys
def funcs(path):
    out, cur = {}, None
    for line in open(path):
        m = re.match(r'^[0-9a-f]+ <(.+)>:$', line)
        if m:
            if not m.group(1).startswith('.L'):
                cur = m.group(1); out[cur] = []
            continue
        m = re.match(r'^\s+[0-9a-f]+:\s+(.*)$', line)
        if m and cur:
            ins = re.sub(r'\s*#.*$', '', m.group(1).strip())  # objdump's address annotations
            ins = re.sub(r'\b[0-9a-f]+ <', '<', ins)
            ins = re.sub(r'<\.L[^>]*>', '<L>', ins)
            ins = re.sub(r'<([^>+]+)\+0x[0-9a-f]+>', r'<\1+off>', ins)
            out[cur].append(ins)
    return out
# `li a2,N` = __LINE__ of an assert(), moved by edits elsewhere in the file: allowed only when followed by the
# assert's other two arguments (file and function strings: auipc a1 / mv a1,a1 / auipc a0 / mv a0,a0 in a .o)
def assert_line(ins, k):
    return (re.match(r'li\ta2,\d+$', ins[k]) is not None and len(ins) > k + 4 and
            [x.split(',')[0] for x in ins[k + 1:k + 5]] == ['auipc\ta1', 'mv\ta1', 'auipc\ta0', 'mv\ta0'])
hunks = '--hunks' in sys.argv
argv = [x for x in sys.argv if x != '--hunks']
a, b = funcs(argv[1]), funcs(argv[2])
names = argv[3:] or sorted(set(a) & set(b))
bad = 0
for f in names:
    if f not in a or f not in b:
        print('MISSING:', f, 'old' if f not in a else 'new'); bad += 1
    elif len(a[f]) == len(b[f]) and all(x == y or (assert_line(a[f], k) and assert_line(b[f], k))
                                         for k, (x, y) in enumerate(zip(a[f], b[f]))):
        print('same up to assert() line numbers:', f)
    elif a[f] != b[f]:
        bad += 1
        i = next(k for k in range(min(len(a[f]), len(b[f])) + 1) if k >= min(len(a[f]), len(b[f])) or a[f][k] != b[f][k])
        print('DIFF: %s (%d vs %d insns), first at %d: %r vs %r' % (f, len(a[f]), len(b[f]), i,
              a[f][i] if i < len(a[f]) else None, b[f][i] if i < len(b[f]) else None))
        if hunks:  # --hunks: print the unified diff of the instruction sequences
            import difflib
            for line in difflib.unified_diff(a[f], b[f], 'old', 'new', n=1, lineterm=''):
                print('   ', line)
print('only in old:', sorted(set(a) - set(b)))
print('only in new:', sorted(set(b) - set(a)))
print('compared %d, different %d' % (len(names), bad))
sys.exit(1 if bad else 0)
