# R1 ablation table (review 2026-11-02): MAC-weighted fill bytes per MAC over the 4 Qwen shapes, pp128.
# usage: [TOKENS=512] python3 insn-count/r1_table.py ALL.csv [TELL_LABEL=TELL.csv ...]
#   ALL.csv: run-traffic.sh output with all kernels; TELL csvs: TELL=num/den runs (labelled e.g. "/2=...")
import csv
import os
import sys

tokens = os.environ.get('TOKENS', '128')

shapes = [('896', '896'), ('128', '896'), ('4864', '896'), ('896', '4864')]
cols = [('k1', '1', 'l2_miss', 'K1 mem 1t'), ('k1t4', '4', 'l2_miss', 'K1 mem 4t'),
        ('sg2044', '1', 'l2_miss', 'SG L2 1t'), ('sg2044t4', '4', 'l2_miss', 'SG L2 4t'),
        ('sg2044', '1', 'l3_miss', 'SG mem 1t')]
order = ['vecdot', 'vecdott', 'x16', 'x16t', 'vla', 'vlat', 'vlak', 'vlab', 'vlar']

data = {}


def load(path, suffix=''):
    for r in csv.DictReader(open(path)):
        key = (r['kernel'] + suffix, r['vlen'], r['rows'], r['k'], r['tokens'], r['nth'], r['cache'], r['level'])
        data[key] = (int(r['miss_lines']), int(r['macs']))


load(sys.argv[1])
names = list(order)
for arg in sys.argv[2:]:
    label, path = arg.split('=', 1)
    load(path, label)
    names += [n + label for n in order]


def agg(name, vlen, cache, nth, level):
    m = b = 0
    for rows, k in shapes:
        v = data.get((name, vlen, rows, k, tokens, nth, cache, level))
        if v is None:
            return None
        m += v[0] * 64
        b += v[1]
    return m / b


for vlen in ('128', '256'):
    print(f'\nVLEN {vlen}, pp{tokens}, MAC-weighted over 4 Qwen shapes, fill B/MAC')
    print('%-10s' % 'kernel' + ''.join('%12s' % c[3] for c in cols))
    for name in names:
        vals = [agg(name, vlen, c, n, l) for c, n, l, _ in cols]
        if all(v is None for v in vals):
            continue
        print('%-10s' % name + ''.join('%12s' % ('-' if v is None else '%.4f' % v) for v in vals))
