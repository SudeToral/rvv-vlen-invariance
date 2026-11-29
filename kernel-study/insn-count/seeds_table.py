# R5: page-mapping seed variance of the traffic results (output of run-seeds.sh).
# usage: python3 insn-count/seeds_table.py SEEDS.txt
#   SEEDS.txt: the lines run-seeds.sh prints ("seed=N [k1l2ways=512] results: DIR")
# Per tokens, kernel and column: MAC-weighted fill B/MAC over the 4 Qwen shapes (VLEN 256), mean and
# min..max over seeds, and in how many seeds the kernel is below tuned vec_dot (vecdott).
# METRIC=wb (R7, 2026-11-05): memory columns (last level) = fills + kernel-data write-backs
# (mem_wbk + flushk, csim since 2026-11-05); SG L2 columns stay fills (L2 -> L3 write-backs untracked).
import csv
import os
import re
import statistics
import sys

shapes = [('896', '896'), ('128', '896'), ('4864', '896'), ('896', '4864')]
cols = [('k1', '1', 'l2_miss', 'K1 mem 1t'), ('k1t4', '4', 'l2_miss', 'K1 mem 4t'),
        ('sg2044', '1', 'l2_miss', 'SG L2 1t'), ('sg2044t4', '4', 'l2_miss', 'SG L2 4t'),
        ('sg2044', '1', 'l3_miss', 'SG mem 1t')]
wb = os.environ.get('METRIC') == 'wb'
if wb:
    cols.append(('sg2044t4', '4', 'l3_miss', 'SG mem 4t'))
    cols = [(c, n, lv, name + (' +wb' if 'mem' in name else '')) for c, n, lv, name in cols]
kernels = ['vecdot', 'vecdott', 'vlak', 'vlab', 'vlar']


def load(path):
    d = {}
    for r in csv.DictReader(open(path)):
        if r['vlen'] != '256':
            continue
        d[(r['kernel'], r['rows'], r['k'], r['tokens'], r['nth'], r['cache'], r['level'])] = (int(r['miss_lines']), int(r['macs']))
    return d


def agg(d, kn, tokens, cache, nth, level):
    m = b = 0
    for rows, k in shapes:
        v = d.get((kn, rows, k, tokens, nth, cache, level))
        if v is None:
            return None
        lines = v[0]
        if wb and (level == 'l3_miss' or cache.startswith('k1')):
            w1, w2 = d.get((kn, rows, k, tokens, nth, cache, 'mem_wbk')), d.get((kn, rows, k, tokens, nth, cache, 'flushk'))
            if w1 is None or w2 is None:
                return None
            lines += w1[0] + w2[0]
        m += lines * 64
        b += v[1]
    return m / b


runs = {}  # variant -> list of datasets
for line in open(sys.argv[1]):
    mo = re.match(r'seed=(\d+)( k1l2ways=512)? results: (\S+)', line.strip())
    if mo:
        variant = 'K1 L2 512-way' if mo.group(2) else 'as simulated in E7'
        path = os.path.join(mo.group(3), 'traffic.csv')
        runs.setdefault(variant, []).append(load(path))

for variant, data in runs.items():
    toks = sorted({key[3] for d in data for key in d}, key=int)
    for tokens in toks:
        what = 'fill (+wb for memory) B/MAC' if wb else 'fill B/MAC'
        print(f'\n{variant}, pp{tokens}, {len(data)} seeds: mean [min..max] {what}; (n below tuned vec_dot)')
        print('%-8s' % 'kernel' + ''.join('%30s' % c[3] for c in cols))
        for kn in kernels:
            cells = []
            for c, nth, lvl, _ in cols:
                vals = [agg(d, kn, tokens, c, nth, lvl) for d in data]
                ref = [agg(d, 'vecdott', tokens, c, nth, lvl) for d in data]
                if any(v is None for v in vals):
                    cells.append('-')
                    continue
                below = sum(v < r for v, r in zip(vals, ref) if r is not None)
                cells.append('%.4f [%.4f..%.4f] (%d)' % (statistics.mean(vals), min(vals), max(vals), below))
            if any(x != '-' for x in cells):
                print('%-8s' % kn + ''.join('%30s' % x for x in cells))
