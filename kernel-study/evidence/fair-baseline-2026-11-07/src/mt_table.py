# 4-thread shared-cache traffic table (run-mt.sh output, 2026-11-06).
# usage: python3 insn-count/mt_table.py RESULTS_DIR [RESULTS_DIR ...]  (merged; a later dir replaces the same
#        variant/cache/seed of an earlier one, e.g. frozen baselines first, then new kernel runs)
# Metric: memory bytes per MAC of the whole matmul = (last-level fills + kernel-data write-backs
# mem_wbk + flushk) x 64 / MACs of all threads; K1: L2 is the last level, SG2044: L3.
# Baselines: vecdot (upstream), vecdott (L2/2 rule), best vec_dot = the variant (vecdot, rule, tcN) with
# the lowest seed-mean per shape, tokens and cache (oracle tuning per cell, not per seed);
# ours: vlar (kernel default), vlab, vlak, vlav (token rule 2, 2026-11-06), best of ours chosen the same way.
# Aggregates: MAC-weighted over the shapes, mean [min..max] over seeds; "robust" = ordering holds in every
# seed and the difference exceeds both spreads (R5 criterion).
import glob
import os
import re
import statistics
import sys
from collections import defaultdict

data = defaultdict(dict)  # (variant, cache, rows, k, tokens) -> seed -> (bytes, macs)
for mt in [f for d in sys.argv[1:] for f in sorted(glob.glob(os.path.join(d, 'raw', '*.mt')))]:
    raw = os.path.dirname(mt)
    tag = os.path.basename(mt)[:-3]
    if os.path.exists(os.path.join(raw, tag + '.INVALID')):
        print('skipping invalid', tag)
        continue
    m = re.match(r'(.+)-(\d+)-(\d+)-(\d+)$', tag)
    label, rows, k, tokens = m.groups()
    macs = 0
    for t in range(4):
        for line in open(os.path.join(raw, f'{tag}.t{t}')):
            macs += int(re.search(r'macs=(\d+)', line).group(1))
    for line in open(mt):
        f = dict(x.split('=') for x in line.split()[1:])
        cache, seed = f['cache'], int(f['seed'])
        last = 'l3_miss_lines' if 'l3_miss_lines' in f else 'l2_miss_lines'
        lines = int(f[last]) + int(f['mem_wbk_lines']) + int(f['flushk_lines'])
        variant = re.sub(r'-(k1|sg)$', '', label)
        data[(variant, cache, rows, k, tokens)][seed] = (lines * 64, macs)

shapes = sorted({(r, k) for (_, _, r, k, _) in data}, key=lambda s: (int(s[1]), int(s[0])))
if os.environ.get('MT_SHAPES'):  # e.g. "2048x2048,512x2048": restrict the aggregate and per-shape lists
    keep = {tuple(x.split('x')) for x in os.environ['MT_SHAPES'].split(',')}
    shapes = [s for s in shapes if s in keep]
if os.environ.get('MT_TOKENS'):
    toks_keep = set(os.environ['MT_TOKENS'].split(','))
    data = defaultdict(dict, {key: v for key, v in data.items() if key[4] in toks_keep})
caches = sorted({c for (_, c, _, _, _) in data})
toks = sorted({t for (*_, t) in data}, key=int)
seeds = sorted({s for v in data.values() for s in v})


def mean(v, c, r, k, t):
    d = data.get((v, c, r, k, t))
    return statistics.mean(b / m for b, m in d.values()) if d and len(d) == len(seeds) else None


def best(prefixes, c, r, k, t, rb=True):
    """rb=False: leave out the row-block variants (vecdott-tcN-rbM, 2026-11-07)"""
    cands = [(mean(v, c, r, k, t), v) for (v, cc, rr, kk, tt) in data
             if cc == c and (rr, kk, tt) == (r, k, t) and any(v == p or v.startswith(p + '-tc') for p in prefixes)
             and (rb or '-rb' not in v)]
    cands = [x for x in cands if x[0] is not None]
    return min(cands)[1] if cands else None


def agg(choose, c, t):
    """per seed MAC-weighted B/MAC over shapes; choose(r, k) -> variant"""
    per = []
    for s in seeds:
        b = m = 0
        for r, k in shapes:
            v = choose(r, k)
            e = data.get((v, c, r, k, t), {}).get(s) if v else None
            if e is None:
                return None
            b, m = b + e[0], m + e[1]
        per.append(b / m)
    return per


def fmt(p):
    return '%.4f [%.4f..%.4f]' % (statistics.mean(p), min(p), max(p)) if p else '-'


for c in caches:
    for t in toks:
        print(f'\n{c}, pp{t}, {len(seeds)} seeds, 4 threads shared caches: memory B/MAC (fills + write-backs)')
        rows_out = {
            'vecdot (upstream)': lambda r, k: 'vecdot',
            'vecdott (L2/2 rule)': lambda r, k: 'vecdott',
            'best vec_dot (tc, rb 16)': lambda r, k: best(['vecdot', 'vecdott'], c, r, k, t, rb=False),
            'best vec_dot (oracle tc)': lambda r, k: best(['vecdot', 'vecdott'], c, r, k, t),
            'vlar (ours, default)': lambda r, k: 'vlar',
            'vlab': lambda r, k: 'vlab',
            'vlak': lambda r, k: 'vlak',
            'vlav (ours, rule 2)': lambda r, k: 'vlav',
            'vlaw (rule 2 + psum)': lambda r, k: 'vlaw',
            'best of ours (oracle)': lambda r, k: best(['vlar', 'vlab', 'vlak', 'vlav', 'vlaw'], c, r, k, t),
        }
        res = {name: agg(fn, c, t) for name, fn in rows_out.items()}
        for name, p in res.items():
            print(f'  {name:<26} {fmt(p)}')
        for ours, base in (('vlaw (rule 2 + psum)', 'best vec_dot (oracle tc)'),
                           ('vlaw (rule 2 + psum)', 'best vec_dot (tc, rb 16)'),
                           ('vlaw (rule 2 + psum)', 'vlav (ours, rule 2)'),
                           ('vlav (ours, rule 2)', 'best vec_dot (oracle tc)'),
                           ('vlav (ours, rule 2)', 'vlar (ours, default)'),
                           ('vlar (ours, default)', 'best vec_dot (oracle tc)'),
                           ('best of ours (oracle)', 'best vec_dot (oracle tc)'),
                           ('vlar (ours, default)', 'vecdott (L2/2 rule)')):
            a, b = res[ours], res[base]
            if not a or not b:
                continue
            rel = statistics.mean(a) / statistics.mean(b) - 1
            below = sum(x < y for x, y in zip(a, b))
            sep = max(a) < min(b) or min(a) > max(b)
            verdict = 'robust' if sep and below in (0, len(a)) else 'tie/not robust'
            print(f'  {ours} vs {base}: {rel:+.0%} ({below}/{len(a)} seeds below; {verdict})')
        print('  per shape: best vec_dot variant, its B/MAC, vlar B/MAC, ratio[, vlav/vlaw B/MAC, ratio]')
        for r, k in shapes:
            bv = best(['vecdot', 'vecdott'], c, r, k, t)
            bm, vm = mean(bv, c, r, k, t) if bv else None, mean('vlar', c, r, k, t)
            wm = mean('vlav', c, r, k, t)
            xm = mean('vlaw', c, r, k, t)
            if bm:
                extra = (f'  vlar {vm:.4f}  {vm / bm:.2f}x' if vm else '') + (f'  vlav {wm:.4f}  {wm / bm:.2f}x' if wm else '')
                extra += f'  vlaw {xm:.4f}  {xm / bm:.2f}x' if xm else ''
                print(f'    {r}x{k}: {bv:<14} {bm:.4f}{extra}')
