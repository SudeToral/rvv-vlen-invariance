# Blocking sweep table (run-sweep.sh output, 2026-11-06): memory B/MAC (fills + kernel-data write-backs)
# per forced token block ty (4-token groups) x k-chunk kb, per hierarchy; best cell; checksum check;
# reference: the kernel's current rule (vlar) and the oracle-tuned vec_dot from the frozen 4t runs.
# usage: python3 insn-count/sweep_table.py SWEEP_DIR MT_8WAY_DIR MT_16_512_DIR
import glob
import os
import re
import sys
from collections import defaultdict


def load(path, tag):
    macs, sums = 0, []
    for t in range(4):
        txt = open(os.path.join(path, f'{tag}.t{t}')).read()
        macs += int(re.search(r'macs=(\d+)', txt).group(1))
        sums.append(re.search(r'checksum=(\S+)', txt).group(1))
    out = {}
    for line in open(os.path.join(path, f'{tag}.mt')):
        f = dict(x.split('=') for x in line.split()[1:])
        if f['seed'] != '1':
            continue
        out[f['cache']] = (int(f['l2_miss_lines']) + int(f['mem_wbk_lines']) + int(f['flushk_lines'])) * 64 / macs
    return out, tuple(sums)


raw = os.path.join(sys.argv[1], 'raw')
grid = defaultdict(dict)  # cell -> (ty, kb) -> values
sums = defaultdict(set)
for mt in glob.glob(os.path.join(raw, '*.mt')):
    tag = os.path.basename(mt)[:-3]
    m = re.match(r'vlas-ty(\d+)-kb(\d+)-(\d+)-(\d+)-(\d+)$', tag)
    ty, kb, rows, k, tokens = map(int, m.groups())
    v, s = load(raw, tag)
    grid[(rows, k, tokens)][(ty, kb)] = v
    sums[(rows, k, tokens)].add(s)


def ref(rows, k, tokens):
    """current rule (vlar) and best vec_dot per hierarchy, from the frozen 4t runs"""
    r = {}
    for d, caches in ((sys.argv[2], ['k1c']), (sys.argv[3], ['k1c16', 'k1c512'])):
        rd = os.path.join(d, 'raw')
        c = f'{rows}-{k}-{tokens}'
        for cache in caches:
            vl = load(rd, f'vlar-k1-{c}')[0][cache]
            vd = min(load(rd, os.path.basename(p)[:-3])[0][cache]
                     for p in glob.glob(os.path.join(rd, f'vecdot*-{c}.mt')) if '-sg-' not in p)
            r[cache.replace('k1c', 'k1x') if cache == 'k1c' else cache] = (vl, vd)
    return r


for cell in sorted(grid):
    rows, k, tokens = cell
    print(f'\n{rows}x{k} pp{tokens}: checksums identical across settings: {len(sums[cell]) == 1}')
    rf = ref(*cell)
    caches = sorted(next(iter(grid[cell].values())))
    tys = sorted({t for t, _ in grid[cell]})
    kbs = sorted({b for _, b in grid[cell]})
    for c in caches:
        key = 'k1x' if c == 'k1c' else c
        vl, vd = rf[key]
        best = min(grid[cell], key=lambda tk: grid[cell][tk][c])
        bv = grid[cell][best][c]
        print(f'  {c}: rule (vlar) {vl:.4f}, best vec_dot {vd:.4f}; best forced ty={best[0]} kb={best[1]}: '
              f'{bv:.4f} ({bv / vd - 1:+.0%} vs best vec_dot)')
        print('    ty\\kb ' + ''.join(f'{b:>8}' for b in kbs))
        for t in tys:
            print(f'    {t:>5} ' + ''.join(f'{grid[cell][(t, b)][c]:8.4f}' if (t, b) in grid[cell] else '       -' for b in kbs))
