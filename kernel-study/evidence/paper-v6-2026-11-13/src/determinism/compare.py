"""Bitwise comparison of logit-dump runs (2026-11-09).
usage: python3 -I compare.py RESULT_DIR   (host: needs numpy)
Compares every pair of cell dirs; prints, per pair:
identical or not, number of differing logits, max |diff|, max ULP distance, first differing row (prompt or gen),
whether the greedy tokens agree, and (if both have hashes.tsv) the first diverging graph node per decode call."""
import itertools
import os
import sys

import numpy as np


def load(d):
    a = np.fromfile(os.path.join(d, 'logits.f32'), dtype='<f4')
    meta = {}
    with open(os.path.join(d, 'tokens.txt')) as f:
        lines = f.read().split('\n')
    kv = lines[0].split()
    for i in range(0, len(kv), 2):
        meta[kv[i]] = int(kv[i + 1])
    meta['prompt'] = lines[1].split()[1:]
    meta['gen'] = lines[2].split()[1:]
    return a, meta


def ordered(x):
    # map float bits to a monotonic integer so that ULP distance = |ordered(a) - ordered(b)|
    i = x.view('<i4').astype(np.int64)
    return np.where(i >= 0, i, -2147483648 - i)


def first_node_diff(da, db):
    pa, pb = os.path.join(da, 'hashes.tsv'), os.path.join(db, 'hashes.tsv')
    if not (os.path.exists(pa) and os.path.exists(pb)):
        return None
    def rows(p):
        out = {}
        with open(p) as f:
            for line in f:
                c = line.rstrip('\n').split('\t')
                out.setdefault(int(c[0]), []).append(c[1:])
        return out
    ra, rb = rows(pa), rows(pb)
    res = []
    for call in sorted(set(ra) & set(rb)):
        for i, (x, y) in enumerate(zip(ra[call], rb[call])):
            if x[:3] != y[:3]:
                res.append(f'call {call}: graphs differ at node {i}: {x[:3]} vs {y[:3]}')
                break
            if x[3] != y[3]:
                res.append(f'call {call}: first diff node {i} {x[0]} ({x[1]}, {x[2]})')
                break
        else:
            res.append(f'call {call}: all {min(len(ra[call]), len(rb[call]))} nodes identical')
    return res


def compare(da, db):
    a, ma = load(da)
    b, mb = load(db)
    nv = ma['n_vocab']
    if len(a) != len(b):
        return [f'different sizes {len(a)} vs {len(b)}']
    d = a.view('<u4') != b.view('<u4')  # bits, so -0.0 != 0.0 and equal NaNs match
    ndiff = int(d.sum())
    first = int(np.argmax(d)) // nv if ndiff else None
    maxabs = float(np.max(np.abs(a[d].astype(np.float64) - b[d]))) if ndiff else 0.0
    maxulp = int(np.max(np.abs(ordered(a[d]) - ordered(b[d])))) if ndiff else 0
    np_ = ma['n_prompt']
    where = None if first is None else (f'prompt row {first}' if first < np_ else f'gen step {first - np_}')
    out = [f'identical: {ndiff == 0}; differing logits {ndiff}/{len(a)}; max|d| {maxabs:.3g}; max ULP {maxulp};'
           f' first diff {where}; greedy tokens equal: {ma["gen"] == mb["gen"]}']
    nd = first_node_diff(da, db)
    if nd:
        diffs = [x for x in nd if 'identical' not in x]
        out.append(f'nodes: {len(nd) - len(diffs)}/{len(nd)} calls identical; ' + ('; '.join(diffs[:3]) if diffs else ''))
    return out


def main():
    res = sys.argv[1]
    cells = sorted(d for d in os.listdir(res) if os.path.isfile(os.path.join(res, d, 'tokens.txt')))  # finished cells only
    for x, y in itertools.combinations(cells, 2):
        print(f'== {x}  vs  {y}')
        for line in compare(os.path.join(res, x), os.path.join(res, y)):
            print('   ' + line)


if __name__ == '__main__':
    main()
