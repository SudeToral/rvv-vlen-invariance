# Regenerates the summary tables of evidence/fp16-scales-2026-11-08 from raw/ (instructions, datapath bits, traffic).
# usage: python3 -I src/summary.py   (from the evidence directory or anywhere; paths are relative to this file)
import collections, csv, glob, os, re

E = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED = '0x19b4a73d'


def per_mac(path, col):
    """MAC-weighted col/MAC over the 4 Qwen2.5-0.5B shapes, per (kernel, build, vlen, tokens); checksum pairs"""
    acc = collections.defaultdict(lambda: [0.0, 0])
    cs = collections.defaultdict(dict)
    for r in csv.DictReader(open(path)):
        if r['seed'] != SEED:
            continue
        a = acc[(r['kernel'], r['build'], r['vlen'], r['tokens'])]
        a[0] += float(r[col])
        a[1] += int(r['macs'])
        if r['build'] == 'rv64-default':
            cs[(r['vlen'], r['rows'], r['k'], r['tokens'])][r['kernel']] = r['checksum']
    bad = sum(1 for v in cs.values() if v.get('vlax') != v.get('vlaxh') or v.get('q4i') != v.get('q4ih'))
    return acc, bad, len(cs)


def table(title, path, col, rel):
    acc, bad, n = per_mac(path, col)
    f = lambda kn, v, t, b='rv64-default': acc[(kn, b, v, t)][0] / acc[(kn, b, v, t)][1]
    print('\n' + title)
    print('checksums FP16 == FP32 scales: %d of %d cells differ' % (bad, n))
    print('| VLEN | tokens | vlax | vlaxh | diff | q4i | q4ih | diff | vec_dot Q8_0 (no-Zvfh build) | vec_dot q4_0 |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for t in ['128', '1']:
        for v in ['128', '256', '512', '1024']:
            a, b, q, qh = f('vlax', v, t), f('vlaxh', v, t), f('q4i', v, t), f('q4ih', v, t)
            d = (lambda x, y: '%+.1f%%' % ((y / x - 1) * 100)) if rel else (lambda x, y: '%+.1f' % (y - x))
            fmt = '%.4f' if rel else '%.1f'
            print('| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |' % (
                v, t, fmt % a, fmt % b, d(a, b), fmt % q, fmt % qh, d(q, qh), fmt % f('vecdot', v, t, 'rv64-nozvfh'),
                fmt % f('q4vd', v, t)))


def traffic():
    d = glob.glob(os.path.join(E, 'raw', 'repl', '*'))[0]
    rows = {}
    for mt in sorted(glob.glob(os.path.join(d, 'raw', '*.mt'))):
        tag = os.path.basename(mt)[:-3]
        macs = sum(int(re.search(r'macs=(\d+)', open(mt[:-3] + '.t%d' % t).read()).group(1)) for t in range(4))
        mem = []
        for line in open(mt):
            fl = dict(kv.split('=') for kv in line.split()[1:])
            mem.append((int(fl['l2_miss_lines']) + int(fl['mem_wbk_lines']) + int(fl['flushk_lines'])) * 64 / macs)
        rows[tag] = sum(mem) / len(mem)
    print('\nMemory B/MAC, K1 4 threads, 16-way shared L2, LRU seeds 1-3 (mean)')
    print('| shape | tokens | vlax | vlaxh | ratio | q4i | q4ih | ratio | vec_dot Q8_0 | vec_dot q4_0 |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for t in ['1', '512']:
        for s in ['896-896', '896-4864', '2048-2048', '2048-8192']:
            g = lambda kn: rows.get('%s-k1-%s-%s' % (kn, s, t))
            o = lambda x: '%.4f' % x if x is not None else '-'
            print('| %s | %s | %s | %s | %.3f | %s | %s | %.3f | %s | %s |' % (
                s.replace('-', 'x'), t, o(g('vlax')), o(g('vlaxh')), g('vlaxh') / g('vlax'), o(g('q4i')), o(g('q4ih')),
                g('q4ih') / g('q4i'), o(g('vecdot')), o(g('q4vd'))))


table('Instructions per MAC (kcount), MAC-weighted over the 4 Qwen2.5-0.5B shapes',
      glob.glob(os.path.join(E, 'raw', 'insn-count', '*', 'counts.csv'))[0], 'total', True)
table('Datapath bits per MAC (kdp, vl x widest EEW), same weighting',
      glob.glob(os.path.join(E, 'raw', 'datapath', '*', 'datapath.csv'))[0], 'bits', False)
traffic()
