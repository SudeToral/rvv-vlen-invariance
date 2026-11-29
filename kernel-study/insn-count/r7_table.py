# R7 table: csim vs pysim per case (must match exactly), then the outlier diagnostics: L2 miss lines
# per MAC x 64 (bytes/MAC) for csim, fully associative, kernel-only, both, cold, and the R4 model.
# usage: python3 insn-count/r7_table.py RESULTS_DIR [MODEL_COMPARE.csv]
import csv
import glob
import os
import sys


def parse(path):
    d = {}
    for line in open(path):
        f = line.split()
        if not f:
            continue
        if f[0] == 'csim' and f[1].startswith('cache='):
            d[f[1][6:]] = {k: int(v) for k, v in (x.split('=') for x in f[2:])}
        elif f[0] == 'driver':
            d['driver'] = dict(x.split('=') for x in f[1:])
        elif f[0].startswith('trace_records='):
            d['records'] = int(f[0].split('=')[1])
    return d


raw = os.path.join(sys.argv[1], 'raw')
model = {}
if len(sys.argv) > 2:
    for r in csv.DictReader(open(sys.argv[2])):
        model[(r['kernel'], r['rows'], r['k'], r['tokens'])] = float(r['model'])

print('differential test (every counter of every hierarchy):')
ok = True
for c in sorted(glob.glob(os.path.join(raw, '*.csim'))):
    tag = os.path.basename(c)[:-5]
    a, b = parse(c), parse(c[:-5] + '.py')
    caches = [k for k in a if k not in ('driver', 'records')]
    same = all({k: v for k, v in b[h].items() if k != 'cold'} == a[h] for h in caches)
    ok &= same
    print(f'  {tag:<28} records={a["records"]:>10} caches={",".join(caches):<36} {"MATCH" if same else "DIFFER"}')
print('ALL MATCH' if ok else 'MISMATCH FOUND')

print('\noutliers, K1 L2 512-way: L2 fill bytes per MAC')
print(f'{"case":<26} {"csim":>7} {"full":>7} {"konly":>7} {"full+k":>7} {"cold":>7} {"model":>7}  model/csim')
for c in sorted(glob.glob(os.path.join(raw, 'o-*.csim'))):
    tag = os.path.basename(c)[:-5]
    a = parse(c)
    dr = a['driver']
    macs = int(dr['macs'])
    v = lambda d: d['k1x']['l2_miss_lines'] * 64 / macs
    full, ko, fk = (parse(c[:-5] + s) for s in ('.full', '.konly', '.fullkonly'))
    cold = parse(c[:-5] + '.py')['k1x']['cold'] * 64 / macs
    m = model.get((dr['kernel'], dr['rows'], dr['k'], dr['tokens']))
    ms = f'{m:7.4f}  {m / v(a):.2f}' if m else '      -'
    print(f'{tag:<26} {v(a):7.4f} {v(full):7.4f} {v(ko):7.4f} {v(fk):7.4f} {cold:7.4f} {ms}')
