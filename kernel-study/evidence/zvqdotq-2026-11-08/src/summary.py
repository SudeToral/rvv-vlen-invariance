# Instructions (kcount) and datapath bits (kdp) per MAC, MAC-weighted over the 4 Qwen2.5-0.5B shapes, rv64-default.
# usage (from this evidence dir): python3 src/summary.py > summary.txt
import csv, collections
def agg(f, bits, only=None):
    a = collections.defaultdict(lambda: [0, 0, 0, 0])
    for r in csv.DictReader(open(f)):
        # one seed per cell (the 896x896x128 sanity seeds would count that shape three times; review m4)
        if r['build'] != 'rv64-default' or r['seed'] != '0x19b4a73d' or (only and r['kernel'] not in only):
            continue
        k = (r['kernel'], int(r['vlen']), 'pp' if r['tokens'] != '1' else 'tg')
        x = a[k]; x[0] += int(r['total']); x[1] += int(r['macs']); x[2] += int(r['scalar'])
        if bits:
            x[3] += float(r['bits'])
    return a
c = agg('raw/counts-final/counts.csv', False, {'x16', 'vlaw', 'vlax', 'vlaq'})
d = agg('raw/datapath-final/datapath.csv', True, {'x16', 'vlaw', 'vlax', 'vlaq'})
# vec_dot (default build, all 4 shapes) only exists in the vlax runs (same unchanged libggml; review m4)
c.update(agg('raw/counts-vlax/counts.csv', False, {'vecdot'}))
d.update(agg('raw/datapath-vlax/datapath.csv', True, {'vecdot'}))
print('MAC-weighted, 4 Qwen2.5-0.5B shapes, seed 0x19b4a73d, GCC 14, 1 thread; instr = kcount (QEMU 8.2.2+zvqdotq), bits = kdp (QEMU 10.1.2+zvqdotq); vec_dot from the vlax runs')
for ph in ('pp', 'tg'):
    for v in (128, 256, 512, 1024):
        line = []
        for kn in ('vecdot', 'x16', 'vlaw', 'vlax', 'vlaq'):
            k = (kn, v, ph)
            if k in c:
                t, m, sc, _ = c[k]
                b = d[k][3] / d[k][1] if k in d else float('nan')
                line.append(f"{kn} {t/m:.3f}/{b:.1f}")
        print(f"{ph} VLEN {v:<5} " + "  ".join(line))
