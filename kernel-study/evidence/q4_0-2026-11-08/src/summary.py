# Q4_0 instructions / datapath bits per MAC, MAC-weighted over the 4 Qwen2.5-0.5B shapes, seed 0x19b4a73d, rv64-default.
# usage (from this evidence dir): python3 src/summary.py > summary.txt
import csv, collections
def agg(f, bits, keep):
    a = collections.defaultdict(lambda: [0, 0, 0])
    for r in csv.DictReader(open(f)):
        if r['seed'] != '0x19b4a73d' or r['build'] != 'rv64-default' or r['kernel'] not in keep:
            continue
        k = (r['kernel'], int(r['vlen']), 'pp' if r['tokens'] != '1' else 'tg')
        x = a[k]; x[0] += int(r['total']); x[1] += int(r['macs'])
        if bits:
            x[2] += float(r['bits'])
    return a
c = agg('raw/counts-q4i/counts.csv', False, {'q4x', 'q4i', 'q4vd', 'q4x16'})
d = agg('raw/datapath-q4i/datapath.csv', True, {'q4x', 'q4i', 'q4vd', 'q4x16'})
c.update(agg('raw/counts-q4x/counts.csv', False, {'vlax', 'q4w'}))
d.update(agg('raw/datapath-q4x/datapath.csv', True, {'vlax', 'q4w'}))
print('instr/MAC / bits/MAC (kcount, kdp); q4w/q4x/q4i = ours narrow / wide / wide+int16; q4vd, q4x16 = upstream; vlax = our Q8_0')
for ph in ('pp', 'tg'):
    for v in (128, 256, 512, 1024):
        out = [f"{kn} {c[(kn, v, ph)][0] / c[(kn, v, ph)][1]:.3f}/{d[(kn, v, ph)][2] / d[(kn, v, ph)][1]:.1f}"
               for kn in ('q4vd', 'q4x16', 'q4w', 'q4x', 'q4i', 'vlax') if (kn, v, ph) in c]
        print(ph, 'VLEN', v, '  '.join(out))
