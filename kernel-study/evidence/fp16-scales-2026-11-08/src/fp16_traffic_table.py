# Table for run-fp16-traffic.sh (2026-11-08): memory B/MAC = (l2_miss + mem_wbk + flushk) x 64 / MACs of all 4 threads
# (as mt_table.py / M5), mean and range over the LRU seeds; L2 B/MAC = l1_miss x 64 / MACs; FP16 / FP32 ratios.
# usage: python3 fp16_traffic_table.py results/repl/<UTC>   (run from a directory without an inspect.py)
import glob, os, re, sys
d = sys.argv[1]
rows = {}
for mt in sorted(glob.glob(os.path.join(d, 'raw', '*.mt'))):
    tag = os.path.basename(mt)[:-3]
    macs = 0
    for t in range(4):
        m = re.search(r'macs=(\d+)', open(mt[:-3] + '.t%d' % t).read())
        macs += int(m.group(1))
    mem, l2 = [], []
    for line in open(mt):
        f = dict(kv.split('=') for kv in line.split()[1:])
        mem.append((int(f['l2_miss_lines']) + int(f['mem_wbk_lines']) + int(f['flushk_lines'])) * 64 / macs)
        l2.append(int(f['l1_miss_lines']) * 64 / macs)
    rows[tag] = (sum(mem) / len(mem), min(mem), max(mem), sum(l2) / len(l2))
print('K1 16-way shared L2, 4 threads, LRU seeds 1-3; memory B/MAC = (l2_miss + mem_wbk + flushk) x 64 / MACs of all '
      '4 threads; L2 B/MAC = l1_miss x 64 / MACs')
for tag, (m, lo, hi, l2) in sorted(rows.items(), key=lambda kv: (int(kv[0].split('-')[-1]), kv[0])):
    print('%-26s mem %.4f [%.4f..%.4f]  L2 %.3f' % (tag, m, lo, hi, l2))
print('\nFP16 / FP32 scales (memory B/MAC):')
for tag in sorted(rows):
    kn, rest = tag.split('-', 1)
    if kn in ('vlaxh', 'q4ih'):
        base = kn[:-1] + '-' + rest
        if base in rows:
            print('%-26s %.4f / %.4f = %.3f   L2 %.3f / %.3f = %.3f' % (tag, rows[tag][0], rows[base][0],
                  rows[tag][0] / rows[base][0], rows[tag][3], rows[base][3], rows[tag][3] / rows[base][3]))
