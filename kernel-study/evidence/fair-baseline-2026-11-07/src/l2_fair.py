# L2 traffic (L1 misses x 64 / MAC) of the best-memory vec_dot variant vs vlaw, K1 16-way, pp512, 3-seed mean.
# usage (from this evidence dir): python3 src/l2_fair.py > l2-traffic-fair.txt
import glob, os, re, statistics
B = '../blocking-v2-2026-11-06/raw/'
dirs = [B + x for x in ['v2-dev-a', 'qwen15-heldout-a', 'vlaw-dev-a', 'llama-heldout-a']] + \
       ['../mt-shared-2026-11-06/k1-16-512way', 'raw/rb-sweep-1', 'raw/rb-sweep-2']
mem, l2 = {}, {}
for d in dirs:
    for f in glob.glob(d + '/raw/*-512.mt'):
        tag = os.path.basename(f)[:-3]
        v, r, k = re.match(r'(.+)-(\d+)-(\d+)-512$', tag).groups()
        v = re.sub(r'-k1$', '', v)
        macs = sum(int(re.search(r'macs=(\d+)', l).group(1)) for t in range(4) for l in open(f'{d}/raw/{tag}.t{t}'))
        for line in open(f):
            x = dict(a.split('=') for a in line.split()[1:])
            if x['cache'] != 'k1c16':
                continue
            mem.setdefault((v, r, k), {})[x['seed']] = (int(x['l2_miss_lines']) + int(x['mem_wbk_lines']) + int(x['flushk_lines'])) * 64 / macs
            l2.setdefault((v, r, k), {})[x['seed']] = int(x['l1_miss_lines']) * 64 / macs
shapes = [('128', '896'), ('896', '896'), ('4864', '896'), ('256', '1536'), ('1536', '1536'), ('8960', '1536'), ('896', '4864'),
          ('1536', '8960'), ('512', '2048'), ('2048', '2048'), ('8192', '2048'), ('2048', '8192')]
print('K1 16-way pp512 (seed mean): best-memory vec_dot variant vs vlaw; mem = memory B/MAC, L2 = L1-miss B/MAC (L2 traffic)')
for r, k in shapes:
    c = [(statistics.mean(v.values()), n) for (n, rr, kk), v in mem.items() if (rr, kk) == (r, k) and n.startswith('vecdot') and len(v) == 3]
    bm, bn = min(c)
    w = ('vlaw', r, k)
    lb, lw = statistics.mean(l2[(bn, r, k)].values()), statistics.mean(l2[w].values())
    print(f'{r}x{k:<5} vec_dot {bn:<18} mem {bm:.4f} L2 {lb:.3f} | vlaw mem {statistics.mean(mem[w].values()):.4f} L2 {lw:.3f} | L2 ratio vec_dot/vlaw {lb / lw:.1f}x')
