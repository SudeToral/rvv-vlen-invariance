# R2 datapath table: checks kdp (QEMU 10.1) against kcount (QEMU 8.2), then MAC-weighted work per MAC
# over the 4 Qwen shapes (seed 0x19b4a73d), prompt (128 tokens) and decode (1 token).
# usage: python3 insn-count/dp_table.py DATAPATH.csv [COUNTS.csv]
#   COUNTS.csv given: every run in both files must have identical instruction classes and checksum.
import csv
import sys

shapes = [('896', '896'), ('128', '896'), ('4864', '896'), ('896', '4864')]
order = [('vecdot', 'rv64-default'), ('vecdot', 'rv64-nozvfh'), ('x16', 'rv64-default'), ('base', 'rv64-default'),
         ('m2', 'rv64-default'), ('vla', 'rv64-default'), ('vlab', 'rv64-default'), ('vlar', 'rv64-default')]
same = ['macs', 'total', 'scalar', 'vsetvl', 'vmem', 'vother', 'checksum']


def key(r):
    return (r['kernel'], r['build'], r['vlen'], r['rows'], r['k'], r['tokens'], r['seed'])


dp = {key(r): r for r in csv.DictReader(open(sys.argv[1]))}
bad = [k for k, r in dp.items() if r['unk'] != '0']
assert not bad, f'unknown vector instructions: {bad}'

if len(sys.argv) > 2:
    ref = {key(r): r for r in csv.DictReader(open(sys.argv[2]))}
    common = sorted(set(dp) & set(ref))
    diff = [(k, c, dp[k][c], ref[k][c]) for k in common for c in same if dp[k][c] != ref[k][c]]
    print(f'check vs kcount: {len(common)} runs in both ({len(dp)} kdp, {len(ref)} kcount), '
          f'{len(diff)} differing fields')
    for d in diff[:20]:
        print('  DIFF', d)
    missing = sorted(set(dp) ^ set(ref))
    for m in missing[:10]:
        print('  only in one file:', m)

metrics = [('insn', 'total'), ('bits', 'bits'), ('occ', 'occ'), ('b128', 'b128'), ('b256', 'b256'), ('o128', 'o128')]
for tokens, label in (('128', 'prompt pp128'), ('1', 'decode')):
    print(f'\n{label}: per MAC, MAC-weighted over {len(shapes)} shapes')
    print(f'{"kernel":<8} {"build":<13} {"vlen":>5} ' + ' '.join(f'{m:>8}' for m, _ in metrics) + '  vl0/vinsn')
    for kn, build in order:
        for vlen in ('128', '256', '512', '1024'):
            rows = [dp.get((kn, build, vlen, r, k, tokens, '0x19b4a73d')) for r, k in shapes]
            if any(r is None for r in rows):
                continue
            macs = sum(int(r['macs']) for r in rows)
            vals = [sum(int(r[c]) for r in rows) / macs for _, c in metrics]
            vins = sum(int(r['vmem']) + int(r['vother']) for r in rows)
            vl0 = sum(int(r['vl0']) for r in rows) / vins
            print(f'{kn:<8} {build:<13} {vlen:>5} ' + ' '.join(f'{v:8.3f}' for v in vals) + f'  {vl0:.3f}')
