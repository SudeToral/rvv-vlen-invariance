# R2 datapath table: checks kdp (QEMU 10.1) against kcount (QEMU 8.2), then MAC-weighted work per MAC
# over the 4 Qwen shapes (seed 0x19b4a73d), prompt (128 tokens) and decode (1 token).
# usage: [BUILD=rv64-clang] python3 insn-count/dp_table.py DATAPATH.csv [COUNTS.csv]
#   COUNTS.csv given: every run in both files must have identical instruction classes and checksum.
# With kdp's memory / whole-register-move columns (since the R2 review), also prints sensitivity
# models per DLEN <= VLEN, as ratios to vec_dot (default build), lower = better:
#   shared  = beats, loads and ALU in one DLEN-wide pipe
#   split   = max(ALU beats, memory beats): separate load/store unit, perfect overlap
#   nocopy  = shared without vmv<nr>r.v (compiler register copies)
#   issueN  = max(instructions / N, shared beats), N = instructions issued per cycle (scalar incl.)
#   issueNs = max(instructions / N, ALU beats, memory beats)
import csv
import os
import sys

dflt = os.environ.get('BUILD', 'rv64-default')  # build of the main table (rv64-clang: compiler check)

shapes = [('896', '896'), ('128', '896'), ('4864', '896'), ('896', '4864')]
order = [('vecdot', dflt), ('vecdot', 'rv64-nozvfh'), ('x16', dflt), ('base', dflt), ('m2', dflt), ('vla', dflt),
         ('vlab', dflt), ('vlar', dflt), ('vlap', dflt)]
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

if 'mbits' not in next(iter(dp.values())):
    sys.exit(0)


def agg(kn, build, vlen, tokens, col):
    rows = [dp.get((kn, build, vlen, r, k, tokens, '0x19b4a73d')) for r, k in shapes]
    if any(r is None for r in rows):
        return None
    return sum(int(r[col]) for r in rows) / sum(int(r['macs']) for r in rows)


def models(kn, build, vlen, tokens, d):
    g = lambda c: agg(kn, build, vlen, tokens, c)
    if g('total') is None:
        return None
    insn, sh, mem, wm = g('total'), g(f'b{d}'), g(f'm{d}'), g(f'w{d}')
    alu = sh - mem
    return {'shared': sh, 'split': max(alu, mem), 'nocopy': sh - wm, 'issue1': max(insn, sh),
            'issue2': max(insn / 2, sh), 'issue2s': max(insn / 2, alu, mem)}


names = ['shared', 'split', 'nocopy', 'issue1', 'issue2', 'issue2s']
for tokens, label in (('128', 'prompt pp128'), ('1', 'decode')):
    print(f'\n{label}: bits per MAC split (ALU / memory / register copies), MAC-weighted')
    print(f'{"kernel":<8} {"vlen":>5} {"alu":>8} {"mem":>8} {"copies":>8}')
    for kn, build in order:
        if build != dflt:
            continue
        for vlen in ('128', '256', '512', '1024'):
            b = agg(kn, build, vlen, tokens, 'bits')
            if b is None:
                continue
            m, w = agg(kn, build, vlen, tokens, 'mbits'), agg(kn, build, vlen, tokens, 'wbits')
            print(f'{kn:<8} {vlen:>5} {b - m - w:8.2f} {m:8.2f} {w:8.2f}')
    print(f'\n{label}: cost models per MAC as ratio to vec_dot (absolute vec_dot value in brackets)')
    print(f'{"kernel":<8} {"vlen":>5} {"dlen":>5} ' + ' '.join(f'{n:>15}' for n in names))
    for kn, build in order:
        if kn == 'vecdot' or build != dflt:
            continue
        for vlen in ('128', '256', '512', '1024'):
            for d in (64, 128, 256, 512):
                if d > int(vlen):
                    continue
                m, ref = models(kn, build, vlen, tokens, d), models('vecdot', dflt, vlen, tokens, d)
                if m is None:
                    continue
                print(f'{kn:<8} {vlen:>5} {d:>5} ' + ' '.join(f'{m[n] / ref[n]:6.3f} [{ref[n]:6.3f}]' for n in names))
