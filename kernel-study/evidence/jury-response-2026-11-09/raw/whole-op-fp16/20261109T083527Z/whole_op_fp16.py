# Whole-MUL_MAT prompt instructions per MAC for the FP16-scale DEFAULT kernels (jury review 2026-11-09).
# Same method as evidence/rvv-quant-2026-11-08/src/whole_op.py: kernel + activation quantization (RVV quantizers,
# qcount VLEN 128 per-value costs, used for every VLEN as in the original) / rows, MAC-weighted over the 4 shapes.
# Kernel numbers: evidence/fp16-scales-2026-11-08/summary.txt (one counting run incl. vec_dot).
# usage: python3 whole_op_fp16.py evidence/rvv-quant-2026-11-08/raw/qcount/20261108T145842Z/qcount.csv
import csv, sys
q = {}
for r in csv.DictReader(open(sys.argv[1])):
    if r['tokens'] == '128' and r['vlen'] == '128':
        q[(r['mode'], int(r['k']))] = float(r['per_value'])
shapes = [(896, 896), (128, 896), (4864, 896), (896, 4864)]
macs = sum(r * k for r, k in shapes)
def quant(mode):
    return sum(r * k * q[(mode, k)] / r for r, k in shapes) / macs
kern = {
    'Q8_0 vec_dot': ('vecdot', [0.6043] * 4), 'Q8_0 ours (FP16 default)': ('repack', [0.2359, 0.1195, 0.0613, 0.0584]),
    'Q4_0 vec_dot': ('vecdot', [0.8224] * 4), 'Q4_0 ours (FP16 default)': ('repack', [0.2114, 0.1061, 0.0535, 0.0515])}
whole = {n: [k + quant(m) for k in ks] for n, (m, ks) in kern.items()}
for n in kern:
    print('%-26s whole-op instr/MAC: %s' % (n, '  '.join('%.4f' % w for w in whole[n])))
for a, b in (('Q8_0 vec_dot', 'Q8_0 ours (FP16 default)'), ('Q4_0 vec_dot', 'Q4_0 ours (FP16 default)')):
    print('%s / %s, VLEN 128/256/512/1024: kernel-only %s | whole op %s' % (a, b,
          ' '.join('%.2fx' % (x / y) for x, y in zip(kern[a][1], kern[b][1])),
          ' '.join('%.2fx' % (x / y) for x, y in zip(whole[a], whole[b]))))
