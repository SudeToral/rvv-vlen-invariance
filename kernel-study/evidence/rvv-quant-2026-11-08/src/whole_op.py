# Whole-MUL_MAT prompt instructions per MAC = kernel (frozen summaries) + activation quantization (qcount.csv) / rows,
# MAC-weighted over the 4 Qwen2.5-0.5B shapes, pp128 (2026-11-08). usage: python3 whole_op.py results/qcount/<UTC>/qcount.csv
import csv, sys
q = {}
for r in csv.DictReader(open(sys.argv[1])):
    if r['tokens'] == '128' and r['vlen'] == '128':
        q[(r['mode'], int(r['k']))] = float(r['per_value'])
shapes = [(896, 896), (128, 896), (4864, 896), (896, 4864)]
macs = sum(r * k for r, k in shapes)
def quant(mode):
    return sum(r * k * q[(mode, k)] / r for r, k in shapes) / macs
kern = {  # prompt instr/MAC, kernel only: evidence/zvqdotq-2026-11-08/summary.txt, evidence/q4_0-2026-11-08/summary.txt
    'Q8_0 vec_dot': ('vecdot', [0.604] * 4), 'Q8_0 ours vlax': ('repack', [0.232, 0.118, 0.060, 0.057]),
    'Q8_0 ours Zvqdotq': ('repack44', [0.139, 0.070, 0.036, 0.019]),
    'Q4_0 vec_dot': ('vecdot', [0.822] * 4), 'Q4_0 ours q4i': ('repack', [0.206, 0.103, 0.052, 0.050])}
print('quantization instr/MAC (MAC-weighted):', {m: round(quant(m), 4) for m in ('repack', 'vecdot', 'repack44')})
print('%-18s %s' % ('kernel', '  '.join('VLEN %-4d kern -> whole (quant share)' % v for v in (128, 256, 512, 1024))))
whole = {}
for name, (mode, ks) in kern.items():
    whole[name] = [k + quant(mode) for k in ks]
    print('%-18s %s' % (name, '  '.join('%.3f -> %.4f (%2.0f%%)       ' % (k, w, 100 * quant(mode) / w) for k, w in zip(ks, whole[name]))))
for a, b in (('Q8_0 vec_dot', 'Q8_0 ours vlax'), ('Q4_0 vec_dot', 'Q4_0 ours q4i'), ('Q8_0 ours vlax', 'Q8_0 ours Zvqdotq')):
    print('%s / %s: kernel-only %s  whole op %s' % (a, b, ' '.join('%.2fx' % (x / y) for x, y in zip(kern[a][1], kern[b][1])),
          ' '.join('%.2fx' % (x / y) for x, y in zip(whole[a], whole[b]))))
