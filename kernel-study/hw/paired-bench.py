#!/usr/bin/env python3
"""Paired A/B summary for llama-bench JSONL (added 2026-11-24 for the Q4_0 row-dot silicon protocol, v2 Sec. 5).

usage: python3 -I hw/paired-bench.py BASELINE.jsonl CANDIDATE.jsonl [--csv OUT.csv]

Each file holds one llama-bench record per line (-r 1, -o jsonl), in pair order: the i-th record of a given
(test, threads, fa, n_depth) in BASELINE and the i-th in CANDIDATE form pair i. The AB/BA run order does not matter
here; record it separately.
Per pair: r_i = ln(t_cand / t_base), where t = avg_ns of that record (time for the whole test, lower = faster).
Report: n pairs, the mean of r and its 95% t-interval, converted to % change in time = 100*(exp(x)-1).
Negative % = the candidate is faster. If the interval contains 0 the verdict is "inconclusive".
"""
import csv, json, math, statistics as st, sys

# two-sided 95% Student t quantiles, df 1..30 (standard table); df > 30 uses 1.96 + small correction
T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
        2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]


def t975(df):
    return T975[df - 1] if df <= 30 else 1.96 + 2.4 / df


def load(path):
    groups = {}
    for line in open(path):
        line = line.strip()
        if not line.startswith('{'):
            continue
        j = json.loads(line)
        test = f"pp{j['n_prompt']}" if j['n_prompt'] else f"tg{j['n_gen']}"
        key = (test, j['n_threads'], int(bool(j.get('flash_attn'))), j.get('n_depth', 0))
        groups.setdefault(key, []).append(float(j['avg_ns']))
    return groups


def main(argv):
    if len(argv) < 2:
        sys.exit(__doc__)
    base, cand = load(argv[0]), load(argv[1])
    out = []
    for key in sorted(set(base) | set(cand)):
        b, c = base.get(key, []), cand.get(key, [])
        if len(b) != len(c):
            print(f"WARNING {key}: {len(b)} baseline vs {len(c)} candidate records; pairs need equal counts",
                  file=sys.stderr)
        n = min(len(b), len(c))
        if n < 2:
            print(f"SKIP {key}: fewer than 2 pairs", file=sys.stderr)
            continue
        r = [math.log(c[i] / b[i]) for i in range(n)]
        m, s = st.mean(r), st.stdev(r)
        h = t975(n - 1) * s / math.sqrt(n)
        pct = lambda x: 100 * (math.exp(x) - 1)
        lo, hi = pct(m - h), pct(m + h)
        verdict = 'inconclusive' if lo <= 0 <= hi else ('candidate faster' if hi < 0 else 'candidate slower')
        test, th, fa, d = key
        out.append(dict(test=test, threads=th, fa=fa, depth=d, pairs=n,
                        time_change_pct=round(pct(m), 3), ci95_lo_pct=round(lo, 3), ci95_hi_pct=round(hi, 3),
                        sd_log_ratio=round(s, 5), verdict=verdict))
    if not out:
        sys.exit("no pairable records")
    w = csv.DictWriter(sys.stdout, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
    if '--csv' in argv:
        with open(argv[argv.index('--csv') + 1], 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)


if __name__ == '__main__':
    main(sys.argv[1:])
