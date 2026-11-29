#!/usr/bin/env python3
"""Summarize hw/bench-native.sh output (llama-bench jsonl, one rep per line) into a CSV + table.
usage: python3 -I hw/summarize-bench.py BENCH_DIR [BENCH_DIR...]
Per (config, test, threads, fa): n reps, mean tok/s, sample std, and % change vs 'off' (and contract vs paths)."""
import json, statistics as st, sys, os, csv

rows = {}
for d in sys.argv[1:]:
    host = os.path.basename(d.rstrip('/'))
    for f in sorted(os.listdir(d)):
        if not f.endswith('.jsonl'):
            continue
        cfg = f[:-6]
        for line in open(os.path.join(d, f)):
            line = line.strip()
            if not line.startswith('{'):
                continue
            j = json.loads(line)
            test = f"pp{j['n_prompt']}" if j['n_prompt'] else f"tg{j['n_gen']}"
            key = (host, cfg, test, j['n_threads'], int(bool(j.get('flash_attn'))))
            rows.setdefault(key, []).append(j['avg_ts'])

def stat(v):
    return st.mean(v), (st.stdev(v) if len(v) > 1 else float('nan'))

out = []
for k in sorted(rows):
    host, cfg, test, th, fa = k
    m, s = stat(rows[k])
    base = rows.get((host, 'off', test, th, fa))
    paths = rows.get((host, 'paths', test, th, fa))
    # time per token ratio: positive = slower than off
    vs_off = (st.mean(base) / m - 1) * 100 if base else float('nan')
    rules = (st.mean(paths) / m - 1) * 100 if (paths and cfg == 'contract') else float('nan')
    out.append(dict(host=host, config=cfg, test=test, threads=th, fa=fa, n=len(rows[k]),
                    tok_s=round(m, 3), std=round(s, 3), cv_pct=round(100 * s / m, 2),
                    time_vs_off_pct=round(vs_off, 2), rules_vs_paths_pct=round(rules, 2)))
w = csv.DictWriter(sys.stdout, fieldnames=list(out[0].keys()))
w.writeheader()
w.writerows(out)
