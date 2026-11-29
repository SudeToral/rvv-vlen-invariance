#!/usr/bin/env python3
# Data for the paper's teaser figure (2026-11-29): which greedy text each cell produced, per prompt.
# Reads the q14 result dirs (TAG pr-<doc>, same input as prompts_table.py). The cells are upstream (mode 0, DET0) at
# VLEN 128/256/512/1024 and the contract (DET1) at VLEN 128/1024.
#   - The text class is a letter: the letters are assigned over all six cells of one prompt in a fixed cell order,
#     and two cells share a letter iff their 64 generated tokens are identical.
#   - The logit file hashes are listed too.
# usage: python3 -I determinism/teaser_data.py OUT.csv RESULT_DIR...
import csv
import hashlib
import os
import sys

ORDER = [("up", 128, "mode0", "det0"), ("up", 256, "mode0", "det0"), ("up", 512, "mode0", "det0"),
         ("up", 1024, "mode0", "det0"), ("ct", 128, "modeforce", "det1"), ("ct", 1024, "modeforce", "det1")]


def cell(rd, vlen, mode, det):
    name = f"vlen{vlen}-zvfh1-{mode}-ub128-t4-h0-{det}"
    d = os.path.join(rd, name)
    lines = open(os.path.join(d, "tokens.txt")).read().split("\n")
    gen = tuple(int(t) for t in lines[2].split()[1:])
    logits = os.path.join(d, "logits.f32")
    if os.path.exists(logits):  # full result dir (kernel-study/results/determinism)
        h = hashlib.sha256()
        with open(logits, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return gen, h.hexdigest()[:8]
    # frozen copy without the ~97 MB logit files (kernel-study/evidence/teaser-q14-2026-11-12):
    # take the hash the run recorded in summary.txt ("<cell>: <t> s, logits sha256 <16 hex>")
    for line in open(os.path.join(rd, "summary.txt")):
        if line.startswith(name + ":"):
            return gen, line.split("logits sha256")[1].split()[0][:8]
    raise SystemExit(f"no logits.f32 and no summary line for {d}")


rows = []
for rd in sys.argv[2:]:
    name = os.path.basename(rd.rstrip("/")).split("-pr-")[1]
    cells = [cell(rd, v, m, d) for _, v, m, d in ORDER]
    letters, seen = [], {}
    for gen, _ in cells:
        if gen not in seen:
            seen[gen] = "ABCDEF"[len(seen)]
        letters.append(seen[gen])
    up = [g for g, _ in cells[:4]]
    fd = next((i for i in range(min(map(len, up))) if len({g[i] for g in up}) > 1), None)
    row = dict(prompt=name, upstream_first_div_step="" if fd is None else fd)
    for (kind, v, _, _), (gen, sha), L in zip(ORDER, cells, letters):
        row[f"{kind}{v}_text"] = L
        row[f"{kind}{v}_logits"] = sha
    rows.append(row)

with open(sys.argv[1], "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(r["prompt"], r["upstream_first_div_step"], *[r[f"{k}{v}_text"] for k, v, _, _ in ORDER],
          len({r[f"up{v}_logits"] for v in (128, 256, 512, 1024)}), len({r[f"ct{v}_logits"] for v in (128, 1024)}))
