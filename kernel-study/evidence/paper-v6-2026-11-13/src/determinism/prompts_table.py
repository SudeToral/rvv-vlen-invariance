#!/usr/bin/env python3
# Text divergence over many prompts (2026-11-12, jury addition 2): for each result dir of .q14-tmp.sh (TAG pr-<doc>),
# compare the greedy tokens and logit files of the upstream cells (mode 0, DET0) across VLEN and of the contract cells
# (DET1). Prints one row per prompt and writes CSV.
# usage: python3 -I determinism/prompts_table.py OUT.csv RESULT_DIR...
import array
import csv
import hashlib
import os
import sys


def cell_info(d):
    lines = open(os.path.join(d, "tokens.txt")).read().split("\n")
    head = lines[0].split()
    n_prompt, n_vocab = int(head[1]), int(head[5])
    gen = [int(t) for t in lines[2].split()[1:]]
    h = hashlib.sha256()
    with open(os.path.join(d, "logits.f32"), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return dict(dir=d, n_prompt=n_prompt, n_vocab=n_vocab, gen=gen, sha=h.hexdigest()[:8])


def top2_gap(c, step):
    # logits row that chose generated token `step`: the last prompt row for step 0, else row n_prompt + step - 1
    row = c["n_prompt"] - 1 if step == 0 else c["n_prompt"] + step - 1
    a = array.array("f")
    with open(os.path.join(c["dir"], "logits.f32"), "rb") as f:
        f.seek(row * c["n_vocab"] * 4)
        a.frombytes(f.read(c["n_vocab"] * 4))
    s = sorted(a, reverse=True)
    return s[0] - s[1]


def first_div(cells):
    n = min(len(c["gen"]) for c in cells)
    for i in range(n):
        if len({c["gen"][i] for c in cells}) > 1:
            return i
    return None


rows = []
for rd in sys.argv[2:]:
    name = os.path.basename(rd.rstrip("/")).split("-pr-")[1]
    cells = {e: cell_info(os.path.join(rd, e)) for e in sorted(os.listdir(rd)) if e.startswith("vlen")}
    up = [c for e, c in cells.items() if e.endswith("det0")]
    ct = [c for e, c in cells.items() if e.endswith("det1")]
    fd = first_div(up)
    gaps = [top2_gap(c, fd) for c in up] if fd is not None else []
    contract_text = tuple(ct[0]["gen"]) if ct else None
    rows.append(dict(
        prompt=name, n_prompt=up[0]["n_prompt"], n_gen=len(up[0]["gen"]),
        upstream_cells=len(up), upstream_logit_files=len({c["sha"] for c in up}),
        upstream_texts=len({tuple(c["gen"]) for c in up}),
        upstream_first_div_step="" if fd is None else fd,
        upstream_min_top2_gap_at_div="" if not gaps else f"{min(gaps):.4f}",
        contract_cells=len(ct), contract_logit_files=len({c["sha"] for c in ct}),
        contract_texts=len({tuple(c["gen"]) for c in ct}),
        contract_text_equals_some_upstream=int(any(tuple(c["gen"]) == contract_text for c in up)),
        contract_text_equals_all_upstream=int(all(tuple(c["gen"]) == contract_text for c in up))))

with open(sys.argv[1], "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(" ".join(f"{k}={v}" for k, v in r.items()))
