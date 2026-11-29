#!/usr/bin/env python3
"""Group dispatch-probe JSON lines by (weight type, shape, tokens, path, kernels).

usage: summarize.py RUN.jsonl [RUN.jsonl ...] [--csv OUT.csv]

Each input file name is used as the run label. Output: one row per distinct
group with its op count and example tensor names.
"""
import argparse
import collections
import csv
import json
import pathlib
import sys


def path_of(entry):
    if entry.startswith("ggml::cpu::repack"):
        return "repack"
    if entry == "ggml_compute_forward_mul_mat":
        return "mul_mat"
    return entry


def short(kernel):
    return kernel.split("(")[0]


def rows_for(file):
    groups = collections.OrderedDict()
    for line in open(file):
        rec = json.loads(line)
        key = (
            rec.get("src0_type", "?"), rec.get("rows", "?"), rec.get("k", "?"), rec.get("tokens", "?"),
            path_of(rec["entry"]), " + ".join(short(k["kernel"]) for k in rec["kernels"]) or "(none)",
        )
        g = groups.setdefault(key, {"ops": 0, "tensors": []})
        g["ops"] += 1
        if len(g["tensors"]) < 3:
            g["tensors"].append(rec.get("tensor", rec.get("error", "?")))
    for (wtype, rows, k, tokens, path, kernels), g in groups.items():
        yield {
            "run": pathlib.Path(file).stem, "weight_type": wtype, "rows": rows, "k": k,
            "tokens": tokens, "path": path, "kernels": kernels, "ops": g["ops"],
            "example_tensors": " ".join(g["tensors"]),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--csv")
    args = ap.parse_args()
    table = [row for f in args.runs for row in rows_for(f)]
    fields = list(table[0].keys()) if table else []
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(table)
    w = csv.DictWriter(sys.stdout, fieldnames=fields, delimiter="\t")
    w.writeheader()
    w.writerows(table)


if __name__ == "__main__":
    main()
