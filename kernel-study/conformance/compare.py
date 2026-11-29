#!/usr/bin/env python3
# Contract conformance suite (2026-11-13): bit-for-bit comparison of harness outputs with the scalar reference.
# usage: python3 -I conformance/compare.py RESULT_DIR
#   RESULT_DIR/cases.txt, RESULT_DIR/ref/out.bin, RESULT_DIR/runs/<name>/{out.bin or diff.csv}  (written by run.sh)
# writes RESULT_DIR/cases.csv (one row per run and case that differs), RESULT_DIR/summary.csv (one row per run and
# kind) and RESULT_DIR/mutants.csv; prints the summary table.
# A case is bit-exact when every 32-bit output word equals the reference word.
# run.sh calls   compare.py --digest CASES REF.bin OUT.bin DIFF.csv   right after each run: DIFF.csv lists the cases
# that differ ("case,differing_words"; first line "sha256,<of OUT.bin>"), so the 10 MB out.bin need not be kept.
import csv
import os
import struct
import sys

KINDS = ["f16gemm", "q8mm", "fa-tiled", "fa-perq", "f32mm", "dotf32", "dotf16", "softmax", "cvar", "rmsnorm"]


def label(c):  # flash attention: DV % 4 == 0 runs the tiled path (R5), otherwise llama.cpp's per-query path
    if c["kind"] == "fa":
        return "fa-tiled" if c["p"][1] % 4 == 0 else "fa-perq"
    return c["kind"]


def out_words(kind, p):
    if kind in ("f16gemm", "f32mm"):
        return p[0] * p[1]
    if kind == "q8mm":
        return p[0] * p[2]
    if kind == "fa":
        return p[2] * p[4] * p[1]
    if kind in ("dotf32", "dotf16"):
        return p[1]
    if kind in ("softmax", "cvar"):
        return p[1] * (p[0] + 2)
    if kind == "rmsnorm":
        return p[0] * p[1]
    raise ValueError(kind)


def read_cases(path):
    cases = []
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        f = line.split()
        p = [int(x) for x in f[4:]] + [0] * 6
        cases.append(dict(kind=f[0], flavor=int(f[1]), seed=int(f[2]), nth=int(f[3]), p=p[:6], words=out_words(f[0], p)))
    return cases


def diff_cases(cases, ref, out):
    """{case index: differing words} for the cases whose words differ."""
    res, off = {}, 0
    for i, c in enumerate(cases):
        n = 4 * c["words"]
        if ref[off:off + n] != out[off:off + n]:
            a = struct.unpack(f"<{c['words']}I", ref[off:off + n])
            b = struct.unpack(f"<{c['words']}I", out[off:off + n])
            res[i] = sum(1 for x, y in zip(a, b) if x != y)
        off += n
    return res


def digest(cases_path, ref_path, out_path, diff_path):
    import hashlib
    cases = read_cases(cases_path)
    ref = open(ref_path, "rb").read()
    out = open(out_path, "rb").read()
    with open(diff_path, "w") as f:
        f.write(f"sha256,{hashlib.sha256(out).hexdigest()}\n")
        if len(out) != len(ref):
            f.write(f"size,{len(out)}\n")
            return
        for i, nd in diff_cases(cases, ref, out).items():
            f.write(f"{i},{nd}\n")


def load_diff(cases, ref, base):
    """base + '.bin' / 'out.bin' or the digest csv -> ({case: differing words} or None when the output is unusable)."""
    for path in (base + "out.bin", base + ".bin"):
        if os.path.exists(path):
            out = open(path, "rb").read()
            return diff_cases(cases, ref, out) if len(out) == len(ref) else None
    for path in (base + "diff.csv", base + ".diff.csv"):
        if os.path.exists(path):
            res = {}
            for line in open(path):
                k, v = line.strip().split(",")
                if k == "size":
                    return None
                if k != "sha256":
                    res[int(k)] = int(v)
            return res
    return None


def main():
    if sys.argv[1] == "--digest":
        return digest(*sys.argv[2:6])
    d = sys.argv[1]
    cases = read_cases(os.path.join(d, "cases.txt"))
    total = sum(c["words"] for c in cases)
    ref = open(os.path.join(d, "ref", "out.bin"), "rb").read()
    assert len(ref) == 4 * total, (len(ref), 4 * total)
    runs = sorted(os.listdir(os.path.join(d, "runs")))
    crow, srow = [], []
    for run in runs:
        dc = load_diff(cases, ref, os.path.join(d, "runs", run) + os.sep)
        if dc is None:
            srow.append(dict(run=run, kind="(no or short output: crash?)", cases=0, exact=0, words=0, differing_words=0))
            continue
        per = {k: [0, 0, 0, 0] for k in KINDS}  # cases, exact, words, differing words
        for i, c in enumerate(cases):
            nd = dc.get(i, 0)
            s = per[label(c)]
            s[0] += 1
            s[1] += nd == 0
            s[2] += c["words"]
            s[3] += nd
            if nd:
                crow.append(dict(run=run, case=i, kind=label(c), flavor=c["flavor"], seed=c["seed"], nth=c["nth"],
                                 p=" ".join(str(x) for x in c["p"]), words=c["words"], differing_words=nd))
        for k in KINDS:
            s = per[k]
            srow.append(dict(run=run, kind=k, cases=s[0], exact=s[1], words=s[2], differing_words=s[3]))
    with open(os.path.join(d, "cases.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run", "case", "kind", "flavor", "seed", "nth", "p", "words", "differing_words"])
        w.writeheader()
        w.writerows(crow)
    with open(os.path.join(d, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run", "kind", "cases", "exact", "words", "differing_words"])
        w.writeheader()
        w.writerows(srow)
    # mutation check: each mutated reference must differ from the reference in at least one case of some kind
    mdir = os.path.join(d, "mutants")
    mrow = []
    if os.path.isdir(mdir):
        for mname in sorted({f.split(".")[0] for f in os.listdir(mdir)}):
            dc = load_diff(cases, ref, os.path.join(mdir, mname))
            per = {k: [0, 0] for k in KINDS}
            for i, c in enumerate(cases):
                per[label(c)][0] += 1
                per[label(c)][1] += i in dc
            for k in KINDS:
                if per[k][1]:
                    mrow.append(dict(mutant=mname, kind=k, cases=per[k][0], cases_changed=per[k][1]))
            if not any(per[k][1] for k in KINDS):
                mrow.append(dict(mutant=mname, kind="(NOT DETECTED)", cases=0, cases_changed=0))
        with open(os.path.join(d, "mutants.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["mutant", "kind", "cases", "cases_changed"])
            w.writeheader()
            w.writerows(mrow)
        print("mutation check (cases whose reference output changes when one rule is mutated):")
        for mname in sorted({r["mutant"] for r in mrow}):
            print(f"  {mname:<14} " + ", ".join(f"{r['kind']} {r['cases_changed']}/{r['cases']}" for r in mrow if r["mutant"] == mname))
    # table: one line per run, exact/cases per kind
    print(f"{'run':<34}" + "".join(f"{k:>10}" for k in KINDS) + "   all")
    for run in runs:
        rs = {r["kind"]: r for r in srow if r["run"] == run}
        if not all(k in rs for k in KINDS):
            print(f"{run:<34} " + "; ".join(rs))
            continue
        cells = "".join(f"{str(rs[k]['exact']) + '/' + str(rs[k]['cases']):>10}" for k in KINDS)
        ok = sum(rs[k]["exact"] for k in KINDS)
        print(f"{run:<34}{cells}   {ok}/{len(cases)}")


if __name__ == "__main__":
    main()
