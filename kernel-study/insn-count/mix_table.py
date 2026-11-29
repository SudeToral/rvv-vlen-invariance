#!/usr/bin/env python3
"""Instruction mix per kernel from a KMIX=1 run-counts.sh run (jury review, 2026-11-09).

Run inside the VM (needs riscv64-linux-gnu-as/objdump to decode the raw words that QEMU 8.2 prints):
    python3 mix_table.py ../results/insn-count/<UTC>
Writes <dir>/mix.csv (kernel, build, vlen, tokens, group, count, per_mac) and prints a table of instructions per MAC
by group, summed over the four Qwen2.5-0.5B shapes (MAC-weighted = total instructions / total MACs), seed 0x19b4a73d.
"""
import collections
import csv
import os
import re
import subprocess
import sys
import tempfile

GROUPS = ["scalar", "vsetvl", "vload/store", "int mul/add", "unpack", "fp fold", "other vector"]


def group_of(mn):
    if mn.startswith("vset"):
        return "vsetvl"
    if re.match(r"v(sext|zext)", mn):  # before the load/store pattern ("vsext" starts like "vse")
        return "unpack"
    if re.match(r"v(l|s)(e|se|oxe|uxe|\d+r|m)", mn) or re.match(r"vl\d*re", mn) or re.match(r"vs\d*r\.", mn):
        return "vload/store"
    if mn.startswith("vf"):
        return "fp fold"
    if re.match(r"v(w)?(macc|madd|mul|add|sub|redsum|wredsum)", mn) or mn.startswith(("vwmacc", "vwadd", "vwredsum")):
        return "int mul/add"
    if re.match(r"v(sext|zext|and|or|xor|sll|srl|sra|nsrl|nsra|ncvt)", mn):
        return "unpack"
    if mn.startswith("v"):
        return "other vector"
    return "scalar"


def decode(words):
    """Map raw hex words (as QEMU prints them) to mnemonics with GNU as/objdump (rv64gcv + zfh + zvfh)."""
    with tempfile.TemporaryDirectory() as td:
        s = os.path.join(td, "w.s")
        o = os.path.join(td, "w.o")
        with open(s, "w") as f:
            f.write(".text\n")
            for w in words:
                f.write(f".insn {len(w) // 2}, 0x{w}\n")
        subprocess.run(["riscv64-linux-gnu-as", "-march=rv64gcv_zfh_zvfh", s, "-o", o], check=True)
        dis = subprocess.run(["riscv64-linux-gnu-objdump", "-d", o], check=True, capture_output=True, text=True).stdout
    out = {}
    for line in dis.splitlines():
        m = re.match(r"\s*[0-9a-f]+:\s+([0-9a-f]+)\s+(\S+)", line)
        if m:
            out[m.group(1)] = m.group(2)
    missing = [w for w in words if w not in out]
    assert not missing, missing
    return out


def main(d):
    runs = collections.defaultdict(lambda: collections.Counter())  # (kernel, build, vlen, tokens) -> op -> n
    macs = collections.Counter()
    totals = collections.Counter()  # kcount class totals, for the sanity check
    for fn in sorted(os.listdir(os.path.join(d, "raw"))):
        if not fn.endswith("-0x19b4a73d.txt"):
            continue
        txt = open(os.path.join(d, "raw", fn)).read()
        drv = dict(kv.split("=", 1) for kv in re.search(r"^driver (.*)$", txt, re.M).group(1).split())
        build = re.match(r"[^-]+-(rv64-[^-]+)-", fn).group(1)
        key = (drv["kernel"], build, int(drv["vlen"]), int(drv["tokens"]))
        macs[key] += int(drv["macs"])
        for m in re.finditer(r"^kmix sym=\S+ op=(\S+) n=(\d+)$", txt, re.M):
            runs[key][m.group(1)] += int(m.group(2))
        for m in re.finditer(r"^kcount sym=\S+ total=(\d+)", txt, re.M):
            totals[key] += int(m.group(1))
    words = sorted({w for c in runs.values() for w in c})
    mn = decode(words)
    rows = []
    for key in sorted(runs):
        g = collections.Counter()
        for w, n in runs[key].items():
            g[group_of(mn[w])] += n
        assert sum(g.values()) == totals[key], (key, sum(g.values()), totals[key])  # MIX-P1
        for grp in GROUPS:
            rows.append([*key, grp, g[grp], g[grp] / macs[key]])
    with open(os.path.join(d, "mix.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kernel", "build", "vlen", "tokens", "group", "count", "per_mac"])
        w.writerows(rows)
    # mnemonics per group, for the record
    with open(os.path.join(d, "mix-mnemonics.txt"), "w") as f:
        by = collections.defaultdict(set)
        for w in words:
            by[group_of(mn[w])].add(mn[w])
        for grp in GROUPS:
            f.write(f"{grp}: {' '.join(sorted(by[grp]))}\n")
    print("instructions per MAC by group (sum over 4 shapes); scalar share = scalar / total")
    print("| kernel | build | VLEN | tokens | " + " | ".join(GROUPS) + " | total | scalar share |")
    print("|" + "---|" * (len(GROUPS) + 6))
    for key in sorted(runs, key=lambda k: (k[3], k[0], k[2])):
        vals = {r[4]: r[6] for r in rows if tuple(r[:4]) == key}
        tot = sum(vals.values())
        print(f"| {key[0]} | {key[1]} | {key[2]} | {key[3]} | " + " | ".join(f"{vals[g]:.4f}" for g in GROUPS)
              + f" | {tot:.4f} | {vals['scalar'] / tot:.0%} |")


if __name__ == "__main__":
    main(sys.argv[1])
