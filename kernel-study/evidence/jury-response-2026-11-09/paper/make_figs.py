#!/usr/bin/env python3
"""Regenerate the report figures from paper/data/*.csv.

Usage: python3 paper/figs/make_figs.py   (writes paper/figs/*.pdf and *.png)
"""
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 7.5,
    "axes.linewidth": 0.6,
    "pdf.fonttype": 42,
})

COL = 3.45  # IEEE single-column width in inches


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.02, dpi=300)
    plt.close(fig)


def fig_vlen():
    rows = list(csv.DictReader(open(os.path.join(DATA, "prompt_instr_per_mac.csv"))))
    series = {}
    for r in rows:
        series.setdefault(r["kernel"], (r["label"], []))[1].append((int(r["vlen"]), float(r["instr_per_mac"])))
    style = {
        "vecdot_q8": dict(color="#888888", ls="--", marker="o", mfc="none"),
        "vecdot_q4": dict(color="#888888", ls=":", marker="s", mfc="none"),
        "ours_q8": dict(color="#1f5fa8", ls="-", marker="o"),
        "ours_q4": dict(color="#c0392b", ls="-", marker="s"),
        "ours_zvqdotq": dict(color="#2e8b57", ls="-", marker="^"),
        "pr_q8": dict(color="#1f5fa8", ls="-.", marker="x", ms=4.5, lw=0.9),
        "pr_q4": dict(color="#c0392b", ls="-.", marker="+", ms=5.5, lw=0.9),
        "x16_q8": dict(color="#1f5fa8", ls="none", marker="D", ms=3.2, mfc="none"),
        "x16_q4": dict(color="#c0392b", ls="none", marker="D", ms=3.2, mfc="none"),
    }
    fig, ax = plt.subplots(figsize=(COL, 2.15))
    for key in ["vecdot_q4", "vecdot_q8", "pr_q8", "pr_q4", "x16_q8", "x16_q4", "ours_q8", "ours_q4", "ours_zvqdotq"]:
        label, pts = series[key]
        xs, ys = zip(*sorted(pts))
        ax.plot(xs, ys, label=label, **{"lw": 1.0, "ms": 3.5, **style[key]})
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([128, 256, 512, 1024])
    ax.set_xticklabels(["128", "256", "512", "1024"])
    ax.set_xlabel("VLEN (bits)")
    ax.set_ylabel("dynamic instructions / MAC")
    ax.grid(True, which="major", lw=0.3, color="#cccccc")
    ax.legend(fontsize=5.8, ncol=2, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              handlelength=2.2, columnspacing=0.8)
    ax.set_ylim(0.012, 1.0)
    save(fig, "fig_vlen")


def fig_design():
    """Weight layout and the inner step of one slice (schematic, not to scale)."""
    fig, ax = plt.subplots(figsize=(2 * COL + 0.2, 1.75))
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 60)
    ax.axis("off")
    fs = 7.5

    # 64-row weight group: k-blocks of 32 values, each = 64 FP16 scales + 32 x 64 int8
    x0, y0, h, bw = 4, 6, 44, 11
    for b in range(3):
        bx = x0 + b * (bw + 1.5)
        ax.add_patch(Rectangle((bx, y0), 2.0, h, fc="#f3d9a4", ec="k", lw=0.5))
        ax.add_patch(Rectangle((bx + 2.0, y0), bw - 2.0, h, fc="#dde8f5", ec="k", lw=0.5))
        for i in range(1, 6):
            xx = bx + 2.0 + i * (bw - 2.0) / 6
            ax.plot([xx, xx], [y0, y0 + h], color="#9fb6d6", lw=0.3)
    gw = 3 * (bw + 1.5) - 1.5
    ax.text(x0 + gw / 2, y0 + h + 4, "64-row group (same for every VLEN)", ha="center", fontsize=fs)
    ax.text(x0 + gw / 2, y0 - 4.5, "k-blocks: FP16 $d$[64] + int8 $q$[32][64]", ha="center", fontsize=fs)
    ax.text(x0 + gw + 1, y0 + 4, r"$\cdots$", fontsize=fs + 1)
    sy = y0 + h - 13
    ax.add_patch(Rectangle((x0 - 0.6, sy), gw + 1.2, 10, fc="none", ec="#c0392b", lw=1.1))
    ax.text(x0 - 1.5, sy + 5, "R", color="#c0392b", fontsize=fs + 1, ha="right", va="center")

    def box(x, y, w, hh, txt, fc):
        ax.add_patch(Rectangle((x, y), w, hh, fc=fc, ec="k", lw=0.5))
        ax.text(x + w / 2, y + hh / 2, txt, ha="center", va="center", fontsize=fs)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=5, lw=0.6, color="k"))

    bx = 52
    box(bx, 40, 32, 10, "vle8 + vsext.vf2\nR weights, value $i$", "#dde8f5")
    box(bx + 36, 40, 32, 10, "$a_t[i]$, $t = 0..3$\n(4 token scalars)", "#e6f2e6")
    box(bx + 10, 24, 46, 9, "4 x vwmacc.vx $\\to$ int32 sums $s_t$", "#f5f5f5")
    box(bx, 4, 32, 11, "FP16 $d_w \\to$ FP32\nint ops, $\\times 2^{112}$", "#f3d9a4")
    box(bx + 36, 4, 32, 11, "acc$_t$ += cvt($s_t$)\n$\\times (d_w\\, d_{a,t})$", "#f5f5f5")
    arrow(bx + 15, 40, bx + 22, 33)
    arrow(bx + 52, 40, bx + 46, 33)
    arrow(bx + 40, 24, bx + 49, 15)
    arrow(bx + 32, 9.5, bx + 36, 9.5)
    arrow(x0 + gw + 0.8, sy + 5, bx, 45)
    ax.text(bx + 33, 53.5, "for each value $i$ (32 per k-block)", ha="center", fontsize=fs)
    ax.text(bx + 16, 18.5, "once per k-block", ha="center", fontsize=fs, style="italic")
    save(fig, "fig_design")


def fig_mix():
    """Prompt instruction mix per MAC (kcount mix=1, jury review 2026-11-09)."""
    rows = list(csv.DictReader(open(os.path.join(DATA, "mix_prompt.csv"))))
    val = {}
    for r in rows:
        val[(r["kernel"], int(r["vlen"]), r["group"])] = float(r["instr_per_mac"])
    cats = [("scalar", ["scalar"], "#b0b0b0"), ("vsetvl", ["vsetvl"], "#e8c170"),
            ("vector load/store", ["vload/store"], "#7fa7d6"), ("int multiply-add", ["int mul/add"], "#1f5fa8"),
            ("unpack / convert", ["unpack"], "#c0392b"), ("FP fold, other", ["fp fold", "other vector"], "#2e8b57")]
    bars = [("Q8_0 vec_dot (any VLEN)", "vecdot", 128), ("Q8_0 16x1, VLEN 256", "x16", 256),
            ("Q8_0 ours, VLEN 128", "vlaxh", 128), ("Q8_0 ours, VLEN 256", "vlaxh", 256), ("Q8_0 ours, VLEN 1024", "vlaxh", 1024),
            ("Q4_0 vec_dot (any VLEN)", "q4vd", 128), ("Q4_0 16x1, VLEN 256", "q4x16", 256),
            ("Q4_0 ours, VLEN 128", "q4ih", 128), ("Q4_0 ours, VLEN 256", "q4ih", 256), ("Q4_0 ours, VLEN 1024", "q4ih", 1024)]
    fig, ax = plt.subplots(figsize=(COL, 2.35))
    ys = list(range(len(bars)))[::-1]
    ys = [y + (0.5 if i < 5 else 0) for i, y in enumerate(ys)]
    for (label, kern, vlen), y in zip(bars, ys):
        left = 0.0
        for name, groups, color in cats:
            w = sum(val[(kern, vlen, g)] for g in groups)
            ax.barh(y, w, left=left, color=color, height=0.75, label=name if kern == "vecdot" else None, lw=0)
            left += w
        ax.text(left + 0.01, y, f"{left:.3f}", va="center", fontsize=5.8)
    ax.set_yticks(ys)
    ax.set_yticklabels([b[0] for b in bars], fontsize=6.2)
    ax.set_xlabel("dynamic instructions / MAC (prompt, 128 tokens)")
    ax.set_xlim(0, 0.92)
    ax.legend(fontsize=5.6, ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.4, 1.0), handlelength=1.2,
              columnspacing=0.8)
    ax.grid(True, axis="x", lw=0.3, color="#cccccc")
    ax.set_axisbelow(True)
    save(fig, "fig_mix")


if __name__ == "__main__":
    fig_vlen()
    fig_design()
    fig_mix()
