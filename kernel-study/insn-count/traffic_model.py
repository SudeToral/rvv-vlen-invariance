#!/usr/bin/env python3
"""E7 analytical traffic model: bytes each cache level must fetch per matmul, per kernel.

Rule (fully associative LRU, streaming): data reused after D bytes of other data have passed
through a level of capacity C stays in that level iff D <= C. For each kernel's loop nest the
weight and activation reuse distances are written down from the code (llama.cpp pinned
31385c9c, kernel-study/vla-kernel/vla_q8.c); a level fetches a stream once per reuse it misses.

Output: miss bytes per level per MAC (L1 miss = bytes fetched from L2; the last level's misses
are memory traffic), for single-thread (nth=1) runs, prompt of 128 tokens. Compare with csim (insn-count/csim.c).

Since 2026-11-02 (R4): every kernel also pays the output write-allocate (rows x tokens x 4 B, csim
fills a line on a store miss; vec_dot's stores are attributed since then), the blocked kernel
follows the token cost rule and has no stack cap, and vec_dot takes a token chunk (16 upstream or
cache-sized "vecdott"). The E7a model.csv was made without the output term.

The driver warms the activations before the kernel (driver.c "weights cold, activations warm"),
so their first read misses a level only if they do not fit it (warm(), added for R4).

usage: traffic_model.py [--csv]
       traffic_model.py --compare SIM.csv [SIM.csv ...]   per-shape model vs csim, nth=1, VLEN 256
"""
import math
import sys

QK = 32
BA = 34 / 32          # activation bytes per value (block_q8_0 and block_q8_0x4: FP16 scale + 32 int8)
BW_GGML = 34 / 32     # llama.cpp weights (FP16 scales)
BW_VLA = 36 / 32      # vla_q8 weights (FP32 scales)

SHAPES = [(896, 896), (128, 896), (4864, 896), (896, 4864)]  # rows x k, Qwen2.5-0.5B

# name: list of level capacities in bytes (L1, L2[, L3]); sources in JOURNAL 2026-11-01 ~21:40
CACHES = {
    "k1": [32 << 10, 512 << 10],
    "sg2044": [64 << 10, 2 << 20, 64 << 20],
}


def warm(A, reads, cap):
    """bytes fetched for `reads` passes over activations of A bytes that start warm in a level of
    capacity cap: the first pass is free if they fit"""
    return A * reads - (A if A <= cap else 0)


def vecdot(rows, k, tokens, cap, chunk=16):
    # ggml-cpu.c: chunks 16 rows x `chunk` tokens, row chunks fastest; inside: 16 tokens, then 16 rows
    wr, ar = k * BW_GGML, k * BA
    W, A = rows * wr, tokens * ar
    tc = math.ceil(tokens / chunk)
    # weights: 16-row block reused by the tokens of a chunk, then by the next token chunk
    inner = 16 * wr + ar
    w = (W if W + chunk * ar <= cap else W * tc) if inner <= cap else W * tokens
    # activations: a token's row reused by consecutive rows (distance wr + ar: always fits),
    # then by the next 16-row block (distance: 16 rows and the chunk's tokens)
    a = warm(A, 1 if 16 * wr + chunk * ar <= cap else math.ceil(rows / 16), cap)
    return w + a + rows * tokens * 4


def gemm(rows, k, tokens, cap, bw, slice_rows, group_rows, token_block=4):
    """llama.cpp 16x1 / vla_q8 gemm with token_block = 4 (token groups outside rows); idea B with
    token_block = Tb (blocks of Tb tokens outside, row slices, then token groups inside)."""
    wr, ar = k * bw, k * BA
    W, A = rows * wr, tokens * ar
    groups = tokens // 4
    blocks = math.ceil(tokens / token_block)
    S = slice_rows * wr
    # weights of a slice: reused by the token groups of a block (distance S + 4 tokens), then by
    # the next block (distance W + one block of activations)
    if S + 4 * ar <= cap:
        w = W if W + token_block * ar <= cap else W * blocks
    else:
        w = W * groups
    # (post hoc, after the E7 pilot) line utilization: a 64-byte line holds value i of all
    # group_rows rows; a slice uses slice_rows of them. The next slice of the group reuses the line
    # only if the group's lines for all k (group_rows * wr) are still cached; else every slice
    # fetches the whole line again.
    if group_rows * wr + 4 * ar > cap:
        w *= group_rows / slice_rows
    # activations of a token group: reused by every slice of the block (distance S + block acts)
    a = warm(A, 1 if S + token_block * ar <= cap else math.ceil(rows / slice_rows), cap)
    return w + a + rows * tokens * 4


def blocked(rows, k, tokens, caps, rule=1, told=None):
    """vla_gemm_q8_0_q8_0_blocked (idea B), sizes as in vla_q8.c for the told L1/L2 (default: the
    simulated ones). Loop: token blocks, row groups, k-chunks, token groups, slices. rule 1 = token
    cost rule (default since 2026-11-02), 0 = always block (E7b). First version written before the
    E7b simulation; output term, rule and activation reuse across row groups added for R4."""
    l1, l2 = told if told else caps[:2]
    nb, ng = k // QK, tokens // 4
    ty = min(ng, max(1, int(l2 / 2 // (nb * 136))))
    if rule == 1 and ty < ng and ty * 136 <= 2304:
        ty = ng
    tb = 4 * ty
    blocks = math.ceil(ng / ty)
    kb = min(nb, max(1, int(l1 / 4 // (2304 + 136))))  # L1/4 since E7 sensitivity (was /2)
    nkc = math.ceil(nb / kb)
    W, A, O = rows * k * BW_VLA, tokens * k * BA, rows * tokens * 4
    Wg = 64 * k * BW_VLA
    # L1: each weight line once per token block; activations once per row group (64 rows);
    # partial sums (rows x tokens FP32) read back once per extra k-chunk
    out = [W * blocks + A * rows / 64 + O * nkc]
    for cap in caps[1:]:
        # weights reused by the next token block (distance: all weights + the block's activations)
        w = W if W + tb * k * BA <= cap else W * blocks
        # a block's activations reused by the next row group (distance: the block's activations +
        # one group's weights + the group's outputs for the block)
        a = warm(A, 1 if tb * k * BA + Wg + 64 * tb * 4 <= cap else rows / 64, cap)
        out.append(w + a + O)
    return out


def model(kernel, rows, k, tokens, vlen, caps):
    if kernel in ("vlab", "vlar"):
        return blocked(rows, k, tokens, caps, rule=0 if kernel == "vlab" else 1)
    if kernel == "vlak":
        return blocked(rows, k, tokens, caps, told=(caps[0], 1 << 40))
    out = []
    for cap in caps:
        if kernel == "vecdot":
            out.append(vecdot(rows, k, tokens, cap))
        elif kernel == "vecdott":  # driver.c: token chunk from L2/2
            out.append(vecdot(rows, k, tokens, cap, max(1, int(caps[1] / 2 // (k // QK * 34)))))
        elif kernel == "x16":
            out.append(gemm(rows, k, tokens, cap, BW_GGML, 16, 16))
        elif kernel == "vla":
            out.append(gemm(rows, k, tokens, cap, BW_VLA, min(vlen // 16, 64), 64))
    return out


def compare(paths):
    import csv as csvmod
    sim = {}
    for p in paths:
        for r in csvmod.DictReader(open(p)):
            if r["nth"] == "1" and r["vlen"] == "256" and r["cache"] in CACHES:
                sim[(r["kernel"], r["cache"], int(r["rows"]), int(r["k"]), int(r["tokens"]), r["level"])] = float(r["bytes_per_mac"])
    print("cache,kernel,rows,k,tokens,level,sim,model,model/sim")
    for (kn, c, rows, k, tokens, lvl), v in sorted(sim.items()):
        if tokens == 1 or lvl in ("l1_miss", "mem_wb"):
            continue
        b = model(kn, rows, k, tokens, 256, CACHES[c])
        if not b:
            continue
        m = b[int(lvl[1]) - 1] / (rows * k * tokens)
        print(f"{c},{kn},{rows},{k},{tokens},{lvl},{v:.4f},{m:.4f},{m / v:.2f}")


def main():
    if "--compare" in sys.argv:
        return compare(sys.argv[sys.argv.index("--compare") + 1:])
    csv = "--csv" in sys.argv
    if csv:
        print("cache,kernel,vlen,rows,k,tokens,macs,level,bytes,bytes_per_mac")
    for cname, caps in CACHES.items():
        vlens = {"k1": [256], "sg2044": [128]}[cname]
        for vlen in vlens:
            for kernel in ["vecdot", "x16", "vla", "vlab"]:
                if kernel == "x16" and vlen != 256:
                    continue
                tot = [0.0] * len(caps)
                macs = 0
                for rows, k in SHAPES:
                    b = model(kernel, rows, k, 128, vlen, caps)
                    m = rows * k * 128
                    macs += m
                    for i, v in enumerate(b):
                        tot[i] += v
                        if csv:
                            print(f"{cname},{kernel},{vlen},{rows},{k},128,{m},L{i+1}_miss,{v:.0f},{v/m:.4f}")
                if not csv:
                    levels = " ".join(f"L{i+1}miss={t/macs:.4f}" for i, t in enumerate(tot))
                    print(f"{cname:7s} vlen={vlen:4d} {kernel:6s} pp128 bytes/MAC: {levels}")


if __name__ == "__main__":
    main()
