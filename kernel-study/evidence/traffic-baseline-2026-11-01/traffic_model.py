#!/usr/bin/env python3
"""E7 analytical traffic model: bytes each cache level must fetch per matmul, per kernel.

Rule (fully associative LRU, streaming): data reused after D bytes of other data have passed
through a level of capacity C stays in that level iff D <= C. For each kernel's loop nest the
weight and activation reuse distances are written down from the code (llama.cpp pinned
31385c9c, kernel-study/vla-kernel/vla_q8.c); a level fetches a stream once per reuse it misses.

Output: miss bytes per level per MAC (L1 miss = bytes fetched from L2; the last level's misses
are memory traffic), for single-thread (nth=1) runs, prompt of 128 tokens. Compare with csim (insn-count/csim.c).

usage: traffic_model.py [--csv]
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


def vecdot(rows, k, tokens, cap):
    # ggml-cpu.c: chunks 16 rows x 16 tokens, row chunks fastest; inside: token, then 16 rows
    wr, ar = k * BW_GGML, k * BA
    W, A = rows * wr, tokens * ar
    tc = math.ceil(tokens / 16)
    # weights: 16-row block reused by the 16 tokens of a chunk, then by the next token chunk
    inner = 16 * wr + ar
    w = (W if W + 16 * ar <= cap else W * tc) if inner <= cap else W * tokens
    # activations: a token's row reused by consecutive rows (distance wr + ar: always fits),
    # then by the next 16-row block (distance: 16 rows and 16 tokens)
    a = A if 16 * wr + 16 * ar <= cap else A * math.ceil(rows / 16)
    return w + a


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
    a = A if S + token_block * ar <= cap else A * math.ceil(rows / slice_rows)
    return w + a


def idea_b_block(k, l2):
    """Tokens per block: activations of a block use at most half of L2, multiple of 4."""
    return max(4, int(l2 / 2 // (k * BA)) // 4 * 4)


def model(kernel, rows, k, tokens, vlen, caps):
    out = []
    for cap in caps:
        if kernel == "vecdot":
            out.append(vecdot(rows, k, tokens, cap))
        elif kernel == "x16":
            out.append(gemm(rows, k, tokens, cap, BW_GGML, 16, 16))
        elif kernel == "vla":
            out.append(gemm(rows, k, tokens, cap, BW_VLA, min(vlen // 16, 64), 64))
        elif kernel == "vlab":
            tb = min(tokens, idea_b_block(k, caps[1]))
            out.append(gemm(rows, k, tokens, cap, BW_VLA, min(vlen // 16, 64), 64, tb))
    return out


def main():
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
