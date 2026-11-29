#!/usr/bin/env python3
# Executable scalar specification of the contract's canonical result (GGML_RVV_DET=1), MUL_MAT only (2026-11-13).
# It recomputes each dumped MUL_MAT from the run's own inputs in the order the contract fixes, using no RVV and no
# platform-specific arithmetic (numpy f32/f64 with IEEE round-to-nearest-even only), and compares the dumped dst
# bit for bit. If the contract run equals this program at every element, the contract is a specification that any
# implementation can meet, not merely one implementation.
#
# Q8_0 x f32 (contract: vla_kern.inc blocked gemm / gemv, rvv-det.h R4 quantiser):
#   activations per 32-block: amax = max|x|, d = amax/127, id = d ? 1/d : 0 (f32), da = f32(fp16(d)) (RNE),
#   q = roundf(x*id) (ties away from zero)
#   y[t,r] = acc after acc = +0; for l = 0..nb-1: acc = fma_f32(f32(sumi[t,r,l]), f32(dw[r,l] * da[t,l]), acc)
#   sumi is the exact integer dot of the block (|sumi| <= 32*127*128 < 2^24, so f32(sumi) is exact);
#   dw*da is a product of two 11-bit significands, exact in f32.
# F16 x f32 (contract: rvv-det.h ggml_rvv_det_gemm_f16, R3):
#   b = fp16(src1) (RNE); y = acc after acc = +0; for k = 0..K-1: acc = fma_f32(a_k, b_k, acc)
#   a_k*b_k is exact in f32 (22-bit significand, no underflow), so the fma is one f32 addition: done in numpy f32.
# fma_f32(a, b, c) for the Q8 fold: p = a*b is exact in f64 (<= 42 bits); s + e = c + p exactly (TwoSum in f64);
# round s to f32 (RNE); s can only round differently from the exact c + p when s is exactly an f32 midpoint, and
# then the sign of e decides.
# usage: python3 -I determinism/spec.py MODEL.gguf OUT.csv CELL_DIR...
import csv
import os
import sys

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "workspace", "llama-upstream", "gguf-py"))
from gguf import GGUFReader  # noqa: E402


def round_f32(s, e):
    """Correctly rounded f32 of the exact value s + e (s = fl64(s+e), |e| <= ulp64(s)/2)."""
    r = s.astype(np.float32)
    r64 = r.astype(np.float64)
    up = np.nextafter(r, np.float32(np.inf))
    dn = np.nextafter(r, np.float32(-np.inf))
    other = np.where(s > r64, up, dn)
    mid = (r64 + other.astype(np.float64)) / 2  # exact in f64
    tie = (s == mid) & (e != 0)
    if np.any(tie):
        lo = np.minimum(r, other)
        hi = np.maximum(r, other)
        r = np.where(tie, np.where(e > 0, hi, lo), r)
    return r


def fma_f32(a, b, c):
    p = a.astype(np.float64) * b.astype(np.float64)
    c = c.astype(np.float64)
    s = c + p
    bp = s - c
    e = (c - (s - bp)) + (p - bp)
    return round_f32(s, e)


def roundf(v):  # C roundf on f32 values (ties away from zero), computed exactly in f64
    v = v.astype(np.float64)
    return np.sign(v) * np.floor(np.abs(v) + 0.5)


def quantize_q8_0(x):
    """x (T, K) f32 -> q (T, nb, 32) int, da (T, nb) f32 (fp16-rounded scale)."""
    T, K = x.shape
    xb = x.reshape(T, K // 32, 32).astype(np.float32)
    amax = np.max(np.abs(xb), axis=-1)
    d = (amax / np.float32(127)).astype(np.float32)
    with np.errstate(divide="ignore"):
        idv = np.where(d != 0, np.float32(1) / d, np.float32(0)).astype(np.float32)
    q = roundf((xb * idv[..., None]).astype(np.float32)).astype(np.int64)
    da = d.astype(np.float16).astype(np.float32)
    return q, da


class Weights:
    def __init__(self, path):
        self.by = {t.name: t for t in GGUFReader(path).tensors}

    def q8(self, name, rows, K):
        raw = np.asarray(self.by[name].data, dtype=np.uint8).reshape(rows, K // 32, 34)
        return split_q8(raw)


def split_q8(raw):
    dw = raw[:, :, :2].copy().view(np.float16)[..., 0].astype(np.float32)
    qw = raw[:, :, 2:].copy().view(np.int8).astype(np.int64)
    return qw, dw


def load_raw(cell, m, dtype):
    ne = [int(x) for x in m["ne"].split(",")]
    a = np.fromfile(os.path.join(cell, "dump", m["file"]), dtype=dtype)
    return a.reshape(ne[3], ne[2], ne[1], ne[0])


def spec_q8(qw, dw, x):
    """qw (R, nb, 32), dw (R, nb), x (T, K) f32 -> (T, R) f32."""
    q, da = quantize_q8_0(x)
    T, nb = da.shape
    R = qw.shape[0]
    acc = np.zeros((T, R), dtype=np.float32)
    for l in range(nb):
        sumi = q[:, l, :].astype(np.float64) @ qw[:, l, :].T.astype(np.float64)  # exact integers
        sc = (da[:, l][:, None] * dw[:, l][None, :]).astype(np.float32)  # exact
        acc = fma_f32(sumi, sc, acc)
    return acc


def spec_f16(a, b):
    """a (M, K) f16 values, b (N, K) f32 -> (N, M) f32, sequential fma over k."""
    a32 = a.astype(np.float16).astype(np.float32)
    b32 = b.astype(np.float32).astype(np.float16).astype(np.float32)
    acc = np.zeros((b.shape[0], a.shape[0]), dtype=np.float32)
    for k in range(a.shape[1]):
        acc = acc + b32[:, k][:, None] * a32[:, k][None, :]  # exact product, one f32 rounding
    return acc


def compare(out, ref):
    ob, rb = out.view(np.uint32), ref.view(np.uint32)
    diff = ob != rb
    nd = int(np.count_nonzero(diff))
    if nd:
        ulp = np.abs(ob.astype(np.int64) - rb.astype(np.int64))[diff]
        return nd, int(ulp.max())
    return 0, 0


def main():
    w = Weights(sys.argv[1])
    rows = []
    for cell in sys.argv[3:]:
        with open(os.path.join(cell, "dump", "meta.tsv")) as f:
            meta = list(csv.DictReader(f, delimiter="\t"))
        ops = {}
        for m in meta:
            ops.setdefault(int(m["seq"]), {})[m["role"]] = m
        for seq in sorted(ops):
            o = ops[seq]
            d = o["dst"]
            if d["op"] != "MUL_MAT":
                continue
            out = load_raw(cell, d, np.float32)
            s0, s1 = o["src0"], o["src1"]
            x = load_raw(cell, s1, np.float32)
            if s0["type"] == "q8_0":
                ne = [int(v) for v in s0["ne"].split(",")]
                K, R = ne[0], ne[1]
                if s0["status"] == "nohost":
                    qw, dw = w.q8(s0["tensor"], R, K)
                else:
                    raw = np.fromfile(os.path.join(cell, "dump", s0["file"]), dtype=np.uint8).reshape(R, K // 32, 34)
                    qw, dw = split_q8(raw)
                ref = spec_q8(qw, dw, x.reshape(-1, K)).reshape(out.shape)
            elif s0["type"] == "f16":
                a = load_raw(cell, s0, np.float16)
                ref = np.empty_like(out)
                r2, r3 = x.shape[1] // a.shape[1], x.shape[0] // a.shape[0]
                for i3 in range(x.shape[0]):
                    for i2 in range(x.shape[1]):
                        ref[i3, i2] = spec_f16(a[i3 // r3, i2 // r2], x[i3, i2])
            else:
                continue
            nd, mu = compare(out, ref)
            rows.append(dict(cell=os.path.basename(os.path.normpath(cell)),
                             run=os.path.basename(os.path.dirname(os.path.normpath(cell))), call=d["call"],
                             node=d["node"], src0_type=s0["type"], ne=d["ne"], elements=out.size,
                             differing=nd, max_ulp=mu))
            r = rows[-1]
            print(f"{r['cell']:<30} call{r['call']} {r['node']:<16} {r['src0_type']:<5} {r['ne']:<14} "
                  f"differ {nd}/{out.size}  max_ulp {mu}", flush=True)
    with open(sys.argv[2], "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()
