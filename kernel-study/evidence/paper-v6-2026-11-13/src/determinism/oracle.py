#!/usr/bin/env python3
# Accuracy oracle (2026-11-12, plan item (e)): for each op dumped by logit-dump (DUMP_LAYERS / DUMP_CALLS), recompute the
# op in float64 from the SAME inputs the run used, and report the run's error against that exact result. Every run
# (upstream at each VLEN, the contract) is measured against the exact value of its own inputs, so runs whose inputs
# already differ are still compared fairly, op by op.
#   MUL_MAT        dst[i3,i2,i1,i0] = sum_k src0[i3',i2',i0,k] * src1[i3,i2,i1,k]   (src0 broadcast over dims 2/3)
#   SOFT_MAX       softmax(scale * x + mask) over ne0   (max_bias must be 0)
#   FLASH_ATTN_EXT softmax(scale * q.k + mask) . v, dst [Dv, H, n_q]   (softcap must be 0)
# SOFT_MAX runs in place (ggml-alloc reuses its input buffer), so its dumped src0 is already the output: its input is
# taken from the dumped dst of the node that produced it (kq-L, same call). Checked on the smoke dump: src0 == dst bytes.
# Weights the dump could not read (repacked, "nohost") come from the GGUF file (Q8_0 / F16 / F32).
# Metrics per op: normwise relative error ||out - ref||_2 / ||ref||_2, and max |out - ref| / max |ref|.
# For MUL_MAT with an F16 src0 the kernels first round src1 to f16 (vec_dot_f16; the contract's vfwmacc.vf takes an
# f16 scalar), an error both share. *_h16 columns use a second reference with src1 rounded to f16 (RNE), so they
# isolate the accumulation-order error (tree vs sequential).
# usage: python3 -I determinism/oracle.py MODEL.gguf OUT.csv CELL_DIR...   (CELL_DIR contains dump/meta.tsv)
import csv
import os
import sys

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "workspace", "llama-upstream", "gguf-py"))
from gguf import GGUFReader  # noqa: E402

DT = {"f32": np.float32, "f16": np.float16}


def q8_0_dequant(raw, ne0, nrows):
    b = raw.reshape(nrows, ne0 // 32, 34)
    d = b[:, :, :2].copy().view(np.float16).astype(np.float64)  # (rows, blocks, 1)
    q = b[:, :, 2:].copy().view(np.int8).astype(np.float64)
    return (d * q).reshape(nrows, ne0)


class Weights:
    def __init__(self, path):
        self.r = GGUFReader(path)
        self.by = {t.name: t for t in self.r.tensors}
        self.cache = {}

    def get(self, name, ne):
        if name not in self.cache:
            t = self.by[name]
            ne0, nrows = ne[0], ne[1] * ne[2] * ne[3]
            ty = t.tensor_type.name
            if ty == "Q8_0":
                a = q8_0_dequant(np.asarray(t.data, dtype=np.uint8), ne0, nrows)
            elif ty in ("F16", "F32"):
                a = np.asarray(t.data).astype(np.float64).reshape(nrows, ne0)
            else:
                raise SystemExit(f"unsupported weight type {ty} for {name}")
            self.cache[name] = a.reshape(ne[3], ne[2], ne[1], ne[0])
        return self.cache[name]


def load(cell, m, w):
    ne = [int(x) for x in m["ne"].split(",")]
    if m["status"] == "nohost":
        return w.get(m["tensor"], ne)
    if m["status"] != "ok":
        raise SystemExit(f"{cell}: cannot load {m['tensor']} ({m['status']})")
    path = os.path.join(cell, "dump", m["file"])
    if m["type"] == "q8_0":  # weights in a plain (not repacked) host buffer, e.g. upstream dispatch
        a = q8_0_dequant(np.fromfile(path, dtype=np.uint8), ne[0], ne[1] * ne[2] * ne[3])
    else:
        a = np.fromfile(path, dtype=DT[m["type"]]).astype(np.float64)
    return a.reshape(ne[3], ne[2], ne[1], ne[0])


def ref_mul_mat(a, b):
    # a (ne03, ne02, ne01, K), b (ne13, ne12, ne11, K) -> (ne13, ne12, ne11, ne01)
    r2, r3 = b.shape[1] // a.shape[1], b.shape[0] // a.shape[0]
    a = np.repeat(np.repeat(a, r2, axis=1), r3, axis=0)
    return np.matmul(b, np.swapaxes(a, -1, -2))


def softmax(x):
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=-1, keepdims=True)


def ref_soft_max(x, mask, scale, max_bias):
    assert max_bias == 0
    y = scale * x
    if mask is not None:  # mask (1|.., 1|.., n_q_pad, n_kv) broadcast over heads
        y = y + mask[:, :, : x.shape[2], :]
    return softmax(y)


def ref_flash_attn(q, k, v, mask, scale, softcap):
    # q (1, H, n_q, D), k (1, Hkv, n_kv, D), v (1, Hkv, n_kv, Dv) -> dst (1, n_q, H, Dv)
    assert softcap == 0
    g = q.shape[1] // k.shape[1]
    k = np.repeat(k, g, axis=1)
    v = np.repeat(v, g, axis=1)
    s = scale * np.matmul(q, np.swapaxes(k, -1, -2))  # (1, H, n_q, n_kv)
    if mask is not None:
        s = s + mask[:, :, : q.shape[2], :]
    p = softmax(s)
    o = np.matmul(p, v)  # (1, H, n_q, Dv)
    return np.swapaxes(o, 1, 2)


def errors(out, ref):
    d = out - ref
    fin = np.isfinite(ref)
    d, r = d[fin], ref[fin]
    nr = float(np.linalg.norm(r))
    return (float(np.linalg.norm(d)) / nr if nr else 0.0,
            float(np.max(np.abs(d))) / float(np.max(np.abs(r))) if r.size and np.max(np.abs(r)) else 0.0)


def main():
    w = Weights(sys.argv[1])
    rows = []
    for cell in sys.argv[3:]:
        with open(os.path.join(cell, "dump", "meta.tsv")) as f:
            meta = list(csv.DictReader(f, delimiter="\t"))
        ops = {}
        for m in meta:
            ops.setdefault(int(m["seq"]), {})[m["role"]] = m
        produced = {(m["call"], m["tensor"]): m for m in meta if m["role"] == "dst"}
        for seq in sorted(ops):
            o = ops[seq]
            d = o["dst"]
            op = d["op"]
            par = [float(x) for x in d["op_params"].split(",")]
            out = load(cell, d, w)
            if op == "SOFT_MAX":
                key = (d["call"], o["src0"]["tensor"])
                if key not in produced:
                    raise SystemExit(f"{cell}: in-place SOFT_MAX input {key} was not dumped")
                o = dict(o, src0=produced[key])
            src = {r: load(cell, o[r], w) for r in o if r != "dst"}
            if op == "MUL_MAT":
                ref = ref_mul_mat(src["src0"], src["src1"])
            elif op == "SOFT_MAX":
                ref = ref_soft_max(src["src0"], src.get("src1"), par[0], par[1])
            elif op == "FLASH_ATTN_EXT":
                ref = ref_flash_attn(src["src0"], src["src1"], src["src2"], src.get("src3"), par[0], par[2])
            else:
                continue
            nre, mre = errors(out, ref)
            nre_h = mre_h = ""
            if op == "MUL_MAT" and o["src0"]["type"] == "f16":
                a, b = errors(out, ref_mul_mat(src["src0"], src["src1"].astype(np.float16).astype(np.float64)))
                nre_h, mre_h = f"{a:.3e}", f"{b:.3e}"
            rows.append(dict(cell=os.path.basename(os.path.normpath(cell)), run=os.path.basename(os.path.dirname(os.path.normpath(cell))),
                             call=d["call"], node=d["node"], op=op, src0_type=o["src0"]["type"], ne=d["ne"],
                             norm_rel_err=f"{nre:.3e}", max_rel_err=f"{mre:.3e}", norm_rel_err_h16=nre_h,
                             max_rel_err_h16=mre_h))
    with open(sys.argv[2], "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    for r in rows:
        print(f"{r['cell']:<44} call{r['call']} {r['node']:<16} {r['op']:<15} {r['src0_type']:<5} "
              f"norm {r['norm_rel_err']}  max {r['max_rel_err']}  h16 {r['norm_rel_err_h16']} {r['max_rel_err_h16']}")


if __name__ == "__main__":
    main()
