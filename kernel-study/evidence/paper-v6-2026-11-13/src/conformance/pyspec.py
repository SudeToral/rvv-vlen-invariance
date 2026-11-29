#!/usr/bin/env python3
# Contract conformance suite (2026-11-13): keeps the two specifications consistent. Recomputes the MUL_MAT and dot
# rules with the numpy arithmetic of determinism/spec.py (fma_f32, spec_f16, the Q8_0 fold) from the inputs that the
# scalar C reference (cref.c) dumped, and compares with cref's outputs bit for bit (NaN payloads ignored: the host is
# not RISC-V). Flash attention, softmax, cvar and RMSNorm exist only in cref.c.
# usage: python3 -I conformance/pyspec.py RESULT_DIR      -> RESULT_DIR/pyspec.csv
import csv
import os
import sys

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "determinism"))
sys.path.insert(0, here)
import compare  # noqa: E402
import spec  # noqa: E402


def q8_round(v):
    """The contract's activation rounding (cref.c q8_round): roundf, out of range as RISC-V (low byte of sat32)."""
    v64 = v.astype(np.float64)
    bad_hi = np.isnan(v64) | (v64 >= 2147483648.0)
    bad_lo = v64 <= -2147483648.0
    safe = np.where(bad_hi | bad_lo, 0.0, v64)
    r = (np.sign(safe) * np.floor(np.abs(safe) + 0.5)).astype(np.int64)
    r = ((r + 128) % 256) - 128  # low byte, signed
    return np.where(bad_hi, -1, np.where(bad_lo, 0, r))


def spec_q8_ext(qw, dw, x):
    T, K = x.shape
    xb = x.reshape(T, K // 32, 32)
    amax = np.max(np.abs(xb), axis=-1)
    d = (amax / np.float32(127)).astype(np.float32)
    with np.errstate(all="ignore"):
        idv = np.where(d != 0, np.float32(1) / d, np.float32(0)).astype(np.float32)
        q = q8_round((xb * idv[..., None]).astype(np.float32))
        da = d.astype(np.float16).astype(np.float32)
    acc = np.zeros((T, qw.shape[0]), dtype=np.float32)
    with np.errstate(all="ignore"):
        for l in range(K // 32):
            sumi = q[:, l, :].astype(np.float64) @ qw[:, l, :].T.astype(np.float64)
            sc = (da[:, l][:, None] * dw[:, l][None, :]).astype(np.float32)
            acc = spec.fma_f32(sumi, sc, acc) if np.all(np.isfinite(sc)) and np.all(np.isfinite(acc)) else fma_nonfinite(sumi, sc, acc)
    return acc


def fma_nonfinite(a, b, c):
    """fma_f32 for arrays with inf/NaN: the finite entries through spec.fma_f32, the others by IEEE rules in f64."""
    a = np.asarray(a, dtype=np.float64)
    b = np.broadcast_to(b, a.shape).astype(np.float32)
    c = np.broadcast_to(c, a.shape).astype(np.float32)
    fin = np.isfinite(b) & np.isfinite(c)
    out = (a * b.astype(np.float64) + c.astype(np.float64)).astype(np.float32)  # inf/NaN propagate correctly
    if np.any(fin):
        out[fin] = spec.fma_f32(a[fin], b[fin], c[fin])
    return out


def dot16(x, y):
    """x (R, n), y (R, n) f32 -> (R,) f32: 16 lanes, element i in lane i % 16, lanes added in order."""
    R, n = x.shape
    lane = np.zeros((R, 16), dtype=np.float32)
    for i in range(n):
        lane[:, i % 16] = spec.fma_f32(x[:, i], y[:, i], lane[:, i % 16])
    s = np.zeros(R, dtype=np.float32)
    for j in range(16):
        s = (s + lane[:, j]).astype(np.float32)
    return s


def same(a, b):
    a = np.ascontiguousarray(a, dtype=np.float32).reshape(-1)
    b = np.ascontiguousarray(b, dtype=np.float32).reshape(-1)
    eq = (a.view(np.uint32) == b.view(np.uint32)) | (np.isnan(a) & np.isnan(b))
    return int(np.count_nonzero(~eq))


def main():
    d = sys.argv[1]
    cases = compare.read_cases(os.path.join(d, "cases.txt"))
    ref = np.fromfile(os.path.join(d, "ref", "out.bin"), dtype=np.uint32)
    rows, off = [], 0
    tot = {}
    np.seterr(over="ignore", invalid="ignore")
    for i, c in enumerate(cases):
        n, p, kind = c["words"], c["p"], c["kind"]
        out = ref[off:off + n].view(np.float32)
        off += n
        f = lambda ext, dt: np.fromfile(os.path.join(d, "inputs", f"{i:05d}.{ext}"), dtype=dt)  # noqa: E731
        if kind == "f16gemm":
            M, N, K = p[:3]
            got = spec.spec_f16(f("a.f16", np.float16).reshape(M, K), f("b.f32", np.float32).reshape(N, K))
        elif kind == "q8mm":
            R, K, T = p[:3]
            qw, dw = spec.split_q8(f("w.q8", np.uint8).reshape(R, K // 32, 34))
            x = f("x.f32", np.float32).reshape(T, K)
            got = spec_q8_ext(qw, dw, x)
            if c["flavor"] % 10 in (0, 1):  # ordinary inputs: spec.py's own function must agree as well
                assert same(got, spec.spec_q8(qw, dw, x)) == 0, i
        elif kind == "f32mm":
            M, N, K = p[:3]
            a, b = f("a.f32", np.float32).reshape(M, K), f("b.f32", np.float32).reshape(N, K)
            got = np.stack([dot16(a, np.broadcast_to(b[j], a.shape)) for j in range(N)])
        elif kind == "dotf32":
            got = dot16(f("x.f32", np.float32)[None], f("y.f32", np.float32)[None])
            out = out[:1]  # only the first vector's inputs are dumped
        elif kind == "dotf16":
            got = dot16(f("x.f16", np.float16).astype(np.float32)[None], f("y.f16", np.float16).astype(np.float32)[None])
            out = out[:1]
        else:
            continue
        nd = same(got, out)
        rows.append(dict(case=i, kind=kind, flavor=c["flavor"], p=" ".join(str(x) for x in p), words=out.size, differing_words=nd))
        t = tot.setdefault(kind, [0, 0, 0, 0])
        t[0] += 1
        t[1] += nd == 0
        t[2] += out.size
        t[3] += nd
    with open(os.path.join(d, "pyspec.csv"), "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("numpy rules (determinism/spec.py arithmetic) vs cref.c:")
    for k, t in tot.items():
        print(f"  {k:<8} cases {t[1]}/{t[0]} equal, words differing {t[3]}/{t[2]}")
    for r in rows:
        if r["differing_words"]:
            print("  MISMATCH", r)


if __name__ == "__main__":
    main()
