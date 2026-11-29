#!/usr/bin/env python3
# Contract conformance suite (2026-11-13): writes cases.txt, the fixed randomized case list (format: conf_common.h).
# ONE list serves every VLEN: the contract says the result does not depend on VLEN, so every run is compared with the
# same reference output. Shapes are chosen so that, at each VLEN in 128..1024, some cases put the AVL of the uncapped
# loops inside the RVV vl window (VLMAX < AVL < 2*VLMAX), with tails and with counts that are not multiples of VLMAX.
#   VLMAX by loop:  seq-k F16 gemm e16m2 = VLEN/8 (16..128); softmax / cvar e32m2 = VLEN/16 (8..64);
#                   upstream vec_dot_f32 e32m8 = VLEN/4 (32..256); upstream vec_dot_f16 e16m1 = VLEN/16 (8..64)
# usage: python3 -I conformance/gen_cases.py > conformance/cases.txt     (deterministic: fixed seed)
import random

rng = random.Random(20261113)
seed = [1000]
lines = []
FL = [0, 0, 0, 0, 1, 1, 1, 2, 2, 3]  # flavor mix


def add(kind, flavor, nth, *p):
    seed[0] += 1
    lines.append(f"{kind} {flavor} {seed[0]} {nth} " + " ".join(str(x) for x in p))


def window(vs):  # AVL values inside the window of each VLMAX in vs
    out = []
    for v in vs:
        out += [v + 1, v + v // 2 + 1, 2 * v - 1]
    return out


REPS = 4  # the whole plan is drawn REPS times with fresh random picks and seeds
for rep in range(REPS):
    # --- F16 MUL_MAT (R3 seq-k): vector across m (AVL = M per thread) or across n (N > M and M < VLMAX) ---
    win16 = window([16, 32, 64, 128])
    for M in win16 + [1, 2, 3, 5, 16, 32, 64, 128, 256, 257, 300]:
        add("f16gemm", rng.choice(FL), 1, M, rng.choice([1, 2, 3, 4, 5, 6, 7, 9, 13]), rng.choice([1, 3, 7, 16, 31, 33, 64, 100, 129]))
    for N in win16 + [16, 33, 64, 130]:
        add("f16gemm", rng.choice(FL), 1, rng.choice([1, 2, 3, 5, 7, 11, 15, 20, 50, 100, 127]), N, rng.choice([5, 16, 31, 64, 67]))
    for nth in (2, 3, 4):  # thread splits: the per-thread AVL is M*i/nth
        for M in rng.sample(win16, 5) + [nth * 17, nth * 33 + 1, nth * 65 + 2, nth * 129]:
            add("f16gemm", rng.choice(FL), nth, M, rng.choice([1, 3, 4, 5, 9]), rng.choice([7, 32, 65]))
        for N in rng.sample(win16, 3) + [nth * 31, nth * 100 + 1]:
            add("f16gemm", rng.choice(FL), nth, rng.choice([1, 3, 7, 13, 40]), N, rng.choice([9, 64]))

    # --- Q8_0 MUL_MAT (VLA kernel): rows % 64 == 0 and K % 32 == 0 are the kernel's own limits; tokens with gemv tails ---
    for T in [1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 33]:
        for _ in range(3):
            add("q8mm", rng.choice(FL), rng.choice([1, 1, 2, 4]), rng.choice([64, 128, 192, 320]), rng.choice([32, 64, 96, 160, 352, 896]), T)
    for fl in (2, 2, 3, 3):  # more of the hard flavours
        add("q8mm", fl, 1, 64, rng.choice([96, 352]), rng.choice([5, 9]))

    # --- F32 MUL_MAT (R1 + R2): llamafile sgemm when K % 16 == 0 and M % 4 == 0, else ggml_vec_dot_f32 ---
    for K in [16, 32, 48, 64, 128, 256, 1, 5, 17, 31, 33, 47, 100, 129, 255, 257]:
        for _ in range(3):
            add("f32mm", rng.choice(FL[:9]), rng.choice([1, 1, 2, 4]), rng.choice([1, 3, 4, 8, 12, 16, 17, 32, 33, 64]), rng.choice([1, 2, 5, 7, 24, 40]), K)

    # --- flash attention. DV % 4 == 0: the tiled path (R5), DV in the window of e32m4 (VLEN/8) and not a multiple of it;
    #     DV % 4 != 0: the fork keeps upstream's per-query path (FP16 accumulators). n_kv tails, decode (NQ = 1), prompts ---
    def fa_cases(dvs, count):
        dks = [30, 34, 17, 64, 100, 129, 31, 65, 20, 36]
        for i in range(count):
            DV = dvs[i % len(dvs)]
            DK = DV if i % 3 else dks[i % len(dks)]
            NQ = rng.choice([1, 1, 2, 3, 5, 7, 8, 13, 64, 65, 70])
            NKV = max(NQ, rng.choice([1, 5, 63, 64, 65, 100, 127, 128, 129, 200]))
            NH = rng.choice([1, 2, 3, 4])
            NHKV = rng.choice([1, NH])
            mt = rng.choice([0, 1, 1, 2, 2, 3])
            fl = [0, 0, 0, 0, 0, 1, 1, 2, 3, 0][i % 10]
            add("fa", mt * 10 + fl, rng.choice([1, 1, 2, 4]), DK, DV, NQ, NKV, NH, NHKV)


    fa_cases([20, 36, 44, 64, 68, 100, 132, 200, 28, 52, 124, 252, 16, 32, 128, 12], 80)
    fa_cases([30, 34, 17, 31, 65, 129, 33, 99], 40)

    # --- dot products (R1 + R2), direct calls; 8 vectors per case ---
    ns = window([32, 64, 128, 256]) + window([8, 16]) + [1, 2, 3, 15, 16, 17, 31, 32, 64, 256, 512, 896, 1000]
    for n in ns:
        add("dotf32", rng.choice(FL[:9]), 1, n, 8)
    for n in ns:
        add("dotf16", rng.choice(FL), 1, n, 8)

    # --- softmax and cvar (R2: ordered widening sum, uncapped vsetvl) ---
    ns2 = window([8, 16, 32, 64]) + [1, 5, 8, 16, 31, 64, 100, 200]
    for n in ns2:
        add("softmax", rng.choice([0, 0, 1, 1, 2]), 1, n, 4)
    for n in ns2:
        add("cvar", rng.choice([0, 1, 2]), 1, n, 4)

    # --- RMSNorm (scalar F64 sum in the fork; listed to pin its rule) ---
    for n in [5, 31, 64, 100, 896]:
        for rows in (1, 3, 5):
            add("rmsnorm", rng.choice([0, 1]), rng.choice([1, 2]), n, rows)


# --- model-shaped cases (Qwen2.5-0.5B: n_embd 896, FFN 4864, 14 heads / 2 KV heads of size 64) ---
add("q8mm", 0, 4, 896, 896, 13)
add("q8mm", 2, 2, 4864, 896, 5)
add("q8mm", 1, 4, 896, 4864, 6)
add("f16gemm", 0, 4, 152, 152, 64)
add("f16gemm", 1, 1, 152, 1, 64)
add("fa", 10, 4, 64, 64, 152, 256, 14, 2)
add("fa", 10, 1, 64, 64, 1, 256, 14, 2)
add("f32mm", 0, 4, 896, 9, 896)
add("f32mm", 1, 1, 64, 3, 900)
add("dotf32", 1, 1, 4864, 4)
add("dotf16", 0, 1, 4864, 4)
add("softmax", 1, 1, 4096, 2)

print("# contract conformance cases (gen_cases.py, seed 20261113, REPS %d): kind flavor seed nth p0..p5" % REPS)
print("\n".join(lines))
