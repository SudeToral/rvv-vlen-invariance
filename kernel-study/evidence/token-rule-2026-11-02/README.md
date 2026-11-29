# Token-blocking cost rule at llama.cpp's real token counts (pp256, pp512), 2026-11-02

Why: all earlier traffic evidence used 128 tokens; llama.cpp's default n_ubatch is 512
(pinned common/common.h:454). Question: drop token blocking (k-only, vlak), keep it always (vlab,
L2/2 rule), or use a cost rule (vlar)?

vlar (vla_q8_set_token_rule(1)): keep the L2/2 token block only if ty * 136 B > 2304 B (the token
block's activations per k-block outweigh one 64-row weight block, ty > 16 groups); otherwise do
not token-block. Derivation and predictions written before the run: JOURNAL 2026-11-02 ~12:20.
Exactness: checksums identical to vla and vecdot (896x4864x512, 896x896x512, 128x4864x258).

Run: `TOKENS="512 256" KERNELS="vecdot vecdott vlak vlab vlar" insn-count/run-traffic.sh`
(raw results/traffic/20261102T105427Z). Table: `TOKENS=512 python3 insn-count/r1_table.py traffic.csv`.
vec_dot outputs attributed (vecdot_store); single page-hash seed (R5 open).

## Result (VLEN 256, MAC-weighted over 4 Qwen shapes, fill B/MAC)

| tokens | kernel | K1 mem 1t | K1 mem 4t | SG2044 L2 1t | SG2044 L2 4t |
|---|---|---|---|---|---|
| 512 | vec_dot upstream | 0.071 | 0.166 | 0.064 | 0.069 |
| 512 | vec_dot tuned | 0.029 | 0.155 | **0.007** | 0.029 |
| 512 | ours k-only (vlak) | 0.044 | 0.084 | 0.013 | 0.038 |
| 512 | ours always token-block (vlab) | 0.029 | 0.078 | 0.009 | 0.031 |
| 512 | **ours cost rule (vlar)** | **0.025** | **0.062** | 0.009 | **0.028** |
| 256 | vec_dot tuned | 0.027 | 0.156 | **0.009** | 0.026 |
| 256 | vlak / vlab / **vlar** | 0.023 / 0.031 / **0.023** | 0.081 / 0.079 / **0.059** | 0.011 / 0.010 / 0.010 | 0.024 / 0.029 / **0.024** |

Findings:
1. Prediction confirmed: vlar equals the better of vlak/vlab on every shape and cache (per-shape
   table in JOURNAL), so it is the best of our variants in every column. Dropping token blocking
   (vlak) would have lost 1.5-1.8x at pp512 (K1 0.044, SG2044 L2 0.013).
2. Magnitudes: the simple cost argument predicted the ordering but under-estimated absolute
   traffic by ~1.6-2x (e.g. K1 896x4864x512 vlab 0.040 vs predicted 0.023). Model work: R4.
3. vs tuned vec_dot: ours wins K1 1 thread (-14% pp512, -13% pp256), K1 4 threads (-60%),
   SG2044 4 threads (-3%/-8%); loses SG2044 L2 1 thread (+22% pp512, +13% pp256). Per shape,
   tuned vec_dot also wins K1 single thread on k = 896 shapes; ours wins k = 4864 clearly.

## Cost rule made the default (user, 2026-11-02 ~13:00) + correctness (review R6)

vla_q8.c: vla_token_rule defaults to 1. Driver name `vlab` keeps its E7b meaning (always block,
rule 0); `vlar` = default. Harness now runs the blocked kernels under 3 cache settings x 2 rules;
"middle" setting fixed (3 k-blocks per chunk at L1/4, was 1); new cases 64x4864x130 (rule 0:
token blocks 12+12+8 + 2 gemv tokens) and 64x896x302 (rule 1: 68+7). run-matrix.sh 8/8 PASS,
227 cases, 0/325,952 non-identical per kernel; blocked 1362 runs, 0 mismatches (correctness/,
raw results/vla-kernel/20261102T114746Z). Partial-sum mutants (VLEN 256, copies in the VM):
gemm `if (l0 == 0)` -> `if (1)`: 1,597,548 mismatches; gemv `l0 == 0 ?` -> `1 ?`: 182,138 -> both caught.
