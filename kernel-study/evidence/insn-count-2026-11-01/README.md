# Dynamic instruction counts per MAC (E6 counts), 2026-11-01

What: instructions executed inside each kernel's own functions, per multiply-accumulate (MAC),
for Qwen2.5-0.5B matmul shapes. Tool: kcount TCG plugin on qemu-riscv64 8.2.2 built from
Ubuntu's source package with plugins (insn-count/README.md). Driver calls kernels as llama.cpp
does (gemm per 4 tokens + gemv tail; vec_dot per row x token). NOT timing.

Not counted: activation quantization, weight repack, llama.cpp's loop around vec_dot
(the last one slightly favors vec_dot).

Setup: shapes rows x k = 896x896, 128x896, 4864x896, 896x4864; tokens 128 (prompt) and 1
(decode); VLEN 128/256/512/1024; seed 0x19b4a73d; kernels vla (variant C), base (E4 kernel),
vecdot (rv64-default and rv64-nozvfh builds), x16 (Zvfh build, VLEN 256 only).
Command (VM): `./insn-count/run-counts.sh` (1.5 min). Raw logs: raw.tar.gz; table: counts.csv.

Determinism: counts identical for 3 seeds (896x896x128, VLEN 256, all 4 kernels) and identical
between the two vec_dot builds -> kernels have data-independent control flow; one run each.

## Instructions per MAC, MAC-weighted over the 4 shapes (scalar share in parentheses)

Prompt (128 tokens):

| VLEN | vec_dot | 16x1 repack | E4 base | **C (ours)** |
|---|---|---|---|---|
| 128 | 0.604 (58%) | - | 0.720 (32%) | **0.440** (53%) |
| 256 | 0.604 | 0.360 (32%) | 0.360 | **0.220** |
| 512 | 0.604 | - | 0.181 | **0.110** |
| 1024 | 0.604 | - | 0.091 | **0.056** |

Decode (1 token):

| VLEN | vec_dot | 16x1 repack | E4 base | **C (ours)** |
|---|---|---|---|---|
| 128 | 0.604 | - | 1.361 | **0.990 (worse than vec_dot)** |
| 256 | 0.604 | 0.661 | 0.681 | **0.495** |
| 512 | 0.604 | - | 0.340 | **0.248** |
| 1024 | 0.604 | - | 0.170 | **0.124** |

Findings:
- C vs E4 base: -39% at every VLEN (prompt), -27% (decode). Static prediction 13/22 = -41%.
- Prompt: C below vec_dot at every VLEN incl. 128 (-27%); at VLEN 256 -39% vs llama.cpp's 16x1.
- Decode at VLEN 128: C's gemv (8 rows x 1 token per step) needs 64% more instructions than
  vec_dot (LMUL 2, 32 values per step). H3 "every VLEN" fails for decode at VLEN 128.
- About 53-59% of C's instructions are scalar (4 activation byte loads + loop overhead per
  value position): the next bottleneck.
