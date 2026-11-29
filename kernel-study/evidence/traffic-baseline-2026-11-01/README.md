# E7 baseline: simulated cache traffic per MAC (before idea B), 2026-11-01

What: bytes each cache level must fetch per MAC (miss lines x 64 / MACs) for llama.cpp's vec_dot
fallback, llama.cpp's 16x1 repack (VLEN 256 only) and our kernel (variant C, gemv LMUL 4), on
Qwen2.5-0.5B shapes (896x896, 128x896, 4864x896, 896x4864), prompt 128 tokens and decode 1 token.
NOT timing.

Tool: csim TCG plugin (csim.c) on qemu-riscv64 8.2.2 + plugins: set-associative LRU, 64 B lines,
write-allocate/write-back, pseudo-random page->frame mapping, kernel-attributed counts while all
program accesses warm the caches. Validation (csim-validate.txt, `insn-count/csim-validate.sh`):
known-answer streaming tests exact; kernel L1 misses identical to QEMU contrib/plugins/cache.c.
Driver (driver.c): llama.cpp's call structure (vec_dot: ggml-cpu.c 16x16 chunking and block order;
repack: forward_mul_mat row chunks, all tokens per chunk); weights cold (128 MiB evict), activations
warm. nth=4: thread 0's chunks (round-robin assumption) with 1/4 of each shared level.
Caches: k1 = SpacemiT K1 (32 KiB L1D, 512 KiB L2/cluster; 4/8-way, 8/16-way assumed: k1, k1w);
sg2044 = Sophgo SG2044 (64 KiB L1D 2/4-way assumed, 2 MiB L2 16-way, 64 MiB L3 16-way assumed).
Command (VM): `insn-count/build.sh rv64-default && insn-count/run-traffic.sh` (3 min). One run per
point: the simulation is deterministic (fixed page hash, data-independent kernels).

## Prompt (128 tokens), nth=1, miss bytes per MAC (summary.txt has everything)

| Cache, VLEN | Kernel | L1 miss | L2 miss | L3 miss |
|---|---|---|---|---|
| K1, 256 | vec_dot | 0.596 | **0.067** (memory) | - |
| K1, 256 | 16x1 | 0.302 | **0.266** | - |
| K1, 256 | ours | 1.136 | **0.354** | - |
| K1, 128 | ours | 2.231 | **0.441** | - |
| SG2044, 128 | vec_dot | 0.492 | 0.061 | **0.008** |
| SG2044, 128 | ours | 1.786 | 0.259 | **0.012** |

Decode (1 token), memory bytes per MAC: vec_dot 1.063, 16x1 1.066, ours 1.128 (SG2044 L3: FP32
scales, +6.1%, H2) to 1.33 (K1 VLEN 128, L2 line effect below).

## Findings
- F1 confirmed: on K1 our gemm (and llama.cpp's 16x1) moves ~4-6.6x vec_dot's bytes from memory
  for prompts (weights re-streamed per 4 tokens vs per 16). On SG2044 all matrices fit in L3, so
  memory traffic is ~cold-miss only for every kernel; the gap moves to L2 (0.26 vs 0.06).
- Layout finding: our fixed 64-row interleave puts value i of 64 rows in one line; a slice of
  VLEN/16 rows uses 1/4 (VLEN 256) or 1/8 (VLEN 128) of it, and when the group's lines for all k
  do not stay in a level, every slice refetches them: L1 refills 1.1-2.2 B/MAC (16x1: 0.30), and at
  k = 4864 on K1 also the L2 level (memory 0.45 / 0.64 B/MAC at VLEN 256 / 128).
- With 4 threads the K1 L2 share (128 KiB) makes it worse: memory ours 0.67-1.19 vs vec_dot 0.16.
- Model (traffic_model.py; model.csv): memory level within ~5% for vec_dot and 16x1 at all shapes
  and for ours except where a working set is 70-110% of a level's capacity (896x4864 on K1 L2;
  k = 896 on SG2044's 2-way L1), where the simulation falls between the model's two regimes. The
  L1 line-utilization term was added AFTER the pilot (post hoc), then matched L1 within ~5% on K1.
- vec_dot's L1 misses are 2x the model at k = 896 (16 rows + 16 tokens = 30 KiB in a 32 KiB L1:
  capacity edge); associativity 4->8-way changes little (0.596 -> 0.581).

## Erratum (2026-11-02 ~11:00, added after freezing)

vec_dot's output stores (llama.cpp's memcpy) were outside the measured symbols, so every vec_dot
number here is too low by about 4/k B/MAC (0.0045 at k = 896). Corrected numbers:
../ablation-r1-2026-11-02/ (driver.c vecdot_store). The blocked kernel here also had a 64 KiB stack
cap that split k = 4864 into two token blocks; removed since.

## Re-hash note (2026-11-08)
This README was edited after freezing: the erratum above (JOURNAL 2026-11-02 ~11:45). Its
SHA256SUMS line was re-hashed on 2026-11-08 after the fresh-eyes review found the mismatch. No data file changed.
