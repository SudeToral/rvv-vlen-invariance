# Response to the two jury-style reviews of the report (2026-11-09)

Two fresh-context reviews of paper/main.pdf (JOURNAL 2026-11-09) asked for: an explanation of *why* the kernel needs
fewer instructions, all numbers from the default (FP16-scale) kernels, a check of the Zvqdotq status, related work
(KleidiAI, IREE), and the per-VLEN tiled kernels of llama.cpp PR #20723 as a baseline. This folder freezes the
measurements and sources behind those changes. Predictions for every measurement were written to JOURNAL.md before
the runs (MIX-P1..P5, QH-P1..P6, PR-P1..P5); file order only, nothing externally timestamped.

All counts: GCC 14 -O2, QEMU user mode, MAC-weighted over the four Qwen2.5-0.5B matmul shapes, prompt = 128 tokens,
decode = 1 token, seed 0x19b4a73d, kernel-only. Compare kernels only within one counting run.

## 1. Instruction mix (raw/insn-count/20261109T083413Z; src/kcount.c mix=1, src/mix_table.py)
- kcount got an optional `mix=1` mode (counts per instruction word per symbol). QEMU 8.2's plugin disassembly gives
  raw words, so mix_table.py decodes them with GNU as/objdump (rv64gcv_zfh_zvfh) and groups them.
- Check: group sums equal kcount's class totals in every run (asserted).
- Prompt, VLEN 128, instr/MAC (scalar / vsetvl / vector load-store / int mul-add / unpack / FP fold / other):
  vec_dot Q8_0 0.353 / 0.095 / 0.063 / 0.063 / 0 / 0 / 0.032 = 0.604; ours (vlaxh) 0.124 / 0.002 / 0.021 / 0.063 /
  0.017 / 0.006 / 0.003 = 0.236. Same integer multiply-add count; the difference is overhead. Scalar share 52% vs 58%.
- Paper: Fig. 3 (paper/data/mix_prompt.csv).

## 2. Whole-op ratios with the FP16 default (raw/whole-op-fp16/20261109T083527Z)
Computed, not re-run: same method and quantizer counts as evidence/rvv-quant-2026-11-08 (the script reproduces that
folder's 2.60x / 3.97x exactly). vec_dot / ours at VLEN 128: Q8_0 2.55x, Q4_0 3.88x.

## 3. Zvqdotq with FP16 scales (vlaqh)
- Code: src/vla_q8.c (vla_repack_q8_0_dot_h, vla_slices_dot_h, vla_gemv_q8_0_q8_0_dot_h, third include of
  src/vla_kern.inc with VLA_DOTK -> vla_gemm_q8_0_q8_0_blocked_hd). disdiff: 41/41 (plain) and 43/43 (TLS) existing
  functions identical up to assert line numbers. check-vqdot PASS (10 words).
- Exactness (raw/vqdot-h/20261109T083919Z): 1368 cases x 2 builds x VLEN 128-1024, 0 not bit-identical; FP32 Zvqdotq
  and all other cases PASS.
- Counts (raw/insn-count/20261109T084643Z, ~/src/qemu-zvq + x-zvqdotq) and datapath (raw/datapath/20261109T084841Z):
  prompt instr/MAC vlaqh 0.1485 / 0.0751 / 0.0385 / 0.0202 at VLEN 128-1024; vlaxh / vlaqh 1.59x at 128-512, 2.90x at
  1024 (vlaqh slices are VLEN/16 rows, so they reach the 64-row cap only at 1024). Bits 16.0 prompt, 27.5 decode.

## 4. Zvqdotq status and related work (raw/related-read/20261109T084522Z, raw/xnnpack-read/20261108T213318Z)
- Zvqdotq is now Zvdot4a8i, draft v0.7 (riscv-isa-manual PR #2576, spec file copy). vdot4a.vx = funct6 101100, OPMVX,
  signed 4 x int8 into SEW 32 = our raw word, unchanged.
- IREE extended abstract (arXiv:2508.14899) PDF copy. KleidiAI and the other sources: see PAPER_NOTES.md related work.

## 5. Baseline: llama.cpp PR #20723 per-VLEN Nx1 kernels
- Source: riseproject-dev/llama.cpp 10x/riscv-quant-repack-vlens @ src/pr20723-head.txt (base 58367713 = one commit
  before our pinned 31385c9c). Build ~/build/rv64-pr20723: same options as rv64-default (Zvfh), static, ggml-cpu only.
- Tooling: src/harness.c (16x1 tests generalized to Nx1, N = VLEN/16; unchanged on the pinned builds), src/driver.c
  (kernels prq8 / q4pr), MAX_SYMS 48 in src/kcount.c, kdp.c, csim.c, src/run-counts.sh.
- Exactness (raw/pr20723-harness/20261109T142359Z): Q8_0 Nx1 0 differences at all four VLENs (also exact); Q4_0 Nx1
  differs from the vec_dot-order reference on 2210 of 10240 high-sum outputs (16x1's FP order). The harness labels
  still say "16x1"; the "Nx1 baseline: N =" line names the kernel.
- Counts (raw/insn-count/20261109T142408Z) and datapath (raw/datapath/20261109T142647Z), same run as ours:

  | prompt instr/MAC | VLEN 128 | 256 | 512 | 1024 |
  |---|---|---|---|---|
  | Q8_0 PR Nx1 / ours | 0.729 / 0.236 | 0.365 / 0.120 | 0.182 / 0.061 | 0.091 / 0.058 |
  | Q4_0 PR Nx1 / ours | 0.478 / 0.211 | 0.239 / 0.106 | 0.105 / 0.054 | 0.052 / 0.052 |

  Datapath bits/MAC (all VLENs): Q8_0 PR 86.2 vs ours 46.3; **Q4_0 PR 25.2 vs ours 28.7 (PR fewer)**. Decode Q4_0 at
  VLEN 1024: PR 0.096 vs ours 0.111 instr/MAC (**PR fewer**). The PR's Q4_0 16x1 (0.239) is slower than master's (0.199).

## 6. Paper state (paper/)
main.tex, main.pdf (6 pages, tectonic 0.17.0), make_figs.py, data/ as of this freeze.

Files: SHA256SUMS (`shasum -a 256 -c SHA256SUMS`).
