# Review package: "the contract costs nothing" (2026-11-11)

**For:** an independent reviewer (fresh agent or person). Read-only review. Please challenge the claims, the
baselines and the evidence; do not change files.

## 1. Context in five lines
- **Project:** HiPEAC Student Challenge 2027, Option C (RISC-V). 4-6 page IEEE report, due 30 Nov 2026.
  Draft in `paper/main.tex`.
- **Problem:** llama.cpp on RVV gives different logits on cores with different VLEN (vector length).
- **Contract:** with `GGML_RVV_DET=1`, a private llama.cpp fork (pinned 31385c9c) gives bit-identical logits on every
  VLEN (128-1024), batch size, thread count and kernel choice. The contract has rules R1-R5; see
  `paper/main.tex` §"Contract".
- **Platform:** all evidence is from QEMU user mode (8.2.2 stock; plus one "tree reduction" QEMU build). Validation
  on QEMU is accepted for this challenge.
- **Cost metric:** dynamic instruction count (kcount plugin), never wall-clock time.

## 2. What changed since the last review (2026-11-08 / jury response 2026-11-09)
The old contract cost +20% / +37% / +47% instructions at VLEN 1024 for 505 / 2015 / 4042-token prompts. With flash
attention (FA) on, it cost +50% / +155% at 505 / 2015 tokens. Two changes followed. Both rest on one principle:
**vectorise across outputs, never across the reduction axis; each output is one sequential FP32 FMA chain.**

1. **seq-k (replaces old R3 for F16 products).** `ggml_rvv_det_gemm_f16` is in `src/rvv-det.h`; the dispatch is in
   `ggml-cpu.c` (`ggml_compute_forward_mul_mat`).
   - Under DET, every F16xF16 mul_mat goes through it: attention KQ and KQV, all batch sizes.
   - Each output is `vfwmacc.vf` summed over k in order. The f16xf16 product is exact in FP32, so each output equals
     a scalar `fmaf` chain.
   - The vector axis is m, or n when M < VLMAX. This choice affects speed only.
   - No lane cap is needed. Strided loads/stores are used (`vlse16`, `vsse32`).
   - Standalone prototype: `src/seqk.c`, run with `src/det-attn-run.sh`.
2. **det-FA (replaces old R5).** See the `ops.cpp` hunks in `src/llama-vla-seqk.diff` (`det_tiled`, `q_rows`).
   - **Old R5:** under DET, forced llama.cpp's per-query reference FA path.
   - **New R5:** under DET, always take upstream's **tiled** FA path. This holds for every batch size, including
     decode, and there is no split-KV.
   - The GEMMs and softmax loops run over `tile_rows` instead of the padded 64 rows. Valid rows are claimed to be
     unaffected.
   - **Argument that the tiled path is VLEN-invariant** (from reading the code; the test is in section 3):
     - The RVV `simd_gemm` vectorises across output columns, and each output is one `vfmacc.vf` chain.
     - `ggml_vec_soft_max_f32` uses lane-wise `ggml_v_expf_m2`. Its sum is `vfwredosum` seeded with the previous
       chunk, which makes it a sequential FP64 sum.
     - The max is scalar, and KV tiles have a fixed size of 64 starting at 0.
     - Rows are independent.
   - Quantised KV caches still use the reference path.

## 3. Results
**Cost.** Qwen2.5-0.5B-Instruct Q8_0, `LOGITS=last`, N_GEN 8, 1 thread, ub 128, N_CTX 4096. Prompts are prefixes of
upstream `docs/build.md`. The fixed cost (model load, measured with a 16-byte prompt) is subtracted: 6.35e9 at VLEN
1024 and 6.88e9 at VLEN 128. Units are 1e9 instructions. One run per cell; QEMU instruction counts are deterministic.

| Tokens | VLEN | FA off, DET0 (upstream) | FA off, old contract | FA off, **seq-k** | FA on, DET0 | FA on, old R5 | FA on, **det-FA** |
|---|---|---|---|---|---|---|---|
| 505 | 1024 | 17.17 | 20.63 (+20%) | **13.28 (-23%)** | 13.44 | 20.12 (+50%) | **13.50 (+0.4%)** |
| 2015 | 1024 | 108.08 | 148.34 (+37%) | **64.50 (-40%)** | 68.34 | 174.22 (+155%) | **68.19 (-0.2%)** |
| 4042 | 1024 | 326.0 | 477.8 (+47%) | **163.1 (-50%)** | 178.95 | running | running |
| 4042 | 128 | 739.4 | 742.1 (+0.4%) | **510.7 (-31%)** | 527.2 | running | running |

The percentages compare each cell with DET0 for the same FA setting.

Raw data is in `results/determinism-cost/`:

| Runs | Directories |
|---|---|
| Old contract | `*-w1-ctx{505,2015,4042}` |
| seq-k | `*-w1s-*` |
| FA on, old R5 | `*-w1fa-*` |
| det-FA | `*-w1dfa-*` |
| Fixed cost | `*-w1-fixed`, `*-w1s-fixed` |

**Invariance.** All cells use N_CTX 512, N_GEN 8 and a 152-token prompt; logits are hashed for every token.
`results/determinism/` holds:

| Directory | Build / model | Cells | Hash |
|---|---|---|---|
| `20261110T190933Z-seqk-val` | seq-k, Qwen Q8_0, FA off | VLEN 1024/128/256-vec_dot/512 ub7 t4/128 ub1 | 5/5 = 34a04862 |
| `20261111T080657Z-sk-qwen8-a` | seq-k, Qwen Q8_0 | 256 vla, 512 vec_dot, 1024 vec_dot | 3/3 = 34a04862 |
| `20261111T082424Z-sk-qwen8-tree` | seq-k, Qwen Q8_0, tree-reduction QEMU | 128, 1024 | 2/2 = 34a04862 |
| `20261111T082844Z-sk-qwen8-fa` | seq-k with old R5, FA on | 1024, 128, 128 ub1 | 3/3 = 33da5693 (= old FA canonical) |
| `20261111T083928Z-sk-qwen4` | seq-k, Qwen Q4_0 | 1024, 128, 256 vec_dot, 128 ub1 | 4/4 = debace88 |
| `*-sk-llama8` + `*-sk-llama8-rerun` | seq-k, Llama-3.2-1B Q8_0 | 1024, 128, 256 vec_dot, 128 ub1 | 4/4 = 5dc742a1 |
| `20261111T105200Z-detfa-val` | det-FA, Qwen Q8_0, FA on | 1024, 128, 256 vec_dot, 128 ub1, 1024 ub7 t1 | 5/5 = cc37083c |

Two notes on the table:
- In the `sk-llama8` run, two cells were OOM-killed. Their hash `e3b0c442` is the empty file, not a result. Both
  cells were re-run in `sk-llama8-rerun`.
- The DET0 control in `detfa-val` matches the old build's hash (9ddb1e4e). The DET0 FA cost run at 505 tokens
  matches too (c61e5305), with the instruction count within 2e5.

**Quality.** All numbers are for one prompt.
- **Qwen Q8_0 greedy tokens:** identical across seq-k, det-FA and old canonical.
- **Qwen prompt NLL:** seq-k +0.057% vs. old contract; det-FA -0.22% vs. seq-k FA off.
- **Llama:** seq-k greedy text differs from every upstream configuration from step 2 on, at a near-tie.
  - The logit gap 9471 - 876 is +0.11 for the old contract, +0.23 for upstream and -0.08 for seq-k.
  - On the prompt rows, the logit distance between seq-k and the old contract is max 0.63 / mean 0.062. Upstream VLEN
    256 vs. 1024 is 0.92 / 0.064 on the same rows.
  - Prompt NLL is equal within upstream's own spread.

## 4. Predictions vs. outcomes
All predictions were written in JOURNAL.md before each run.

| Prediction | Outcome |
|---|---|
| W1-1: old overhead grows with context (+60-110% at 4042) | Trend yes, magnitude no: +47% |
| W1-3: VLEN 128 old overhead < 2% | Holds: +0.4% |
| W1s: seq-k overhead \|x\| < 5% | Fails in the favourable direction: -23 / -40 / -50% |
| W1b-1: old R5 FA overhead < 15% | Fails: +50 / +155% |
| S2-1..3: invariance with seq-k | Holds |
| S2-4: greedy text unchanged | Fails for Llama (near-tie) |
| F-1, F-2: det-FA invariance; DET0 unchanged | Hold |
| F-3: det-FA overhead within ±10% | Holds at 505 and 2015 |
| F-4: \|dNLL\| < 0.1% | Fails favourably: -0.22% |

## 5. Decisions I am least sure about (please attack these)
1. **Is "-50%" a fair comparison?**
   - At VLEN 1024, upstream DET0 runs attention KQ through the slow `vec_dot_f16` fallback. tinyBLAS needs
     K % 128 == 0, and the head dimension is 64.
   - Part of seq-k's win is therefore an upstream performance gap, not a property of determinism.
   - A fairer baseline might be "seq-k used as a speed-only kernel with DET0 rules elsewhere". Is that the right
     baseline, and is it needed?
   - At VLEN 128, where tinyBLAS works, seq-k is still -31% at 4042 tokens.
2. **Is instruction count adequate?**
   - seq-k uses strided vector loads and stores, which kcount counts as 1 instruction each.
   - The KQ matrix in non-FA mode is materialised in memory, and memory traffic is not measured.
   - Should the paper show a datapath-weighted metric instead (the project has the kdp plugin), or a traffic proxy?
3. **Is det-FA's VLEN invariance fully argued?**
   - **Untested FA features:** `logit_softcap` (tanh), ALiBi (`max_bias`), attention sinks, F32 KV, and a DV not
     divisible by 4.
   - **Masked tiles:** whole-tile mask skip vs. per-row skip should be bit-equivalent. VKQ += 0·V is a no-op unless V
     contains inf/NaN. Is that sound?
   - **Expf branch:** `ggml_v_expf_m2` takes a vector-wide branch (`vcpop` of lanes with |n| > 126). I claim both
     branches give the same value for normal lanes. Please verify.
4. **Is the Llama finding framed correctly?** The contract fixes one canonical answer, not upstream's answer. Is it
   correct to put this in Limitations rather than treat it as a defect?
5. **Coverage gaps:**
   - Cost is measured on one model (Qwen 0.5B) and one prompt family.
   - Invariance covers three models, but Llama and Q4_0 have only 4 cells each.
   - det-FA invariance covers Qwen Q8_0 only.

## 6. Questions for the reviewer
- **Novelty:** is "one principle (vector over outputs, sequential per-output FP32 FMA chain) makes GEMM and FA both
  VLEN-invariant at ~zero instruction cost" a real contribution, or standard practice?
  - **Known prior work** (from search snippets, not yet read in full):
    - SGLang deterministic inference and vLLM batch invariance: fixed split-KV size, for batch invariance on GPUs.
    - DASH (arXiv 2601.21824): deterministic FA backward on GPUs.
    - Titopoulos et al. (arXiv 2510.06834): RVV FlashAttention, not deterministic.
    - Reproducible BLAS work (e.g. ReproBLAS, MKL CNR): not checked yet.
  - What else must be cited?
- **Evidence gaps:** which missing experiment would most weaken the claim "determinism is free at the instruction
  level"? Candidates are a second model's cost, longer generation (decode-dominated), multi-thread cost, and Q4_0
  cost.
- **Upstream claim:** is "upstream's own tiled FA already follows the principle" correctly read from the code?
- **Wording:** is any sentence in this package or the paper stronger than the evidence?

## 7. What the paper can claim now / what is missing
**Can claim:**
- Bit-identical logits across VLEN 128-1024, batch size, thread count, kernel choice, a second QEMU reduction tree,
  FA on and off, and three models (two architectures, two weight formats).
- At the instruction level, the contract costs nothing or less than upstream for prompt processing up to 2015 tokens
  with FA, and up to 4042 tokens without FA.

**Missing:**
- det-FA at 4042 tokens (running).
- Old R5 at 4042 tokens, the "before" number (running).
- det-FA invariance on Llama and Q4_0.
- Cost on a second model.
- A memory-traffic view.
- Wall-clock time, which is planned on hardware.

## Files
| Path | Contents |
|---|---|
| `src/llama-vla-seqk.diff` | Full fork diff against 31385c9c. Includes the earlier Q8/Q4 kernel work. Only the `ggml-cpu.c` mul_mat DET branch and the `ops.cpp` FA hunks are new in this round. |
| `src/rvv-det.h` | Contract helpers and seq-k (untracked file in the fork) |
| `src/seqk.c`, `src/det-attn-run.sh` | Standalone prototype |
| `src/determinism-run.sh` | Invariance driver |
| `src/.cost-seqk-tmp.sh` | Cost driver (BUILD/FORK/FA overrides) |
| `src/logit-dump.cpp` | Probe program |
| JOURNAL.md, 2026-11-10 21:40 → 2026-11-11 16:45 | Full chronology, including predictions |
