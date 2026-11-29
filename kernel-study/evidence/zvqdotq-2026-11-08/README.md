# Wide slices (vlax) and a Zvqdotq dot-product kernel (vlaq), with the instruction added to QEMU (2026-11-08)

Two kernel variants build on vlaw, which is the kernel as integrated: token rule 2 + private partial sums.
1. **vlax**: the gemm slices are VLEN/8 rows wide instead of VLEN/16. It is used only when VLEN < 1024.
2. **vlaq**: uses Zvqdotq, the draft RISC-V vector dot-product extension. This extension is NOT ratified. We used draft
   v0.0.2 from github.com/riscv/riscv-dot-product. `vqdot.vx` adds 4 signed int8 x int8 products into each 32-bit element.

Why vlax: RAVE showed that 53% of vlaw's instructions at VLEN 128 are scalar (evidence/rave-2026-11-07).

Predictions for vlax (P-L1..P-L5) were written to JOURNAL.md (2026-11-08) before measuring. vlaq had no JOURNAL
pre-registration. Its estimate was given to the user in chat beforehand, and JOURNAL 2026-11-08 ~12:00 records it.

## The instruction in QEMU
- **What we wrote:** src/apply-qemu.py adds `vqdot.vv` and `vqdot.vx` (signed variants only, SEW 32, CPU property
  `x-zvqdotq`) to QEMU 8.2.2 (kcount/csim plugins) and QEMU 10.1.2 (kdp plugin). It is our own minimal implementation.
  Its semantics follow M. Chou's QEMU series ("[PATCH v5 0/4] Add RISC-V Zvqdotq extension support", qemu-devel,
  2026-01-08).
- **Encoding:** funct6 101100, OPMVX/OPMVV, major opcode 0x57.
- **Negative control:** the same harness on a CPU without `x-zvqdotq` stops with SIGILL (exit 132). The instruction
  really executes in our QEMU code.

## Kernel (src/vla_q8.c)
- **vlax** (`vla_slices_m4`): e32m4 slices. The 4 tokens' int32 sums take 16 vector registers, so the FP32 sums wait in
  a slice-local buffer between k-blocks. There are no vector spills (checked in the disassembly).
- **vlaq**:
  - **Weights:** `vla_repack_q8_0_dot` puts 4 consecutive values of a row into one 32-bit lane; the size does not change.
  - **Activations:** llama.cpp's own 4x4 interleave, where one 32-bit word holds 4 values of one token.
  - **gemm** (`vla_slices_dot`): e32m2. Accumulators are pinned to v8-v14, weights to v16, activation words to t0-t3.
    The instruction is emitted as a raw `.word`, because GCC 14 does not know it.
  - **gemv** (`vla_gemv_q8_0_q8_0_dot`): e32m4.
  - **Bug found in the disassembly:** GCC turned a 4-byte memcpy into an e8 vector copy, which would have run vqdot at
    SEW 8. It is now two halfword loads.
- **Correctness argument:** the integer block sums are exact. The FP operations per output and their order are the same
  as in vlaw, so the outputs are bit-identical.

## Results
1. **Harness** (raw/harness-wide, raw/harness-final):
   - blocked kernels, rules 0-5 (incl. wide): 4104 cases bit-identical at VLEN 128/256/512/1024, both llama.cpp builds;
   - Zvqdotq (`HARNESS_DOT=1`, x-zvqdotq): 1368 cases bit-identical at VLEN 128/256/512/1024
     (raw/harness-final/zvqdotq-vlen128-1024.txt has 128 and 1024 after the wide-rule change; JOURNAL ~12:00 has all
     four VLENs from the earlier run).
2. **llama.cpp end to end** (raw/int-test-dot): the fork with `GGML_VLA_Q8=dot` on QEMU with x-zvqdotq, VLEN 128.
   - int-test: PASS 130/130; every tensor uses q8_0_64x4. The mismatches are the same tie tokens as the q8_0_64x1 path,
     with 0 unexplained.
   - llama-perplexity for Qwen2.5-0.5B Q8_0: PPL 2.0766. This equals upstream 16x1 and our other kernel.
3. **Work per MAC** (summary.txt = `python3 src/summary.py`): MAC-weighted over the 4 Qwen2.5-0.5B shapes, 1 thread,
   GCC 14. Each cell is instructions / datapath bits.

| | VLEN 128 | VLEN 256 | VLEN 512 | VLEN 1024 |
|---|---|---|---|---|
| prompt: upstream vec_dot | 0.604 / 49.1 | 0.604 / 49.2 | 0.604 / 49.4 | 0.604 / 49.7 |
| prompt: upstream 16x1 | - | 0.360 / 86.2 | - | - |
| prompt: vlaw | 0.445 / 42.6 | 0.223 / 42.6 | 0.112 / 42.6 | 0.057 / 42.6 |
| prompt: vlax | 0.232 / 45.0 | 0.118 / 45.0 | 0.060 / 45.0 | 0.057 / 42.6 |
| prompt: vlaq | 0.139 / 14.6 | 0.070 / 14.6 | 0.036 / 14.6 | 0.019 / 14.6 |
| decode: vec_dot | 0.604 / 49.1 | 0.604 / 49.2 | 0.604 / 49.4 | 0.604 / 49.7 |
| decode: 16x1 | - | 0.661 / 92.5 | - | - |
| decode: vlaw = vlax | 0.515 / 62.0 | 0.261 / 62.0 | 0.134 / 62.0 | 0.134 / 63.0 |
| decode: vlaq | 0.228 / 22.0 | 0.117 / 22.0 | 0.062 / 22.0 | 0.062 / 23.0 |

The vec_dot rows come from raw/counts-vlax and raw/datapath-vlax (same driver code path for vec_dot).

**How bits are counted (kdp):** vl x the widest element width. vqdot counts as vl x 32 bits, and each 32-bit element
does 4 MACs. The cost model therefore assumes that a vqdot takes the same datapath work per 32-bit element as an
ordinary 32-bit vector op. A real implementation may need more than one beat per element. This is an assumption, not a
measurement.

## Reading (revised 2026-11-08 after the independent review, JOURNAL ~15:00)
- **vlax:** roughly halves instructions at VLEN 128-512 (-46 to -48%; GCC 14 only) at the same ALU work. All of the +5%
  datapath bits are vector loads/stores to an L1-resident sum buffer: ALU bits are 39.05 in both, and vector memory
  bits go from 2.57 to 4.91 per MAC. Memory traffic: see the P-L5 check (JOURNAL).
- **Gain breakdown at VLEN 128, prompt, instructions:**
  - vec_dot -> vlax (tiling, RVV 1.0): 2.6x;
  - vlax -> vlaq (the Zvqdotq instruction): 1.67x;
  - vlaq uses e32m2 slices; a wide + vqdot combination is not built.

  Quote the ISA gain against vlax, the current default, not against vlaw.
- **Datapath bits of vlaq depend on the cost of one vqdot element.** kdp counts 1 beat (vl x 32 bits for 4 MACs). This
  is the optimistic bound. The non-vqdot bits are 6.64 per MAC in prompt and 14.04 in decode.

  | beats per vqdot element | prompt bits/MAC | vs vec_dot 49.1 | vs vlax 45.0 | decode bits/MAC | decode vs vec_dot |
  |---|---|---|---|---|---|
  | 1 | 14.6 | 3.4x | 3.1x | 22.0 | -55% |
  | 2 | 22.6 | 2.2x | 2.0x | 30.0 | -39% |
  | 4 | 38.6 | 1.27x | 1.17x | 46.0 | -6% |

  "Decode becomes a clear datapath win" holds only under the 1-beat assumption, so it is retracted as a general claim.
  The decode comparison also uses the GCC vlaw gemv. The clang int16-pair gemv (evidence/r2-response-2026-11-04)
  already reaches 46.0 bits/MAC.
- **Independence of the check:** the QEMU instruction and the kernel come from one reading of the draft. The harness
  would catch byte-swapped or unsigned variants, because its random int8 data is bitwise compared with a scalar
  reference. A shared misreading of the draft would still pass. Cross-check with M. Chou's own patches: JOURNAL.
- **Raw `.word` sites:**
  - They are correct by inspection. 0xb302e457 decodes as vqdot.vx v8, v16, t0, and every site follows `vle32.v v16`
    at e32 with the same vl.
  - Nothing in the code guarantees the vtype before the asm. SEW mismatches trap with SIGILL; LMUL/vl mismatches would
    be silent.
  - Tested with GCC 14 only.
  - The dot harness ran at VLEN 256 and 512 on an earlier object and at 128 and 1024 on the final one; the re-run on
    the final object is in JOURNAL.
- **End to end:** PPL is identical at VLEN 128 for one model and 256 tokens. int-test (130/130) is the stronger evidence.
- **Method:** vlaq is exploratory (not pre-registered). Instruction counts follow deterministically from the code.
- **Scope:** no time and no hardware. The extension is a draft and may change (it may be renamed Zvdot4a8i; the rename
  is unverified).
- **Erratum (review m4):** summary.txt before this revision showed vec_dot at VLEN 256 from one sanity shape, and it
  counted the x16 sanity seeds three times. src/summary.py now filters seeds and reads vec_dot from the vlax runs.

## Addendum 2026-11-08 (after freezing): review M4 closed
- The raw vqdot words are now checked on every build: vla-kernel/check-vqdot.py runs a vtype dataflow over each
  function's disassembly. Every word must see e32 and the slice LMUL on all paths. build.sh and int-test.sh fail
  otherwise.
- Results are in results/m4-check/20261108T180803Z. Two negative controls fail as intended: an edited vsetvli, and the
  real first-version memcpy code (e8,mf4).
- The kernel code is unchanged, so the counts in this directory stay valid.

## Re-hash note (2026-11-08)
src/summary.py and summary.txt were updated after freezing by the review fixes of 2026-11-08 (review m4:
seed filter, vec_dot from the vlax runs; see the erratum above). Their SHA256SUMS lines were not updated then. Re-hashed
2026-11-08 after an independent check: `python3 -I src/summary.py` regenerates summary.txt exactly, and all raw/ files
match their original hashes. The results table above showed the pre-erratum vec_dot 0.605 at VLEN 256; corrected to summary.txt's 0.604
in the same edit.
