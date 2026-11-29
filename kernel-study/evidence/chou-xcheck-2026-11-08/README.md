# Independent cross-check of the Zvqdotq kernel on M. Chou's QEMU implementation (2026-11-08)

The review of 2026-11-08 (finding M3) pointed out a weakness: our QEMU instruction (zvqdotq/apply-qemu.py) and our
kernel came from one reading of the draft spec, so a shared misreading would pass every test. This check runs the same
binaries on QEMU 10.1.2 with the SiFive author's own patch series instead of ours.

## Setup
- **Patch series:** M. Chou, "[PATCH v5 0/4] Add RISC-V Zvqdotq extension support", qemu-devel, 2026-01-09. Taken from
  patchew 20260109073154.46251-1-max.chou@sifive.com. The mbox and the decoded patches are in patches/ (GPL-2.0-or-later
  QEMU code), decoded with split-mbox.py.
- **How it was applied** to a fresh QEMU 10.1.2 tarball: all hunks applied unchanged except the insn32.decode hunk.
  v5 is based on riscv-to-apply.next, so that hunk failed on context; its 8 lines were appended verbatim. The CPU
  property is `x-zvqdotq`.
- **Binaries:** the same ones used before. raw/info.txt records the vla_q8.o and int-test sha256 and the QEMU sha256.

## Results (raw/)
- **Harness** (HARNESS_DOT=1), at VLEN 128/256/512/1024: blocked 4104 cases and Zvqdotq 1368 cases, all bit-identical.
- **Negative control:** without x-zvqdotq the run ends with SIGILL (exit 132).
- **llama.cpp fork int-test** (GGML_VLA_Q8=dot, VLEN 128): PASS 130/130; all tensors use q8_0_64x4.
- **llama-perplexity** (Qwen2.5-0.5B Q8_0, -c 128 --chunks 2): PPL 2.0766 +/- 0.34823. This equals our QEMU
  implementation, upstream 16x1 and vlax.

## Reading
- Chou's emulator decodes and executes our raw encodings (e.g. 0xb302e457) as vqdot.vx and gives bit-identical results.
  So our kernel's byte pairing, signedness and encoding agree with the series' independent reading of the draft.
- Two limits remain:
  - Both readings rest on the same draft (v0.0.2), which may still change.
  - No assembler that knows the mnemonic was available. LLVM 19 lacks it, so the encoding is checked through Chou's
    decoder, not through an assembler.
