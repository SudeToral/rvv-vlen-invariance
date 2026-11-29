# RAVE profile of the matmul (2026-11-07)

RAVE is the RISC-V Analyzer of Vector Executions, BSC's QEMU tracing plugin (Vizcaino et al., arXiv 2409.13639,
PPAM 2024). The HiPEAC Option C brief names it. We used it as an independent view next to our own kcount/kdp plugins.

## Setup
- **Plugin:** RAVE commit 1887b52 from repo.hca.bsc.es/gitlab/pvizcaino/rave (BSD-3-Clause).
- **QEMU:** RAVE's patched QEMU stable-10.0, built with its own makefile (`make -f makefiles/make_QEMU.mk`).
- **librave.so:** built with the VM's libdw (apt libdw-dev 0.190). We did not use RAVE's x86 LLVM or its sysroot
  tarballs: the VM is arm64, and the sysroot is /usr/riscv64-linux-gnu.
- **Region:** driver-rave = insn-count/driver.c built with `-DDRIVER_RAVE`. It adds one RAVE region ("matmul") around
  the kernel calls, using the hint instructions `add/sub x0, name, -1`. The drivers we count with have no markers.
- **Runs:** single thread, rows = k = 896, prompt (128 tokens) and decode (1 token), VLEN 128/256/1024.
  - QEMU CPU: `RAVE_CUSTOM_EXTENSIONS=zfh=true`, plus `zvfh=true` for the 16x1 kernel (x16).
  - Kernels: vlaw (ours as integrated), upstream vec_dot (with llama.cpp's chunking loops), upstream 16x1 (x16, VLEN 256 only).
- **Files:** summary.txt has the per-MAC table; the per-case files are *.csv, *.report and *.log in raw/.

## Results (matmul region, per MAC)
| case | instr | vector instr | vsetvl | vector bytes moved | avg VL (e8) |
|---|---|---|---|---|---|
| vec_dot, VLEN 128 / 256 / 1024, prompt | 0.634 | 0.157 | 0.095 | 2.000 | 32 at every VLEN |
| vlaw, VLEN 128 / 256 / 1024, prompt | 0.437 / 0.219 / 0.056 | 0.204 / 0.102 / 0.026 | ~0 | 0.286 | 8.9 / 17.8 / 71.3 |
| 16x1, VLEN 256, prompt | 0.360 | 0.212 | 0.033 | 0.270 | 23.2 |
| vec_dot, decode | 0.636 | 0.157 | 0.095 | 2.000 | 32 |
| vlaw, decode, VLEN 128 / 256 / 1024 | 0.516 / 0.262 / 0.136 | 0.199 / 0.100 / 0.050 | ~0 | 1.210 | 16 / 32 / 66 |
| 16x1, decode, VLEN 256 | 0.661 | 0.260 | 0.131 | 1.067 | 21.4 |

## Cross-check with kcount (evidence/gemv-m4-2026-11-01/counts.csv, same shapes, kernel symbols only)
Where the kernel is the same, the counts match exactly:
- **vec_dot:** vector instr 0.157, vsetvl 0.0949.
- **16x1:** 0.3597 / 0.6608 in kcount vs 0.360 / 0.661 in RAVE.

Where they differ, the cause is known:
- **vec_dot total instr:** RAVE 0.634 vs kcount 0.6105. RAVE's region also covers llama.cpp's chunking loops and the
  output copy, which kcount leaves out.
- **vlaw:** the kernel (blocked + rule 2) differs from the E6 "vla" rows, so there is no exact pair. The values are close:
  prompt 0.437 vs 0.4405 at VLEN 128.

## What RAVE adds
1. **vec_dot does not scale with VLEN.** Its vectors always hold 32 elements (one Q8_0 block), so its instructions per
   MAC stay at 0.634 from VLEN 128 to 1024. Ours drops 7.8x over the same range (0.437 -> 0.056), because the vector
   length follows VLEN.
2. **Vector bytes moved per MAC, prompt:** vec_dot 2.0 (both operands are loaded for every MAC); ours 0.286 (register
   tiling: each weight load is reused for 4 tokens); 16x1 0.270.

Both are instruction-level views, not time.
