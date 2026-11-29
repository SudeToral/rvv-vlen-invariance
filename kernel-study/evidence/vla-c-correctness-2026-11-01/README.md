# vla_q8 variant C correctness under QEMU (E6, correctness part), 2026-11-01

Change vs E4 (evidence/vla-correctness-2026-10-31/): inner loop of gemm and gemv. Each weight
vector (vl rows, int8) is sign-extended to int16 once (`vsext.vf2`), shared by the 4 tokens,
then one `vwmacc.vx` (int16 x int16 -> int32) per token. E4 used `vwmul.vx` (int8 -> int16) +
`vwadd.wv` (-> int32) per product. Exact for any int8 input: |product| <= 2^14, block sum <= 2^19.
The E4 kernel stays in vla_q8.c as `vla_gemm/gemv_q8_0_q8_0_base` (ablation baseline) and is
tested in the same runs.

## Method

Same harness, cases, seed and matrix as E4 (`./vla-kernel/run-matrix.sh` in the VM, 1 min 40 s):
VLEN 128/256/512/1024 x {rv64-default on a Zvfh CPU, rv64-nozvfh on a CPU without Zvfh/Zvfhmin};
225 cases, incl. all-(-128) and alternating 127/-128 patterns for weights AND activations.

## Results

| Kernel | Runs | Non-identical outputs per run |
|---|---|---|
| vla_q8 C (new) | 8/8 PASS | 0 / 298,688 |
| vla_q8 E4 base | 8/8 | 0 / 298,688 |
| ggml vec_dot | 8/8 | 0 / 298,688 |
| ggml 16x1 repack (VLEN 256, Zvfh build only) | 1 | 0 / 298,688 |

Harness sensitivity (deliberate bugs in C, VLEN 128 no-Zvfh, built by hand in the VM from sed
copies; not scripted): zero- instead of sign-extension of weights -> 229,373 mismatches;
gemm token 0 activation -128 replaced by -127 -> 31,823; same in gemv -> 20,894. All 3 FAIL.

Inner loop (GCC 14 -O2, vla_q8-rv64-default.dis.gz, vla_gemm_q8_0_q8_0 at 0x342):
vle8, 4 lb, vsext.vf2, 4 vwmacc.vx, 2 addi, bne = 13 instructions per value position
(4*vl MACs); E4: 22 (incl. 2 vsetvli, 4 vmv2r). Matches the codegen probe
(codegen-probe-inner*.{c,dis}). Static count only.
