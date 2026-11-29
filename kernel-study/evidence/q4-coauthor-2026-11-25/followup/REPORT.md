# Q4_0 silicon follow-up

## First run

**P1, logit identity.** The two upstream builds agreed bit for bit in all four preregistered cells on X100 and X60 (jobs 338883 and 338898). Rehashing all 32 native FP32 logit dumps and token records reproduced the recorded hashes and the QEMU reference. The X100 interactive allocation was canceled after writing all 16 records.

**P2, retired instructions.** In job 338905, the select-once candidate retired 31.593 billion user-mode instructions per window, versus 32.888 billion for upstream. The paired mean change was −3.937734% (95% CI −3.937735% to −3.937734%, 3 pairs). Each window contained 64 fixed-token single-thread decode steps after a shared prefill and eight warmup steps. Counters ran continuously in all six runs. The result agrees with the predicted direction and is close to the gem5 prior of −4.05%.

**P3, X100 latency.** The select-once candidate was faster in both allocations. The reduction was much larger than the preregistered 2–4% prediction. The VLEN256 candidate changes the two-block schedule, LMUL and dispatch. The original full-patch runs measured the combined effect. Job 339090 provides the ablation below.

| Job | Comparison | Baseline mean | Candidate mean | Paired mean change | Paired 95% CI |
|---|---|---:|---:|---:|---:|
| 338895 | Row dot, 12 pairs | 23.482 s | 18.607 s | −20.762% | −20.778% to −20.746% |
| 338899 | Row dot repeat, 12 pairs | 23.480 s | 18.607 s | −20.753% | −20.763% to −20.744% |
| 338903 | Tiled GEMV, 12 pairs | 12.793 s | 11.768 s | −8.015% | −8.104% to −7.927% |

The three timing comparisons used empty-context tg64, one thread pinned to CPU 0 and FA off. The displayed latency means are arithmetic. Paired changes and intervals come from the mean log ratio and its two-sided Student t interval, transformed to percent change with the supplied analyzer. An interval containing zero is inconclusive.

The tiled GEMV measurements used the collaborator’s original `q4_0_64x1` kernel as baseline. Both route probes confirmed that path. The archived commands set `GGML_RVV_DET=0`, and the matching hashes at ubatch 128 and 1 apply to that setting. The row-dot and tiled GEMV estimates describe comparisons against their own baselines. The closest prior mechanism for the paired block schedule is loop unrolling for instruction-level parallelism in [VectorWeaver](https://doi.org/10.1145/3799719).

## A. GEMV identity reference

**Job 339087 — wrong reference for this build.** The original 338903 baseline produced the prefix `bd6fbbc855ad9ad3` in the ub128-t4-FA0 cell with `GGML_RVV_DET=1`. The runner stopped after comparing it with `debace8829e781b6`. The collaborator traced the expected hash to their golden executable (SHA-256 prefix `bad9a33d`), built static with RelWithDebInfo, `-O2`, `GGML_RV_ZFH=ON`, `GGML_RV_ZVFH=ON`, and `GGML_RV_ZICBOP=ON`. The reference is specific to that build. The collaborator subsequently ran the formal contract gate with PR #1 in the golden configuration. Its committed SHA-256 records matched the golden references in 11/11 QEMU cells across VLEN 128, 256, 512, and 1024, and 12/12 X100 cells (job 339113, four baseline cells and eight candidate cells). The collaborator rehashed the raw logits before freezing the records.

**A2, same-configuration comparison.** X100 job 339103 completed successfully. The original 338903 baseline and candidate produced identical full SHA-256 hashes within all four cells with `GGML_RVV_DET=1`. This comparison uses the two 338903 executables and no golden hash.

| Cell (ubatch–threads–FA) | Baseline prefix | Candidate prefix |
|---|---|---|
| 128–4–0 | `bd6fbbc855ad9ad3` | `bd6fbbc855ad9ad3` |
| 1–4–0 | `bd6fbbc855ad9ad3` | `bd6fbbc855ad9ad3` |
| 128–4–1 | `667cce30ffbeb2bb` | `667cce30ffbeb2bb` |
| 128–1–0 | `bd6fbbc855ad9ad3` | `bd6fbbc855ad9ad3` |

The recovered 338903 baseline build log explicitly sets `GGML_RV_ZVFH=OFF`, `GGML_RV_ZFH=OFF`, and `GGML_RV_ZICBOP=OFF`, with a static Release build at `-O3 -DNDEBUG`. The recovered toolchain declares `-march=rv64gcv -mabi=lp64d`. The candidate build log shows that it copied the patched `vla_kern.inc` and incrementally rebuilt `llama-bench` in the same `tiled-build/build` directory configured by the baseline. The candidate therefore inherited that directory’s `GGML_RV_ZVFH=OFF` setting.

## B. Row-dot ablation

X100 job 339090 completed successfully with L, S, and the full patch in a single allocation. Both ub128-t1-FA0 repeats for each of L, S, and the full patch matched the original reference `277aa1b001f44cab` before timing. Both static GCC 14.2 builds completed with Zvfh disabled. The L patch keeps only the single-block u8mf2/i16m1 loop on VLEN256. The S patch makes the selector choose the two-block u8m1/i16m2 function at all VLENs. Disassembly shows L selecting the VLEN256 function on X100 and S selecting the VLEN128 function unconditionally. Both builds retain the indirect dispatch. Each timing comparison uses 12 alternating AB/BA pairs against the checksum-verified job 338895 baseline, pinned to CPU 0 with the `userspace` governor at 2.2 GHz. On X100, full versus L holds LMUL fixed, and full versus S holds two-block pairing fixed. The native comparisons measure the emitted binaries, including code placement. The patches are relative to upstream revision `31385c9cebf9e5271a38e14c26e5df6dd93718b1`.

| Variant | Baseline mean | Candidate mean | Paired mean latency change | Paired 95% CI |
|---|---:|---:|---:|---:|
| L, LMUL only | 23.478 s | 22.727 s | −3.198% | −3.221% to −3.176% |
| S, schedule only | 23.476 s | 19.924 s | −15.132% | −15.144% to −15.121% |
| Full patch | 23.477 s | 18.603 s | −20.760% | −20.776% to −20.745% |

On this X100 workload, the schedule-only binary yielded a larger latency reduction than the LMUL-only binary. The full patch reproduced the original timing. Each estimate uses the shared upstream baseline. Code placement can contribute to differences between the emitted binaries.

Rehashing the downloaded logit dumps reproduced A, A2, and B. The A2 token files also matched within all four cells. Recomputing the timing statistics with the supplied `paired-bench.py` from the 72 individual timing records reproduced all three paired CSVs. The command logs confirm alternating AB/BA order and CPU 0 affinity. The recorded timing manifests match the locally retained executables and the original 338895 baseline SHA-256.

A local VLEN256 QEMU smoke test with a short prompt and one decode step produced byte-identical FP32 logits and token files across the original baseline, L and S. Its logit SHA-256 begins `efec6886736ca016`. In a separate VLEN256 QEMU check using the full prompt and eight decode steps, both L repeats and both S repeats also matched the original ub128-t1-FA0 logit reference `277aa1b001f44cab`.

### X60 timing follow-up

Job 339162 completed on Banana (`bananaf3-1`, SpacemiT X60, VLEN256). Both comparisons used the same executable hashes, model, single-thread tg64 command and alternating 12-pair protocol as the corresponding X100 comparisons in job 339090. Runs were pinned to CPU 0 with the `performance` governor at 1.6 GHz. The full patch ran first, followed by schedule-only in the same exclusive allocation. The earlier X60 logit identity result is recorded in P1.

| Variant | X60 baseline mean | X60 candidate mean | X60 paired change | X60 paired 95% CI | X100 paired change |
|---|---:|---:|---:|---:|---:|
| Full patch | 43.354 s | 36.899 s | −14.888% | −15.141% to −14.633% | −20.760% |
| Schedule only | 43.230 s | 40.443 s | −6.447% | −6.706% to −6.187% | −15.132% |

Both variants reduced latency on X60, with smaller effects than on X100 under the respective test conditions. Rebuilding the paired analyzer inputs from all 48 individual output files reproduced both intervals. The two boards were tested at their recorded frequencies and governor settings, so the comparison demonstrates portability of the gain to a second tested configuration.

## C. Optional GEMV counter comparison

The optional GEMV counter comparison was not run. The instruction count result in P2 applies to the row-dot experiment.

## Recovered 338903 artifacts and binary provenance

The Slurm log records all four executable hashes passing before the run, and the recorded execution commands name those same paths. These are the binaries recorded for job 338903.

| Executable | SHA-256 |
|---|---|
| baseline/llama-bench | `fa59cd817378a9f78a9ed7b0cedebca665b0d211bc6df85305247cc67fae6046` |
| baseline/logit-dump | `dd45f623296622f9ac20c846db6bf8b86266aac109d13e83981dfb3e5763ba93` |
| candidate/llama-bench | `32635589bb3f77288f6970c75da515f32c67322142e99e58494f300da62643f7` |
| candidate/logit-dump | `37bdc611fc9af2c87c9b6728e401eddb8429323c70d272df9f41fe0159054884` |

The original patch, README, four focused QEMU logs, both build logs, toolchain file, prompt and all four executables were recovered on BSC and passed the archived SHA-256 checks. The downloaded copies also passed SHA-256 verification against the original manifest. The raw follow-up archive includes those files, the three job logs, accounting, machine information, exact commands, per-pair output and raw logits.
