# Mutation test (E3): do upstream tests catch wrong RISC-V matmul results? 2026-10-31

Runtime check of the [coverage map](../../docs/coverage-map.md). We built the pinned
llama.cpp (`31385c9cebf9e5271a38e14c26e5df6dd93718b1`) three times, twice with a deliberate
bug, and ran upstream's main test suite (`ctest -L main`, the set the RISC-V CI runs) under
QEMU 8.2.2 at VLEN 256 + Zvfh, the only configuration where the repack kernels are selected (E2).
Private builds only; upstream is untouched.

## Variants

| Variant | Deliberate bug | Prediction |
|---|---|---|
| none | none (control) | all pass |
| repack | all 10 output stores of `ggml_{gemm,gemv}_{q4_0,q8_0}_16x1_q8_0` negated ([repack.diff](repack/repack.diff)) | all pass (no test checks these numbers) |
| vecdot | RVV `ggml_vec_dot_q4_0_q8_0` returns `-sumf` ([quants.diff](vecdot/quants.diff)) | test-quantize-fns fails |

## Result

| Variant | Tests passed | Failed |
|---|---|---|
| none | 50/51 | test-tokenizers-ggml-vocabs (environment, below) |
| **repack** | **50/51** | test-tokenizers-ggml-vocabs (environment) |
| vecdot | 49/51 | test-tokenizers-ggml-vocabs (environment), **test-quantize-fns** (`q4_0 dot product error: FAILED (2.181691)`, limit 0.02) |

The broken repack kernels did run: `test-thread-safety` (stories15M Q4_0, repack on)
generated coherent stories in the control and word salad with the mutation, and passed both times.

- control: "The meaning of life is a little boy who loves exploring. One day, he was in his
  backyard looking for something new..."
- repack mutation: "The meaning of life is now tearsried now when time up missing up new
  goodries when for her sad for. Sud smallest things aside words, sad. Then nothing..."

All 8 outputs per variant are in `*/thread-safety-text.txt`.

**Conclusion:** at the pinned revision, a repack kernel that returns the negated result passes
the whole main suite, while the same bug in `vec_dot` is caught. This confirms at run time that
the RISC-V repack kernels have no numerical test. Not shown: whether the Q8_0 repack kernels
ran at all (the test model is Q4_0); we only know at least one mutated kernel did.

## Environment issue (same in every variant)

`test-tokenizers-ggml-vocabs` clones a Hugging Face repo whose files are in Git LFS. The VM has
no `git-lfs`, so the files are pointer text ("invalid magic characters: 'vers'"). This is
unrelated to the kernels.

## Method details

- Script: [mutation-test/run-mutation.sh](../../mutation-test/run-mutation.sh)
  `VARIANT QEMU_CPU`. Each variant: `git archive` copy of the pinned source, patch, same CMake
  options as `rv64-default` (RelWithDebInfo, static, GCC 14 cross), full build, then
  `ctest -L main -V` with binfmt + `QEMU_CPU=rv64,v=true,vlen=256,zfh=true,x-zvfh=true`.
  Checked beforehand that binfmt honors QEMU_CPU (vlenb 32 at VLEN 256, 16 at VLEN 128).
- One run per variant. The outcome (pass/fail) is deterministic for a given binary; generated
  text uses random sampling and differs per context anyway, so only its coherence is compared.
- The first repack build was killed by the out-of-memory killer while linking (6 GB VM); the
  script stopped before testing. The rerun builds remaining targets with -j1 after a failed
  parallel build.

## Files

- `*/environment.txt`: date, variant, QEMU CPU, QEMU version, source revision.
- `*/test-results.txt`: one line per test.
- `*/ctest.log.gz`: full verbose ctest output.
- `*/thread-safety-text.txt`, `vecdot/quantize-fns-dot.txt`: the lines quoted above.
- SHA256SUMS: `shasum -a 256 -c SHA256SUMS`.
