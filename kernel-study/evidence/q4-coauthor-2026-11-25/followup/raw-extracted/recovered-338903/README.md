# Tiled Q4_0 decode on silicon

Both static builds use the collaborator's archived llama.cpp fork from
`paper-v7-silicon` at `598727ec61ad95731f667a7dc7d6e01670efeee0`.
The fork snapshot is `kernel-study/evidence/paper-v6-2026-11-13/src/fork`,
based on llama.cpp `31385c9cebf9e5271a38e14c26e5df6dd93718b1`.
The candidate adds `q4-tiled-pair.patch` to the fork's VLA kernel sources.
Both builds use GCC 14.2, O3, plain RVV, and the same llama.cpp build directory.
The candidate rebuild compiled the VLA kernel object and relinked the clients.
The build logs and disassembly are under each variant.

Use the existing Qwen2.5-0.5B-Instruct Q4_0 GGUF on the board. The runner checks
the model and bundle SHA-256 hashes. Pick one allowed CPU number within the
allocated node's affinity mask and set `CPU` and `MODEL` accordingly.

**X100 identity and timing**

```sh
bash run-q4-tiled-pair.sh all "$MODEL" out-x100-tiled "$CPU"
```

Both binaries force repacking to `q4_0_64x1`, with FP16 weight scales and
int16 partial sums. Identity checks two repeats of all prompt and eight decode
logit rows at ubatch 128 and 1 and compares tokens and logits byte for byte.
Any mismatch stops the run. A separate verbose run confirms the timing binaries
also select the tiled path. Then the runner measures 12 alternating AB/BA pairs
of single-thread tg64, with depth zero and flash attention off.

**X60 identity**

```sh
bash run-q4-tiled-pair.sh identity "$MODEL" out-x60-tiled "$CPU"
```

Keep the output directories, including `commands.sh`, `identity.sha256`,
individual samples and stderr, `info.txt`, and `paired.csv` for X100. The
reported change is candidate latency relative to the tiled baseline, so a
negative value is faster.

The candidate does both integer sums before the two ordered FP updates.
GCC 14.2 interleaves the paired integer loop without vector spill/reload
instructions in that loop. It leaves the paired nibble loop rolled and
fully unrolls the baseline nibble loop. The A/B result measures the net
effect of those generated kernels.
