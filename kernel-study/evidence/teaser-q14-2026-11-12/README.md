# Frozen data for the teaser figure (paper Fig. 1) and the ten-prompt text divergence (Sec. V-A)

Run q14 (2026-11-12): ten llama.cpp documentation prompts, Qwen2.5-0.5B Q8_0, QEMU 8.2.2 user mode, FA off, 4 threads,
64 greedy tokens. Cells: upstream (mode0, GGML_RVV_DET=0) at VLEN 128/256/512/1024 and the contract (modeforce, DET=1)
at VLEN 128/1024. One static binary per build.

Per prompt folder: summary.txt (per-cell logit sha256, as recorded by the run), info.txt (model/prompt/binary hashes),
prompt.txt, and per cell tokens.txt (prompt and generated token ids). The ~97 MB logits.f32 files are not included.

Regenerate paper/data/teaser.csv (byte-identical):

    python3 -I kernel-study/determinism/teaser_data.py /tmp/teaser.csv kernel-study/evidence/teaser-q14-2026-11-12/20261112T*-pr-*
