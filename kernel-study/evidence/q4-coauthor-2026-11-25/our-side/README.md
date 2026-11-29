# Contract-side checks for the Q4_0 two-block-schedule experiments (2026-11-25)
- `qemu-pr1-contract/`: PR #1 (f3eab45 vla_kern.inc) built in the golden vla-int-abl configuration (scripts/build-abl-pr1.sh;
  logit-dump sha256 bca18776...), QEMU 8.2.2, Qwen2.5-0.5B Q4_0, DET=1: FA0 debace8829e781b6 at VLEN 128/256/512/1024
  (+ ub1, t1 at 256), FA1 667cce30ffbeb2bb at 4 VLENs (+ ub1). 11/11. Logits not committed; LOGITS-SHA256SUMS per run.
- `x100-pr1-identity-339113/`: X100 job 339113 (kernel-study/hw/pr1-identity.sbatch): baseline bad9a33d + candidate
  bca18776 x2, 12/12 cells equal to the golden hashes; summary.txt; logits rehashed on the Mac (LOGITS-SHA256SUMS).
- `qemu-rowdot-vlen/`: upstream Zvfh-off baseline vs the select-once row-dot patch (scripts/rowdot-qemu.sh), QEMU VLEN
  128-1024: all 8 cells 277aa1b001f44cab, equal to the X60/X100 silicon file.
- Board-run data: ../raw (first runs) and ../followup (ablation, A2, recovered 338903 files). Narrative: JOURNAL 2026-11-25.
