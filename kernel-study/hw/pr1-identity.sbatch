#!/bin/bash
# 2026-11-25: contract identity of PR #1 (two-block Q4_0 decode GEMV) on X100. Golden build configuration
# (vla-int-abl) + only PR #1's vla_kern.inc: logit-dump sha256 bca18776... in ~/hw-bundle/pr1/.
# Baseline = the golden binary bad9a33d already in ~/hw-bundle/. Expected for BOTH (hw/expected.txt; JOURNAL 2026-11-25):
#   force-ub128-t4-det1-fa0 debace8829e781b6 | force-ub1-t4-det1-fa0 debace8829e781b6
#   force-ub128-t4-det1-fa1 667cce30ffbeb2bb | force-ub128-t1-det1-fa0 debace8829e781b6
# Submit from ~/hw-bundle:  sbatch -p fireflyk3 pr1-identity.sbatch
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH --time=01:00:00
#SBATCH -o pr1-identity-%j.out
cd ~/hw-bundle
C="force:128:4:1:0 force:1:4:1:0 force:128:4:1:1 force:128:1:1:0"
M=$PWD/qwen2.5-0.5b-instruct-q4_0.gguf
MODEL=$M CELLS="$C" ./run-native.sh pr1-base
MODEL=$M CELLS="$C" ./pr1/run-native.sh pr1-cand-r1
MODEL=$M CELLS="$C" ./pr1/run-native.sh pr1-cand-r2
grep -h "logits sha256" out/*-pr1-*/summary.txt
