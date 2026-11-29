#!/usr/bin/env bash
cd /Users/sudetoral/Projects/riscv-study/kernel-study
until grep -q '^results:' /tmp/g2b.log 2>/dev/null; do sleep 30; done
M=workspace/models/qwen2.5-0.5b-instruct/qwen2.5-0.5b-instruct-q8_0.gguf
N_GEN=8 PAR=2 TAG=base-a CELLS="128:1:0:1:4:0:0 128:1:0:128:1:0:0" determinism/run.sh $M
N_GEN=8 PAR=2 FA=1 TAG=base-b CELLS="128:1:0:128:4:0:0 128:1:0:1:4:0:0" determinism/run.sh $M
