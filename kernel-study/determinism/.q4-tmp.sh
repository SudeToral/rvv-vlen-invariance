#!/usr/bin/env bash
# M2 queue (2026-11-10): waits for q3, then Qwen Q4_0, then Llama-3.2-1B Q8_0 (after its download)
cd /Users/sudetoral/Projects/riscv-study/kernel-study
until [ "$(grep -c '^results:' /tmp/q3.log 2>/dev/null)" = 2 ]; do sleep 30; done
C="128:1:0:128:4:0:0 256:1:0:128:4:0:0 1024:1:0:128:4:0:0 128:1:force:128:4:0:1 1024:1:force:128:4:0:1 128:1:force:1:4:0:1 128:1:0:128:4:0:1 256:1:0:128:4:0:1"
N_GEN=8 PAR=2 TAG=m2-qwen-q4_0 CELLS="$C" determinism/run.sh workspace/models/qwen2.5-0.5b-instruct/qwen2.5-0.5b-instruct-q4_0.gguf
L=workspace/models/llama-3.2-1b-instruct/Llama-3.2-1B-Instruct-Q8_0.gguf
until [ -f $L.done ]; do sleep 30; done
N_GEN=8 PAR=2 TAG=m2-llama-q8_0 CELLS="$C" determinism/run.sh $L
