#!/bin/bash
# 2026-11-21: identity for Qwen Q4_0 and Llama-3.2-1B Q8_0 on silicon (+ timing on X100 if TIMING=1).
# Submit from ~/hw-bundle:  sbatch -p bananaf3 models2.sbatch x60   |   sbatch -p fireflyk3 --export=ALL,TIMING=1 models2.sbatch x100
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH --time=05:00:00
#SBATCH -o models2-%j.out
cd ~/hw-bundle
C="force:128:4:1:0 force:1:4:1:0 force:128:4:1:1 0:128:4:0:0"
MODEL=$PWD/qwen2.5-0.5b-instruct-q4_0.gguf CELLS="$C" ./run-native.sh "${1:-run}-q4"
MODEL=$PWD/Llama-3.2-1B-Instruct-Q8_0.gguf CELLS="$C" ./run-native.sh "${1:-run}-llama"
if [ "${TIMING:-0}" = 1 ]; then
  MODEL=$PWD/qwen2.5-0.5b-instruct-q4_0.gguf THREADS=1,4 ./bench-native.sh "${1:-run}-q4"
  MODEL=$PWD/Llama-3.2-1B-Instruct-Q8_0.gguf THREADS=1,4 ./bench-native.sh "${1:-run}-llama"
fi
