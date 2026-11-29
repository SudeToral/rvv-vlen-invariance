#!/usr/bin/env bash
# Runs inside the Lima VM: stock QEMU VLEN 1024 upstream refs for the 3 models (pre-registered in JOURNAL 2026-11-24).
cd /Users/sudetoral/Projects/riscv-study/kernel-study
free -m | head -2
common="QEMU=/usr/bin/qemu-riscv64 BUILD=$HOME/build/vla-int-abl N_GEN=8 PROMPT_SRC=$PWD/workspace/hw-bundle/prompt.txt PROMPT_BYTES=500 FORK=$PWD/workspace/llama-vla-seqk"
env $common TAG=stock-vlen1024-upstream CELLS="1024:1:0:128:1:0:0 1024:1:0:128:4:0:0" conformance/run-model-fz.sh workspace/models/qwen2.5-0.5b-instruct/qwen2.5-0.5b-instruct-q8_0.gguf
env $common TAG=stock-vlen1024-upstream-q4 CELLS="1024:1:0:128:4:0:0" conformance/run-model-fz.sh workspace/models/qwen2.5-0.5b-instruct/qwen2.5-0.5b-instruct-q4_0.gguf
env $common TAG=stock-vlen1024-upstream-llama CELLS="1024:1:0:128:4:0:0" conformance/run-model-fz.sh workspace/models/llama-3.2-1b-instruct/Llama-3.2-1B-Instruct-Q8_0.gguf
echo ALL-DONE
