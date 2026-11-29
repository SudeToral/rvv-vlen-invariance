#!/usr/bin/env bash
# W1b flash-attention cost sweep queue (2026-11-10), inside the VM; waits for .q5-tmp.sh; temporary
set -u
until grep -q ALL-DONE /tmp/q5.log; do sleep 60; done
cd /Users/sudetoral/Projects/riscv-study/kernel-study
# cost.sh is not running any more: make FA selectable (default 0, unchanged)
sed -i 's/ FA=0 HASH=0 / FA=${FA:-0} HASH=0 /; s/t 1; N_CTX=/t 1; FA=${FA:-0}; N_CTX=/' determinism/cost.sh
grep -q 'FA=${FA:-0} HASH' determinism/cost.sh || { echo "sed failed"; exit 1; }
m=workspace/models/qwen2.5-0.5b-instruct/qwen2.5-0.5b-instruct-q8_0.gguf
export PROMPT_SRC=$PWD/workspace/llama-upstream/docs/build.md N_CTX=4096 LOGITS=last FA=1 N_GEN=8
PROMPT_BYTES=1780 PAR=2 TAG=w1fa-ctx505 CELLS="1024:force:0 1024:force:1" determinism/cost.sh $m
PROMPT_BYTES=7620 PAR=2 TAG=w1fa-ctx2015 CELLS="1024:force:0 1024:force:1" determinism/cost.sh $m
PROMPT_BYTES=15950 PAR=4 TAG=w1fa-ctx4042 CELLS="1024:force:0 1024:force:1 128:force:0 128:force:1" determinism/cost.sh $m
echo ALL-DONE
