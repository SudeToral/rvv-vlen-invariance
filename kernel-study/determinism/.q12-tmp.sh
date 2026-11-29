#!/usr/bin/env bash
# Same-build prefill reference (2026-11-12): DET0 and DET1 at 505 / 2015 tok, N_GEN 8, FA 0/1 on ~/build/vla-int-abl,
# so the SEQK-only prefill cells of q11 compare within one build; temporary
set -u
until grep -q ALL-DONE /tmp/q11.log; do sleep 60; done
cd /Users/sudetoral/Projects/riscv-study/kernel-study
src=$PWD/workspace/llama-vla-seqk b=~/build/vla-int-abl
m=workspace/models/qwen2.5-0.5b-instruct/qwen2.5-0.5b-instruct-q8_0.gguf
export BUILD=$b FORK=$src PROMPT_SRC=$PWD/workspace/llama-upstream/docs/build.md N_CTX=4096 LOGITS=last
for fa in 0 1; do
  N_GEN=8 FA=$fa PROMPT_BYTES=1780 PAR=2 TAG=abl-pre505-fa$fa CELLS="1024:force:0 1024:force:1" determinism/.cost-seqk-tmp.sh $m
  N_GEN=8 FA=$fa PROMPT_BYTES=7620 PAR=2 TAG=abl-pre2015-fa$fa CELLS="1024:force:0 1024:force:1" determinism/.cost-seqk-tmp.sh $m
done
echo ALL-DONE
