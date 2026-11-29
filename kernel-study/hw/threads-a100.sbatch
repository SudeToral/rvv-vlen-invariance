#!/bin/bash
# 2026-11-24: where do the worker threads of a t4 run under run_on_ai.sh execute? (review gap 2)
# Submit from ~/hw-bundle:  sbatch -p fireflyk3 threads-a100.sbatch
# Part 1: a 4-pthread probe that prints, per thread, the CPU it runs on and the VLEN it sees.
# Part 2: real t4 logit-dump cells under the wrapper; every 0.2 s, the CPU (field 39) and Cpus_allowed_list of every thread.
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH --time=01:00:00
#SBATCH -o threads-a100-%j.out
set -u
cd ~/hw-bundle
O=out/threads-a100-$(date -u +%Y%m%dT%H%M%SZ)-$(hostname -s); mkdir -p "$O"
cat > "$O/tprobe.c" <<'C'
#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
static void *w(void *a){ long id=(long)a; unsigned long v; volatile double x=0;
  for(int r=0;r<5;r++){ for(long i=0;i<20000000;i++) x+=i;   /* spin so the scheduler can place/migrate us */
    __asm__ volatile("csrr %0, vlenb":"=r"(v)); printf("thread %ld round %d cpu %d vlen %lu\n",id,r,sched_getcpu(),v*8); fflush(stdout);}
  return 0; }
int main(){ pthread_t t[4]; for(long i=0;i<4;i++) pthread_create(&t[i],0,w,(void*)i); for(int i=0;i<4;i++) pthread_join(t[i],0); return 0; }
C
gcc -march=rv64gcv -O1 -pthread "$O/tprobe.c" -o "$O/tprobe"
{ echo "--- tprobe without wrapper"; "$O/tprobe"; echo "--- tprobe with run_on_ai.sh"; ./run_on_ai.sh "$O/tprobe"; } > "$O/tprobe.txt" 2>&1
watch_threads() {  # pid outfile
  while kill -0 "$1" 2>/dev/null; do
    for t in /proc/"$1"/task/*; do
      [ -r "$t/stat" ] || continue
      echo "$(date +%s.%N) tid ${t##*/} cpu $(awk '{print $39}' "$t/stat" 2>/dev/null) allowed $(grep Cpus_allowed_list "$t/status" 2>/dev/null | cut -f2)"
    done
    sleep 0.2
  done > "$2"
}
for cell in "force 1" "0 0"; do   # contract t4 and upstream t4 (Qwen Q8, ub128, FA0)
  set -- $cell; mode=$1; det=$2; name=mode$mode-ub128-t4-det$det-fa0
  mkdir -p "$O/$name"
  ./run_on_ai.sh env GGML_VLA_Q8=$mode GGML_RVV_DET=$det FA=0 HASH=0 ./logit-dump ./qwen2.5-0.5b-instruct-q8_0.gguf ./prompt.txt "$O/$name" 128 4 8 > "$O/$name/log" 2>&1 &
  pid=$!
  watch_threads "$pid" "$O/$name/threads.txt"
  wait "$pid"
  echo "$name: logits sha256 $(sha256sum "$O/$name/logits.f32" | cut -c1-16)" | tee -a "$O/summary.txt"
done
# Summary: distinct CPUs per thread over the whole run (A100 = CPUs 8-15)
for f in "$O"/*/threads.txt; do echo "== $f"; awk '{print $5}' "$f" | sort -n | uniq -c; done | tee -a "$O/summary.txt"
grep -c . "$O/tprobe.txt"; cat "$O/tprobe.txt" | tee -a "$O/summary.txt" | tail -25
