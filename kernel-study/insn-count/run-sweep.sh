#!/usr/bin/env bash
# Blocking sweep for the blocked gemm (2026-11-06): forced token block VLA_TY (4-token groups) and
# k-chunk VLA_KB (blocks) on the dev shapes, 4 threads, shared caches (same pipeline as run-mt.sh).
# Finds how low the tile's memory traffic can go (oracle of ours) before a rule is designed.
# Dev shapes only (Qwen2.5-0.5B); the rule is then checked on held-out shapes. Run in the VM.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=$here/../results/sweep/$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$out/raw"
export QEMU_LD_PREFIX=/usr/riscv64-linux-gnu
Q=~/src/qemu-plugins/qemu-8.2.2+ds/build/qemu-riscv64
B=~/build/kcount
cp $B/build-info-rv64-default.txt "$out/"
cpu="rv64,v=true,vlen=256,zfh=true,x-zvfh=true"
syms="sym=vla_gemm_q8_0_q8_0_blocked,sym=vla_slices_m4,sym=vla_gemv_q8_0_q8_0_blocked,sym=ggml_vec_dot_q8_0_q8_0,sym=vecdot_store"
hs=${HK1:-k1c:32:4:512:8@1,k1c16:32:4:512:16@1,k1c512:32:4:512:512@1}
F=/tmp/swfifo; rm -rf $F; mkdir -p $F

case1() {  # tag "ENV=.. ..." driver-args...
  local tag=$1 envs=$2 t
  shift 2
  rm -f $F/t* $F/r*
  env $envs DRIVER_RANGES=$F/r.txt DRIVER_RANGES_ONLY=1 $Q -cpu $cpu $B/driver-rv64-default "$@" > /dev/null 2>&1
  for t in 0 1 2 3; do mkfifo $F/t$t; done
  for t in 0 1 2 3; do
    env $envs DRIVER_THREAD=$t DRIVER_RANGES=$F/r$t.txt $Q -cpu $cpu \
      -plugin $B/libcsim.so,$syms,cache=x:4:1:8:1,trace=$F/t$t -d plugin $B/driver-rv64-default "$@" \
      2>&1 | grep -E '^driver' > "$out/raw/$tag.t$t" &
  done
  $B/mtsim $F/r.txt 64 "$hs" $F/t0 $F/t1 $F/t2 $F/t3 > "$out/raw/$tag.mt"
  wait
  for t in 0 1 2 3; do cmp -s $F/r.txt $F/r$t.txt || echo "$tag: ranges differ" | tee "$out/raw/$tag.INVALID"; done
  echo "$tag done"
}

# "rows k tokens | ty list | kb list"
cells=(
  "4864 896 512|8 16 32 64 128|3 7 14 28"
  "896 4864 512|8 16 32 64 128|3 8 19 38 76 152"
  "896 4864 128|4 8 16 32|3 8 19 38 76 152"
)
for cell in "${cells[@]}"; do
  IFS='|' read -r shape tys kbs <<< "$cell"
  set -- $shape
  for ty in $tys; do
    for kb in $kbs; do
      case1 "vlas-ty$ty-kb$kb-$1-$2-$3" "VLA_TY=$ty VLA_KB=$kb" vlar $1 $2 $3 0x19b4a73d 4 32 128
    done
  done
done
rm -rf $F
echo "results: $out"
