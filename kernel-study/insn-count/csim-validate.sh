#!/usr/bin/env bash
# Validates the csim plugin: known-answer streaming tests (csim-check) and a cross-check of the
# kernel-attributed L1 misses against QEMU's contrib/plugins/cache.c. Run in the VM after build.sh.
set -euo pipefail
export QEMU_LD_PREFIX=/usr/riscv64-linux-gnu
q=~/src/qemu-plugins/qemu-8.2.2+ds; Q=$q/build/qemu-riscv64; o=~/build/kcount
gcc -O2 -fPIC -shared -I"$q/include/qemu" $(pkg-config --cflags glib-2.0) "$q/contrib/plugins/cache.c" \
  -o "$o/libcache-contrib.so" $(pkg-config --libs glib-2.0)
P="$o/libcsim.so,sym=stream_load,sym=stream_store"
echo "# known answers: L1 4 KiB 4-way, L2 64 KiB 8-way, buffer warmed by memset"
echo "# expected l1/l2 miss lines: load 2 10 -> 0/0; load 32 10 -> 5120/0; load 256 4 -> 16384/16384; store 256 2 -> 8192/8192"
for m in virt hash; do
  for a in "load 2 10" "load 32 10" "load 256 4" "store 256 2"; do
    echo "map=$m $a: $($Q -cpu rv64,v=true,vlen=256 -plugin $P,cache=t:4:4:64:8,map=$m -d plugin "$o/csim-check" $a 2>&1 | grep -E '^csim' | tr '\n' ' ')"
  done
done
echo "# cross-check vs contrib cache.c (same config, map=virt): stream_* L1 misses must be equal"
for a in "load 32 40" "load 256 20" "store 256 20"; do
  c=$($Q -cpu rv64,v=true,vlen=256 -plugin "$o/libcache-contrib.so,dcachesize=4096,dassoc=4,dblksize=64,l2cachesize=65536,l2assoc=8,l2blksize=64,evict=lru,cores=1,l2=on,limit=3" -d plugin "$o/csim-check" $a 2>&1 | grep -E '\(stream_' | head -1 | awk '{print $3}' | tr -d ,)
  s=$($Q -cpu rv64,v=true,vlen=256 -plugin $P,cache=t:4:4:64:8,map=virt -d plugin "$o/csim-check" $a 2>&1 | grep 'cache=t' | sed 's/.*l1_miss_lines=\([0-9]*\).*/\1/')
  echo "$a: cache.c=$c csim=$s $([ "$c" = "$s" ] && echo MATCH || echo DIFFER)"
done
