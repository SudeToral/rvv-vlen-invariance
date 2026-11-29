#!/usr/bin/env bash
# RAVE (BSC QEMU tracing plugin, arXiv 2409.13639) profile of the matmul region (2026-11-07): the tool named in the
# HiPEAC Option C brief, used as an independent view next to our kcount/kdp plugins. Run in the VM after building RAVE
# in ~/src/rave (patched QEMU stable-10.0 + librave.so with the system libdw; see JOURNAL 2026-11-07).
# Builds driver-rave = insn-count/driver.c with -DDRIVER_RAVE (one RAVE region around the matmul; the counted drivers
# are unchanged), then runs single-thread cases. Writes results/rave/<UTC>/.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
B=~/build/kcount
src=$here/../workspace/llama-upstream
out=$here/../results/rave/$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$out"
cc=riscv64-linux-gnu-gcc-14
$cc -O2 -g -march=rv64gcv_zfh -mabi=lp64d -Wall -Wextra -Werror -DDRIVER_RAVE -I"$src/ggml/include" -I"$src/ggml/src" \
  -I"$here/../vla-kernel" -c "$here/../insn-count/driver.c" -o "$B/driver-rave.o"
riscv64-linux-gnu-g++-14 -o "$B/driver-rave" "$B/driver-rave.o" "$B/vla_q8-rv64-default.o" \
  ~/build/rv64-default/ggml/src/libggml-cpu.a ~/build/rv64-default/ggml/src/libggml-base.a -fopenmp -lm -lpthread
R=~/src/rave/build/qemu-rave/RVV-1_0/bin/rave
{
  echo "rave: $(git -C ~/src/rave rev-parse HEAD) (repo.hca.bsc.es/gitlab/pvizcaino/rave), librave.so sha256 $(sha256sum ~/src/rave/build/qemu-rave/RVV-1_0/lib/librave.so | cut -d' ' -f1)"
  echo "qemu: $(~/src/rave/build/qemu-rave/RVV-1_0/qemu/bin/qemu-riscv64 --version | head -1) (RAVE patches)"
  echo "driver-rave sha256: $(sha256sum "$B/driver-rave" | cut -d' ' -f1); vla_q8 object = kcount build"
} > "$out/info.txt"
run() {  # tag VLEN extensions driver-args...
  local tag=$1 vlen=$2 ext=$3; shift 3
  (cd "$out" && RAVE_SYSROOT=/usr/riscv64-linux-gnu RAVE_VLEN=$vlen RAVE_CUSTOM_EXTENSIONS=$ext RAVE_PLAIN_TEXT=1 \
     RAVE_REPORT_NAME=$tag.report RAVE_CSV_NAME=$tag.csv "$R" "$B/driver-rave" "$@" > "$tag.log" 2>&1)
  echo "$tag done"
}
for vlen in 128 256 1024; do
  for kn in vlaw vecdot; do
    run "$kn-v$vlen-896-896-128" $vlen zfh=true $kn 896 896 128 0x19b4a73d 1 32 128
    run "$kn-v$vlen-896-896-1" $vlen zfh=true $kn 896 896 1 0x19b4a73d 1 32 128
  done
done
run "x16-v256-896-896-128" 256 zfh=true,zvfh=true x16 896 896 128 0x19b4a73d 1 32 128
run "x16-v256-896-896-1" 256 zfh=true,zvfh=true x16 896 896 1 0x19b4a73d 1 32 128
echo "results: $out"
