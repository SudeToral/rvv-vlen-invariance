#!/usr/bin/env bash
# Build the kcount QEMU plugin (host) and the count driver (riscv64) against a pinned llama.cpp
# build. Run inside the Lima VM. Needs the plugin-enabled QEMU built from Ubuntu's source
# package (see README.md).
#
# usage: insn-count/build.sh LLAMA_BUILD   (rv64-default, rv64-nozvfh or rv64-clang, under ~/build;
#        rv64-clang = llama.cpp, kernel and driver built with clang 19, cross/riscv64-clang19.cmake)
# Output: ~/build/kcount/{libkcount.so, libcsim.so, csim-check}, ~/build/kcount/driver-<LLAMA_BUILD>
# (+ build-info). If QEMU 10.1.2 is built (README.md, R2), also ~/build/kcount/libkdp.so.
set -euo pipefail

variant=$1
here=$(cd "$(dirname "$0")" && pwd)
src=$here/../workspace/llama-upstream
lib=~/build/$variant
qemu_src=~/src/qemu-plugins/qemu-8.2.2+ds
qemu10_src=~/src/qemu-new/qemu-10.1.2
out=~/build/kcount
mkdir -p "$out"

# plugin: host (aarch64) shared object
gcc -O2 -fPIC -shared -Wall -Wextra -Werror -I"$qemu_src/include/qemu" $(pkg-config --cflags glib-2.0) \
  "$here/kcount.c" -o "$out/libkcount.so"
gcc -O2 -fPIC -shared -Wall -Wextra -Werror -I"$qemu_src/include/qemu" $(pkg-config --cflags glib-2.0) \
  "$here/csim.c" -o "$out/libcsim.so"
# shared-cache replay of per-thread traces (host program, 2026-11-06)
gcc -O2 -Wall -Wextra -Werror "$here/mtsim.c" -o "$out/mtsim"
# kdp needs the register API (QEMU >= 9.0)
if [ -x "$qemu10_src/build/qemu-riscv64" ]; then
  gcc -O2 -fPIC -shared -Wall -Wextra -Werror -I"$qemu10_src/include/qemu" $(pkg-config --cflags glib-2.0) \
    "$here/kdp.c" -o "$out/libkdp.so"
fi

cc=riscv64-linux-gnu-gcc-14
cxx=riscv64-linux-gnu-g++-14
omp=-fopenmp
if [ "$variant" = rv64-clang ]; then
  # GNU as for llama.cpp's inline asm (see the toolchain file); no riscv64 libomp
  cc="clang-19 --target=riscv64-linux-gnu -fno-integrated-as"
  cxx="clang++-19 --target=riscv64-linux-gnu -fuse-ld=lld"
  omp=
fi
inc=(-I"$src/ggml/include" -I"$src/ggml/src" -I"$here/../vla-kernel")
warn=(-Wall -Wextra -Werror)
# kernel object exactly as in vla-kernel/build.sh
$cc -O2 -g -march=rv64gcv -mabi=lp64d "${warn[@]}" "${inc[@]}" -c "$here/../vla-kernel/vla_q8.c" -o "$out/vla_q8-$variant.o"
# csim validation program: GCC only (the clang variant must not replace it)
[ "$variant" = rv64-clang ] || $cc -O2 -march=rv64gcv -mabi=lp64d "${warn[@]}" "$here/csim-check.c" -o "$out/csim-check"
$cc -O2 -g -march=rv64gcv_zfh -mabi=lp64d "${warn[@]}" "${inc[@]}" -c "$here/driver.c" -o "$out/driver-$variant.o"
$cxx -o "$out/driver-$variant" "$out/driver-$variant.o" "$out/vla_q8-$variant.o" \
  "$lib/ggml/src/libggml-cpu.a" "$lib/ggml/src/libggml-base.a" $omp -lm -lpthread

{
  echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "llama_build: $variant ($(sha256sum "$lib/ggml/src/libggml-cpu.a" | cut -d' ' -f1) libggml-cpu.a)"
  echo "source: $(git -C "$src" rev-parse HEAD)"
  echo "compiler: $($cc --version | head -1)"
  echo "qemu: $("$qemu_src/build/qemu-riscv64" --version | head -1) (Ubuntu source 8.2.2+ds-0ubuntu1.18, --enable-plugins)"
  echo "driver_sha256: $(sha256sum "$out/driver-$variant" | cut -d' ' -f1)"
  echo "vla_q8_o_sha256: $(sha256sum "$out/vla_q8-$variant.o" | cut -d' ' -f1)"
  echo "libkcount_sha256: $(sha256sum "$out/libkcount.so" | cut -d' ' -f1)"
  echo "libcsim_sha256: $(sha256sum "$out/libcsim.so" | cut -d' ' -f1)"
  if [ -f "$out/libkdp.so" ]; then
    echo "qemu_kdp: $("$qemu10_src/build/qemu-riscv64" --version | head -1) (download.qemu.org tarball, signature checked, --enable-plugins)"
    echo "libkdp_sha256: $(sha256sum "$out/libkdp.so" | cut -d' ' -f1)"
  fi
} > "$out/build-info-$variant.txt"
cat "$out/build-info-$variant.txt"
