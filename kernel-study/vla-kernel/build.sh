#!/usr/bin/env bash
# Build the vla_q8 harness against a pinned llama.cpp build. Run inside the Lima VM.
#
# usage: vla-kernel/build.sh LLAMA_BUILD   (rv64-default, rv64-nozvfh or rv64-clang, under ~/build)
#        VLA_SCRATCH=1: kernel built as in the llama.cpp integration (-DVLA_SCRATCH_TLS), output vla-<build>-scratch
#        VLA_KFLAGS="-D..." VLA_TAG=name: extra kernel flags (negative controls), output vla-<build>-<name>
# Output: ~/build/vla-<LLAMA_BUILD>/harness (+ build-info.txt, kernel disassembly).
set -euo pipefail

variant=$1
here=$(cd "$(dirname "$0")" && pwd)
src=$here/../workspace/llama-upstream
lib=~/build/$variant
out=~/build/vla-$variant${VLA_SCRATCH:+-scratch}${VLA_TAG:+-$VLA_TAG}
mkdir -p "$out"

cc=riscv64-linux-gnu-gcc-14
cxx=riscv64-linux-gnu-g++-14
omp=-fopenmp
if [ "$variant" = rv64-clang ]; then
  cc="clang-19 --target=riscv64-linux-gnu -fno-integrated-as"
  cxx="clang++-19 --target=riscv64-linux-gnu -fuse-ld=lld"
  omp=
fi
inc=(-I"$src/ggml/include" -I"$src/ggml/src")
warn=(-Wall -Wextra -Werror -Wno-unused-function)

case $variant in
  rv64-default|rv64-clang|rv64-pr20723) defs=(-DBASE_ZVFH) ;;  # rv64-pr20723: llama.cpp PR #20723 (Zvfh), 2026-11-09
  rv64-nozvfh)  defs=() ;;
  *) echo "unknown llama.cpp build $variant" >&2; exit 2 ;;
esac

# the kernel itself: plain RVV 1.0, no Zfh/Zvfh (vla_q8.c refuses to compile otherwise)
kflags=(-O2 -g -march=rv64gcv -mabi=lp64d)
[ -n "${VLA_SCRATCH:-}" ] && kflags+=(-DVLA_SCRATCH_TLS)
[ -n "${VLA_KFLAGS:-}" ] && kflags+=($VLA_KFLAGS)
$cc "${kflags[@]}" "${warn[@]}" "${inc[@]}" -c "$here/vla_q8.c" -o "$out/vla_q8.o"
# harness: scalar Zfh is fine here, it is not the code under test
hflags=(-O2 -g -march=rv64gcv_zfh -mabi=lp64d)
$cc "${hflags[@]}" "${warn[@]}" "${inc[@]}" "${defs[@]}" -I"$here" -c "$here/harness.c" -o "$out/harness.o"
$cxx -o "$out/harness" "$out/harness.o" "$out/vla_q8.o" \
  "$lib/ggml/src/libggml-cpu.a" "$lib/ggml/src/libggml-base.a" $omp -lm -lpthread

riscv64-linux-gnu-objdump -d --no-show-raw-insn "$out/vla_q8.o" > "$out/vla_q8.dis"
# raw Zvqdotq words: vtype e32 + slice LMUL on every path (review M4, 2026-11-08); fails the build otherwise
python3 -I "$here/check-vqdot.py" "$out/vla_q8.dis" > "$out/check-vqdot.txt" || { cat "$out/check-vqdot.txt" >&2; exit 1; }
{
  echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "llama_build: $variant ($(sha256sum "$lib/ggml/src/libggml-cpu.a" | cut -d' ' -f1) libggml-cpu.a)"
  echo "source: $(git -C "$src" rev-parse HEAD) (headers); library source: $(grep -E "^CMAKE_HOME_DIRECTORY" "$lib/CMakeCache.txt" | cut -d= -f2)"
  echo "compiler: $($cc --version | head -1)"
  echo "kernel_flags: ${kflags[*]}"
  echo "harness_flags: ${hflags[*]} ${defs[*]:-}"
  echo "harness_sha256: $(sha256sum "$out/harness" | cut -d' ' -f1)"
  echo "vla_q8_o_sha256: $(sha256sum "$out/vla_q8.o" | cut -d' ' -f1)"
  echo "check_vqdot: $(tail -1 "$out/check-vqdot.txt")"
} > "$out/build-info.txt"
cat "$out/build-info.txt"
