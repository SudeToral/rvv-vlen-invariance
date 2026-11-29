#!/usr/bin/env bash
# Mutation test (E3): do upstream tests notice wrong results from RISC-V matmul kernels?
# Run inside the Lima VM from anywhere. Never touches workspace/llama-upstream: each variant
# gets its own `git archive` copy on the VM disk, with a patch applied by mutate().
#
# usage: mutation-test/run-mutation.sh VARIANT QEMU_CPU [CTEST_ARGS...]
#   VARIANT: none | repack (negate output of Q4_0/Q8_0 16x1 gemm+gemv) | vecdot (negate
#            output of ggml_vec_dot_q4_0_q8_0)
# Writes results/mutation/<UTC>-<VARIANT>/.
set -euo pipefail

variant=$1; cpu=$2; shift 2
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/.." && pwd)
upstream=$root/workspace/llama-upstream
src=~/src/mutant-$variant
build=~/build/mutant-$variant
out=$root/results/mutation/$(date -u +%Y%m%dT%H%M%SZ)-$variant
mkdir -p "$out" ~/src ~/build

rm -rf "$src"; mkdir -p "$src"
git -C "$upstream" archive HEAD | tar -x -C "$src"

repack=ggml/src/ggml-cpu/arch/riscv/repack.cpp
quants=ggml/src/ggml-cpu/arch/riscv/quants.c

# negate the stored vector in every __riscv_vse32_v_f32m2 store inside function $2 of file $1
negate_stores() {
  python3 - "$src/$1" "$2" <<'EOF'
import re, sys
path, fn = sys.argv[1], sys.argv[2]
lines = open(path).read().split('\n')
start = next(i for i, l in enumerate(lines) if l.startswith(f'void {fn}('))
end = next(i for i in range(start, len(lines)) if lines[i] == '}')
n = 0
for i in range(start, end):
    new = re.sub(r'(__riscv_vse32_v_f32m2\([^,]+,\s*)(\w+)(,\s*16\);)',
                 r'\1__riscv_vfneg_v_f32m2(\2, 16)\3', lines[i])
    n += new != lines[i]
    lines[i] = new
assert n > 0, f'no store mutated in {fn}'
open(path, 'w').write('\n'.join(lines))
print(f'{fn}: {n} stores negated')
EOF
}

case $variant in
  none) ;;
  repack)
    for fn in ggml_gemv_q4_0_16x1_q8_0 ggml_gemm_q4_0_16x1_q8_0 \
              ggml_gemv_q8_0_16x1_q8_0 ggml_gemm_q8_0_16x1_q8_0; do
      negate_stores "$repack" "$fn"
    done ;;
  vecdot)
    python3 - "$src/$quants" <<'EOF'
import sys
path = sys.argv[1]
lines = open(path).read().split('\n')
start = next(i for i, l in enumerate(lines) if l.startswith('void ggml_vec_dot_q4_0_q8_0('))
i = next(i for i in range(start, len(lines)) if lines[i].strip() == '*s = sumf;')
lines[i] = lines[i].replace('*s = sumf;', '*s = -sumf;')
open(path, 'w').write('\n'.join(lines))
print('ggml_vec_dot_q4_0_q8_0: RVV result negated')
EOF
    ;;
  *) echo "unknown variant $variant" >&2; exit 2 ;;
esac

diff -u "$upstream/$repack" "$src/$repack" > "$out/repack.diff" || true
diff -u "$upstream/$quants" "$src/$quants" > "$out/quants.diff" || true

# same configuration as ~/build/rv64-default
cmake -S "$src" -B "$build" -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$root/cross/riscv64-gcc14.cmake" \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo -DBUILD_SHARED_LIBS=OFF \
  -DLLAMA_CURL=OFF -DGGML_CCACHE=OFF > "$out/configure.log" 2>&1
# parallel links can exhaust the 6 GB VM (ld killed); finish the remaining targets one at a time
cmake --build "$build" -j6 > "$out/build.log" 2>&1 || cmake --build "$build" -j1 >> "$out/build.log" 2>&1

{
  echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "variant: $variant"
  echo "qemu_cpu: $cpu"
  echo "qemu: $(qemu-riscv64 --version | head -1)"
  echo "source: $(git -C "$upstream" rev-parse HEAD) + $variant patch"
  echo "ctest_args: -L main $*"
} > "$out/environment.txt"

# binfmt runs the riscv64 test binaries through qemu-riscv64, which reads these variables
export QEMU_CPU=$cpu QEMU_LD_PREFIX=/usr/riscv64-linux-gnu
(cd "$build" && ctest -L main --timeout 3600 -V "$@") > "$out/ctest.log" 2>&1 || true
tail -n 15 "$out/ctest.log"
echo "results: $out"
