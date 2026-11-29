#!/usr/bin/env bash
# Self-test of the fuzz QEMU v2 (run inside the VM): builds fuzz-selftest2.c and checks the C-1 properties.
# usage: conformance/fuzz-selftest.sh   -> results/conformance/<UTC>-fuzz-selftest/{*.txt,summary.txt}; exit 1 on a failed check
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=$here/../results/conformance/$(date -u +%Y%m%dT%H%M%SZ)-fuzz-selftest
mkdir -p "$out"
QF=~/src/qemu-fuzz/build/qemu-riscv64
QV1=~/src/qemu-fuzz/build/qemu-riscv64-v1
QS=~/src/qemu-plugins/qemu-8.2.2+ds/build/qemu-riscv64
riscv64-linux-gnu-gcc-14 -O2 -march=rv64gcv -mabi=lp64d -static "$here/fuzz-selftest2.c" -o "$out/fuzz-selftest2"
{
  echo "qemu-fuzz v2 sha256: $(sha256sum $QF | cut -d' ' -f1)"
  echo "qemu-fuzz v1 sha256: $(sha256sum $QV1 | cut -d' ' -f1)"
  echo "patch sha256: $(sha256sum "$here/../determinism/qemu-fuzz-patch-v2.py" | cut -d' ' -f1)"
} > "$out/info.txt"
run() { # name qemu vlen env...
  local name=$1 q=$2 vlen=$3; shift 3
  env "$@" "$q" -cpu "rv64,v=true,vlen=$vlen" "$out/fuzz-selftest2" > "$out/$name.txt"
}
fail=0
check() { if eval "$2"; then echo "PASS $1" | tee -a "$out/summary.txt"; else echo "FAIL $1" | tee -a "$out/summary.txt"; fail=1; fi; }
for vlen in 128 256 1024; do
  run stock-$vlen $QS $vlen A=0
  run base-$vlen $QF $vlen A=0
  run wide-$vlen $QF $vlen RVV_FUZZ_WIDE=1
  for s in 1 2 3 4 5 6 7 8; do
    run legal-s$s-$vlen $QF $vlen RVV_FUZZ_SEED=$s RVV_FUZZ_LEGAL=1
    run legalwide-s$s-$vlen $QF $vlen RVV_FUZZ_SEED=$s RVV_FUZZ_LEGAL=1 RVV_FUZZ_WIDE=1
    run old-s$s-$vlen $QF $vlen RVV_FUZZ_SEED=$s
    run v1-s$s-$vlen $QV1 $vlen RVV_FUZZ_SEED=$s
  done
  # C-1a: legal mode, every usum/wusum line has one distinct value per line
  same=1; for s in 1 2 3 4 5 6 7 8; do
    awk -F: '/^w?usum/ { n = split($2, a, " "); for (i = 2; i <= n; i++) if (a[i] != a[1]) bad = 1 } END { exit bad }' "$out/legal-s$s-$vlen.txt" || same=0
  done
  check "C-1a vlen$vlen: legal mode repeats the sum for the same (vtype, vl), seeds 1-8" "[ $same = 1 ]"
  # C-1b: distinct first sums over seeds (32-element line)
  nd=$(for s in 1 2 3 4 5 6 7 8; do awk '/^usum m8 vl32/ { print $5 }' "$out/legal-s$s-$vlen.txt"; done | sort -u | wc -l)
  check "C-1b vlen$vlen: $nd distinct legal sums over 8 seeds (need >= 3)" "[ $nd -ge 3 ]"
  # C-1c: vtype and vl enter the tree: m8 vl16 vs m4 vl16 differ for at least one seed
  dv=0; for s in 1 2 3 4 5 6 7 8; do
    a=$(awk '/^usum m8 vl16/ { print $5 }' "$out/legal-s$s-$vlen.txt"); b=$(awk '/^usum m4 vl16/ { print $5 }' "$out/legal-s$s-$vlen.txt")
    [ "$a" = "$b" ] || dv=$((dv + 1))
  done
  check "C-1c vlen$vlen: same data and vl, other vtype: the sum differs for $dv/8 seeds (need >= 1)" "[ $dv -ge 1 ]"
  # old mode varies within a line for at least one seed (the illegal behaviour is still there)
  var=0; for s in 1 2 3 4 5 6 7 8; do
    awk -F: '/^usum m8 vl32/ { n = split($2, a, " "); for (i = 2; i <= n; i++) if (a[i] != a[1]) bad = 1 } END { exit !bad }' "$out/old-s$s-$vlen.txt" && var=$((var + 1))
  done
  check "old mode vlen$vlen: the sum changes between executions for $var/8 seeds (need >= 1)" "[ $var -ge 1 ]"
  # C-1d: old mode = v1 binary
  reg=1; for s in 1 2 3 4 5 6 7 8; do cmp -s "$out/old-s$s-$vlen.txt" "$out/v1-s$s-$vlen.txt" || reg=0; done
  check "C-1d vlen$vlen: old mode output = v1 binary output, 8 seeds" "[ $reg = 1 ]"
  # C-1e: wide probe
  check "C-1e vlen$vlen: wide probe = 1+2^-23 (base gives 1)" "grep -q 'wide probe   : 3f800001' $out/wide-$vlen.txt && grep -q 'wide probe   : 3f800000' $out/base-$vlen.txt"
  # C-1f: ordered sum and vsetvl equal in every mode
  ord=1; ref=$(grep -E '^(osum|vsetvl)' "$out/stock-$vlen.txt")
  for f in "$out"/*-$vlen.txt; do [ "$(grep -E '^(osum|vsetvl)' "$f")" = "$ref" ] || ord=0; done
  check "C-1f vlen$vlen: vfredosum and vsetvl identical in every mode" "[ $ord = 1 ]"
done
echo "results: $out"
exit $fail
