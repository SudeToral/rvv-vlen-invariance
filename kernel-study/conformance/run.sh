#!/usr/bin/env bash
# Contract conformance suite (2026-11-13): run the kernel harness over the mode matrix. Inside the VM:
#   conformance/run.sh            -> results/conformance/<UTC>[-TAG]/ ; then on the host:
#   python3 -I conformance/compare.py results/conformance/<dir>   and   python3 -I conformance/pyspec.py results/conformance/<dir>
# env: VLENS (default "128 256 512 1024"), MODES (default: all below), DETS (default "1 0"), PAR (default 3), KEEP=1 keeps out.bin,
#      BUILD (fork build dir, default ~/build/vla-int-abl), CASES (default conformance/cases.txt), TAG, AUDIT=0 to skip
# Modes (QEMU and the legal-implementation freedoms it takes):
#   stock      QEMU 8.2.2 (vfredusum executed in element order)
#   q10        QEMU 10.1.2
#   fz-base    fuzz QEMU, no freedom taken (pairwise vfredusum tree)
#   fz-vl      vl = ceil(AVL/2) when VLMAX < AVL < 2*VLMAX
#   fz-s1..s3  random reduction tree, a pure function of (seed, vtype, vl)  (legal)
#   fz-tama    tail- and mask-agnostic elements all ones
#   fz-wide    reduction-tree nodes in a wider format
#   fz-all1/2  vl + legal tree seed 1/2 + ta/ma + wide
#   fz-old1    the v1 tree, redrawn at every execution (NOT a legal implementation; kept for comparison)
# Per mode and VLEN: DET1 = contract (GGML_RVV_DET=1, GGML_VLA_Q8=force), DET0 = control (GGML_RVV_DET=0, GGML_VLA_Q8=0).
# AUDIT: the contract runs once more per VLEN under QEMU 10.1.2 + rvvaudit (reductions and vsetvl window hits by function).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
b=${BUILD:-~/build/vla-int-abl}
bin=~/build/conformance
out=$here/../results/conformance/$(date -u +%Y%m%dT%H%M%SZ)${TAG:+-$TAG}
mkdir -p "$out/ref" "$out/runs" "$out/inputs"
[ -n "${NOBUILD:-}" ] || bash "$here/build.sh" "$b" "$bin" > "$out/build.log" 2>&1
cp "${CASES:-$here/cases.txt}" "$out/cases.txt"
cp "$bin/build-info.txt" "$out/"
QS=~/src/qemu-plugins/qemu-8.2.2+ds/build/qemu-riscv64
QF=~/src/qemu-fuzz/build/qemu-riscv64
QN=~/src/qemu-new/qemu-10.1.2/build/qemu-riscv64
PA=~/build/kcount/librvvaudit.so
{
  cat "$bin/build-info.txt"
  echo "cases sha256: $(sha256sum "$out/cases.txt" | cut -d' ' -f1) ($(grep -vc '^#' "$out/cases.txt") cases)"
  echo "qemu stock: $QS sha256 $(sha256sum $QS | cut -d' ' -f1)"
  echo "qemu fuzz v2: $QF sha256 $(sha256sum $QF | cut -d' ' -f1)"
  echo "qemu 10: $($QN --version | head -1) sha256 $(sha256sum $QN | cut -d' ' -f1)"
  echo "VLENS=${VLENS:-128 256 512 1024} DETS=${DETS:-1 0} MODES=${MODES:-all}"
} > "$out/info.txt"
# the scalar reference: no V extension in the CPU; inputs dumped for the numpy cross-check
$QS -cpu rv64,v=false "$bin/cref" "$out/cases.txt" "$out/ref/out.bin" "$out/inputs" 2> "$out/ref/log"
echo "reference sha256: $(sha256sum "$out/ref/out.bin" | cut -d' ' -f1)" | tee -a "$out/info.txt"
# mutation check: the reference with ONE rule changed; compare.py requires each mutant to differ from the reference
mkdir -p "$out/mutants"
for m in f16_rev q8_rne q8_rev q8_unfused dot_8lanes dot_unfused dot_pairwise sm_f32sum fa_kq_rev fa_v_rev fapq_unfused \
         fapq_2round cvar_f32sum rms_f32sum; do
  CREF_MUT=$m $QS -cpu rv64,v=false "$bin/cref" "$out/cases.txt" "$out/mutants/$m.bin" 2> /dev/null
  python3 -I "$here/compare.py" --digest "$out/cases.txt" "$out/ref/out.bin" "$out/mutants/$m.bin" "$out/mutants/$m.diff.csv"
  rm "$out/mutants/$m.bin"
done
tama="rvv_ta_all_1s=true,rvv_ma_all_1s=true"
mode_env() {  # sets q, zv (name of the Zvfh cpu property), xcpu, fenv
  q=$QF; zv=x-zvfh; xcpu=; fenv=()
  case $1 in
    stock)   q=$QS ;;
    q10)     q=$QN; zv=zvfh ;;
    fz-base) ;;
    fz-vl)   fenv=(RVV_FUZZ_VL=1) ;;
    fz-s[0-9]*) fenv=(RVV_FUZZ_SEED=${1#fz-s} RVV_FUZZ_LEGAL=1) ;;
    fz-tama) xcpu=,$tama ;;
    fz-wide) fenv=(RVV_FUZZ_WIDE=1) ;;
    fz-all[0-9]*) fenv=(RVV_FUZZ_VL=1 RVV_FUZZ_SEED=${1#fz-all} RVV_FUZZ_LEGAL=1 RVV_FUZZ_WIDE=1); xcpu=,$tama ;;
    fz-old[0-9]*) fenv=(RVV_FUZZ_SEED=${1#fz-old}) ;;
    *) echo "unknown mode $1" >&2; exit 2 ;;
  esac
}
run_one() {  # vlen mode det
  local vlen=$1 mode=$2 det=$3 q zv xcpu fenv
  mode_env "$mode"
  local name=v$vlen-$mode-det$det d
  d=$out/runs/$name
  mkdir -p "$d"
  local vla=force; [ "$det" = 1 ] || vla=0
  local cmd=(env GGML_RVV_DET=$det GGML_VLA_Q8=$vla OMP_WAIT_POLICY=passive "${fenv[@]}" "$q" -cpu "rv64,v=true,vlen=$vlen,zfh=true,$zv=true$xcpu"
             "$bin/harness" "$out/cases.txt" "$d/out.bin")
  printf '%q ' "${cmd[@]}" > "$d/cmd"; echo >> "$d/cmd"
  "${cmd[@]}" > "$d/log" 2>&1 || echo "exit $?" >> "$d/log"
  echo "$name: $(sha256sum "$d/out.bin" 2>/dev/null | cut -c1-16) $(grep -E '^(harness|exit)' "$d/log" | tr '\n' ' ')" >> "$out/runs.txt"
  # keep the list of differing cases, not the 10 MB output (KEEP=1 keeps it)
  python3 -I "$here/compare.py" --digest "$out/cases.txt" "$out/ref/out.bin" "$d/out.bin" "$d/diff.csv"
  [ -n "${KEEP:-}" ] || rm -f "$d/out.bin"
}
for vlen in ${VLENS:-128 256 512 1024}; do
  for mode in ${MODES:-stock q10 fz-base fz-vl fz-s1 fz-s2 fz-s3 fz-tama fz-wide fz-all1 fz-all2 fz-old1}; do
    for det in ${DETS:-1 0}; do
      while [ "$(jobs -rp | wc -l)" -ge "${PAR:-3}" ]; do wait -n; done
      run_one "$vlen" "$mode" "$det" &
    done
  done
done
wait
sort -V "$out/runs.txt" -o "$out/runs.txt"
if [ "${AUDIT:-1}" != 0 ]; then
  mkdir -p "$out/audit"
  for vlen in ${VLENS:-128 256 512 1024}; do
    for det in 1 0; do
      vla=force; [ "$det" = 1 ] || vla=0
      env GGML_RVV_DET=$det GGML_VLA_Q8=$vla $QN -cpu "rv64,v=true,vlen=$vlen,zfh=true,zvfh=true" -plugin "$PA" -d plugin \
        -D "$out/audit/v$vlen-det$det.txt" "$bin/harness" "$out/cases.txt" "$out/audit/v$vlen-det$det.bin" > "$out/audit/v$vlen-det$det.log" 2>&1 \
        || echo "exit $?" >> "$out/audit/v$vlen-det$det.log"
      echo "v$vlen-det$det output sha256: $(sha256sum "$out/audit/v$vlen-det$det.bin" | cut -c1-16)" >> "$out/audit/summary.txt"
      rm -f "$out/audit/v$vlen-det$det.bin"
      echo "v$vlen-det$det: $(grep summary "$out/audit/v$vlen-det$det.txt")" >> "$out/audit/summary.txt"
    done
  done
fi
echo "results: $out"
