#!/bin/sh
# Record which matmul kernels run, per MUL_MAT op, for one RISC-V binary under QEMU.
# Run inside the Lima VM (see docs/riscv-cross-setup/README.md).
#
# usage: run-probe.sh OUT.jsonl QEMU_CPU MAX_OPS BINARY [ARGS...]
#   QEMU_CPU example: rv64,v=true,vlen=256,zfh=true,x-zvfh=true
#   MAX_OPS: stop after this many MUL_MAT ops (one Qwen2.5-0.5B pass is about 169)
set -eu

[ $# -ge 4 ] || { sed -n '2,8p' "$0"; exit 2; }
out=$1 cpu=$2 max_ops=$3 binary=$4
shift 4

here=$(cd "$(dirname "$0")" && pwd)
kernels=$(mktemp)
trap 'rm -f "$kernels"; [ -n "${qpid:-}" ] && kill "$qpid" 2>/dev/null || true' EXIT

# Candidate kernels that exist in this binary: quantized row dots, repack gemm/gemv,
# and the two earlier dispatch stages, which record that they were tried.
riscv64-linux-gnu-nm --defined-only "$binary" | awk '{print $3}' | grep -E \
  '^(ggml_vec_dot_q(4|8)_0_q8_0(_generic)?|ggml_gemm_q(4|8)_0_.*|ggml_gemv_q(4|8)_0_.*|llamafile_sgemm|ggml_compute_forward_mul_mat_tiled|quantize_row_q8_0)$' \
  | sort -u > "$kernels"

port=$(( 20000 + $$ % 20000 ))
QEMU_LD_PREFIX=/usr/riscv64-linux-gnu qemu-riscv64 -cpu "$cpu" -g "$port" "$binary" "$@" &
qpid=$!
sleep 1

gdb-multiarch -q -batch \
  -ex "set sysroot /usr/riscv64-linux-gnu" \
  -ex "set debuginfod enabled off" \
  ${PROBE_GDB_EXTRA:+-ex "$PROBE_GDB_EXTRA"} \
  -ex "file $binary" \
  -ex "target remote :$port" \
  -ex "set \$probe_out = \"$out\"" \
  -ex "set \$probe_max_ops = $max_ops" \
  -ex "set \$probe_kernels = \"$kernels\"" \
  -x "$here/probe.py"
wait "$qpid" 2>/dev/null || true
qpid=
