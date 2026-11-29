#!/usr/bin/env bash
# R5: csim page-mapping seed variance. Runs run-traffic.sh once per seed (and once with a 512-way
# K1 L2 for the multi-thread associativity check). Run inside the Lima VM after build.sh.
# Prints the result directories; aggregate with seeds_table.py.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export KERNELS=${KERNELS:-vecdot vecdott vlak vlab vlar} TOKENS=${TOKENS:-128 512}
for s in ${SEEDS:-1 2 3 4 5}; do
  SEED=$s "$here/run-traffic.sh" | tail -1 | sed "s/^/seed=$s /"
done
for s in ${SEEDS_FA:-1 2 3}; do
  SEED=$s K1L2WAYS=512 NTHS=4 "$here/run-traffic.sh" | tail -1 | sed "s/^/seed=$s k1l2ways=512 /"
done
