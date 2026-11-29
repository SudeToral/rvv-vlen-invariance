#!/bin/bash
# Submit from ~/hw-bundle:  sbatch -p bananaf3 bench.sbatch x60    (or -p fireflyk3 ... x100)
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH --time=06:00:00
#SBATCH -o bench-%j.out
cd ~/hw-bundle && ./bench-native.sh "${1:-run}"
