#!/usr/bin/env bash
#SBATCH --job-name=q4-a2
#SBATCH --partition=fireflyk3
#SBATCH --nodelist=fireflyk3-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --exclusive
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%j.out
set -euo pipefail
model=${1:?usage: sbatch x100-a2.sbatch MODEL 338903_BUNDLE}
tiled=${2:?missing 338903 bundle}
bash "$SLURM_SUBMIT_DIR/run-a2-x100.sh" "$model" "$SLURM_SUBMIT_DIR/out-A2-$SLURM_JOB_ID" "$tiled"
