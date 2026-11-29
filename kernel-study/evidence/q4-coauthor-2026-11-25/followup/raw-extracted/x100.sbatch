#!/usr/bin/env bash
#SBATCH --job-name=q4-followup
#SBATCH --partition=fireflyk3
#SBATCH --nodelist=fireflyk3-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --exclusive
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%j.out
set -euo pipefail
mode=${1:?usage: sbatch x100.sbatch A|B MODEL [338903_BUNDLE|full]}
model=${2:?missing model}
bash "$SLURM_SUBMIT_DIR/run-x100.sh" "$mode" "$model" "$SLURM_SUBMIT_DIR/out-$mode-$SLURM_JOB_ID" "${3:-}"
