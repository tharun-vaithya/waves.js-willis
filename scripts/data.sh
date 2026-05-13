#!/bin/bash

#SBATCH -J data
#SBATCH -p condo
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 7-00:00:00
#SBATCH -w condo5

#SBATCH -o logs/log-%j.out
#SBATCH --mail-user=tharunvaithya.devaraj@sjsu.edu
export http_proxy=http://172.16.1.2:3128; export https_proxy=http://172.16.1.2:3128


module load julia/1.8.5
export WAVES_DATA_DEVICE="${WAVES_DATA_DEVICE:-0}"

# Fully adjustable n=4 (matches main.jl / mpc.jl default dataset name). Override as needed.
export WAVES_SCATTERER_MODE="${WAVES_SCATTERER_MODE:-fully_adjustable}"
export WAVES_NUM_SCATTERERS="${WAVES_NUM_SCATTERERS:-6}"
export WAVES_GRID_SIZE="${WAVES_GRID_SIZE:-20.0}"
export WAVES_ELEMENTS="${WAVES_ELEMENTS:-1024}"
export WAVES_DATA_ACTIONS="${WAVES_DATA_ACTIONS:-60}"
export WAVES_DATA_INTEGRATION_STEPS="${WAVES_DATA_INTEGRATION_STEPS:-100}"
export WAVES_NUM_EPISODES="${WAVES_NUM_EPISODES:-500}"

if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
  cd "$SLURM_SUBMIT_DIR" || exit 1
else
  cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || exit 1
fi
mkdir -p logs

srun julia --project=. scripts/data.jl