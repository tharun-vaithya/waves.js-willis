#!/bin/bash

#SBATCH -J train

#SBATCH -p condo
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:1
#SBATCH -t 9-00:00:00
#SBATCH -w condo6


#SBATCH -o logs/log-%j.out
#SBATCH --mail-user=tharunvaithya.devaraj@sjsu.edu
export http_proxy=http://172.16.1.2:3128; export https_proxy=http://172.16.1.2:3128


module load julia/1.8.5
export WAVES_TRAIN_DEVICE="${WAVES_TRAIN_DEVICE:-0}"
# Fully adjustable n=4 (same folder as data.sh + mpc.jl default)
export WAVES_DATASET_NAME="${WAVES_DATASET_NAME:-fully_adjustable_rmin=0.25_rmax=1.5_n=6_freq=243.66621_Ka=2.0_non_overlap=true}"
# On-disk episode count → main.jl defaults to (412-52)=360 train + 52 val
export WAVES_DATA_EPISODE_COUNT="${WAVES_DATA_EPISODE_COUNT:-15}"
export WAVES_NUM_TRAIN_EPISODES="${WAVES_NUM_TRAIN_EPISODES:-10}"
export WAVES_NUM_VAL_EPISODES="${WAVES_NUM_VAL_EPISODES:-5}"
export WAVES_EXPECT_NUM_SCATTERERS="${WAVES_EXPECT_NUM_SCATTERERS:-6}"

if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
  cd "$SLURM_SUBMIT_DIR" || exit 1
else
  cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || exit 1
fi
mkdir -p logs

echo "Slurm: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}  WAVES_TRAIN_DEVICE=${WAVES_TRAIN_DEVICE:-0}"

# Quality training by default (WAVES_FAST_DEADLINE_MODE=0 in main.jl). Quick test: export WAVES_FAST_DEADLINE_MODE=1
srun julia --project=. scripts/main.jl