#!/bin/bash

#SBATCH -J prediction_new
#SBATCH -p condo
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 1-01:00:00
#SBATCH -w condo5

#SBATCH -o logs/log-%j.out
#SBATCH --mail-user=tharunvaithya.devaraj@sjsu.edu
export http_proxy=http://172.16.1.2:3128; export https_proxy=http://172.16.1.2:3128

# Optional: set if your data is not under scratch/data
# export WAVES_DATA_PATH=/path/to/scratch/data

module load julia/1.8.5
srun julia --project=. scripts/predictions.jl
