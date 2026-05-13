#!/bin/bash

#SBATCH -J evaluate_willis
#SBATCH -p condo
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 1-00:00:00
#SBATCH -w condo5

#SBATCH -o logs/log-%j.out
#SBATCH --mail-user=tharunvaithya.devaraj@sjsu.edu
export http_proxy=http://172.16.1.2:3128; export https_proxy=http://172.16.1.2:3128


module load julia/1.8.5
# willis_analysis_plot.jl is GPU-only (Flux.device! + gpu); use a GPU node / partition like scripts/mpc.sh.
srun julia --project=. scripts/willis_analysis_plot.jl
