#!/bin/bash

#SBATCH -J render

#SBATCH -p gpuqm
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 1-00:00:00
#SBATCH -w cs001

#SBATCH -o logs/log-%j.out
#SBATCH --mail-user=tharunvaithya.devaraj@sjsu.edu
export http_proxy=http://172.16.1.2:3128; export https_proxy=http://172.16.1.2:3128


module load julia/1.8.5
srun julia --project scripts/render_episode.jl scratch/data/willis_actions=20_moving_scatterers_radius=0.5_n=50_freq=500.0/episodes/episode1