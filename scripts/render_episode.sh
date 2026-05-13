#!/bin/bash

#SBATCH -J render_episode

#SBATCH -p condo
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 1-00:00:00
#SBATCH -w condo5


#SBATCH -o logs/render-%j.out
#SBATCH --mail-user=tharunvaithya.devaraj@sjsu.edu
export http_proxy=http://172.16.1.2:3128; export https_proxy=http://172.16.1.2:3128

module load julia/1.8.5

# Default dataset: willis_actions=40_fully_adjustable (override with first argument)
DEFAULT_DATASET="willis_actions=40_Positional_adjustment_radius=2.0_n=2_freq=6.0916557_Ka=0.05_non_overlap=true"

# Parse arguments: [dataset_name] [episode_number] [output_path]
# No args: default dataset, episode 1. One arg: dataset name. Two args: dataset, episode. Three: dataset, episode, output.
dataset_name=${1:-$DEFAULT_DATASET}
episode_number=${2:-1}
output_path=${3:-""}

echo "Dataset: $dataset_name  Episode: $episode_number"

# Build command
if [ -z "$output_path" ]; then
    srun julia --project=. scripts/render_episode.jl "$dataset_name" $episode_number
else
    srun julia --project=. scripts/render_episode.jl "$dataset_name" $episode_number "$output_path"
fi

