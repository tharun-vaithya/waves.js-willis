#!/bin/bash
#SBATCH -J mpc_willis

#SBATCH -p gpuqm
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 6-00:00:00
#SBATCH -w cs003

#SBATCH -o logs/mpc-%j.out
#SBATCH --mail-user=tharunvaithya.devaraj@sjsu.edu
export http_proxy=http://172.16.1.2:3128; export https_proxy=http://172.16.1.2:3128

module load julia/1.8.5

echo "=========================================="
echo "Running MPC for Willis Coupling"
echo "=========================================="
echo "Start time: $(date)"
echo ""

srun julia --project=. scripts/mpc.jl

echo ""
echo "=========================================="
echo "MPC completed"
echo "End time: $(date)"
echo "=========================================="

