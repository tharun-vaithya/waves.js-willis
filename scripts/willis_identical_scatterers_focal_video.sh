#!/bin/bash

#SBATCH -J willis_identical_video
#SBATCH -p condo
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 1-00:00:00
#SBATCH -w condo6

#SBATCH -o logs/willis_identical_video-%j.out
#SBATCH --mail-user=tharunvaithya.devaraj@sjsu.edu
export http_proxy=http://172.16.1.2:3128
export https_proxy=http://172.16.1.2:3128

# GPU index for Flux.device! (default 0 on single-GPU nodes; override as needed)
export CUDA_DEVICE="${CUDA_DEVICE:-0}"

# Optional: force CPU in Julia
# export WAVES_CPU_ONLY=1

module load julia/1.8.5

echo "=========================================="
echo "Willis identical scatterers — focal video"
echo "=========================================="
echo "Start time: $(date)"
echo "CUDA_DEVICE (Flux.device!): $CUDA_DEVICE"
echo "Args (output dir optional): $*"
echo ""

# Repository root (must contain Project.toml and scripts/…).
# Under Slurm, the batch file is copied to /var/spool/slurmd/scripts/, so BASH_SOURCE
# must NOT be used to find the repo — use the directory you ran sbatch from:
if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
  cd "$SLURM_SUBMIT_DIR" || exit 1
else
  cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || exit 1
fi
echo "Working directory: $(pwd)"
if [ ! -f Project.toml ]; then
  echo "ERROR: Project.toml not found here. Run: cd /path/to/Waves.jl-willis && sbatch scripts/willis_identical_scatterers_focal_video.sh" >&2
  exit 1
fi

srun julia --project=. scripts/willis_identical_scatterers_focal_video.jl "$@"

echo ""
echo "=========================================="
echo "Done"
echo "End time: $(date)"
echo "=========================================="
