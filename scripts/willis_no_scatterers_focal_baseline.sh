#!/bin/bash

#SBATCH -J willis_no_scatterer
#SBATCH -p condo
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 1-00:00:00
#SBATCH -w condo5

#SBATCH -o logs/willis_no_scatterer-%j.out
#SBATCH --mail-user=tharunvaithya.devaraj@sjsu.edu
export http_proxy=http://172.16.1.2:3128
export https_proxy=http://172.16.1.2:3128

# Baseline is cheap; CPU is default in the Julia script. Set to 0 to use GPU if desired.
export WAVES_CPU_ONLY="${WAVES_CPU_ONLY:-1}"
export CUDA_DEVICE="${CUDA_DEVICE:-0}"

module load julia/1.8.5

echo "=========================================="
echo "Willis homogeneous baseline (no scatterers)"
echo "=========================================="
echo "Start time: $(date)"
echo "WAVES_CPU_ONLY=$WAVES_CPU_ONLY  CUDA_DEVICE=$CUDA_DEVICE"
echo "Args (optional output dir): $*"
echo ""

if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
  cd "$SLURM_SUBMIT_DIR" || exit 1
else
  cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || exit 1
fi
echo "Working directory: $(pwd)"
if [ ! -f Project.toml ]; then
  echo "ERROR: Project.toml not found. Run from repo root, e.g.:" >&2
  echo "  cd /path/to/Waves.jl-willis && sbatch scripts/willis_no_scatterers_focal_baseline.sh" >&2
  exit 1
fi

mkdir -p logs

srun julia --project=. scripts/willis_no_scatterers_focal_baseline.jl "$@"

echo ""
echo "=========================================="
echo "Done — report: scratch/willis_no_scatterers_baseline/willis_no_scatterers_focal_report.txt"
echo "End time: $(date)"
echo "=========================================="
