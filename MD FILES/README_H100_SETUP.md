# Complete H100 Setup Guide

This guide provides a complete, automated setup for running Waves.jl on H100 GPUs with Julia 1.12.2.

## Quick Start

### Step 1: Run Complete Setup (One Time)

```bash
sbatch setup_h100_complete.sh
```

This script will:
- Set up all environment variables correctly
- Clear problematic caches
- Update all packages to Julia 1.12.2 compatible versions
- Install CUDA.jl v5.x for H100 support
- Configure CUDA for sm_80 (A100) and sm_90 (H100)
- Precompile all packages
- Verify the installation

**Wait for this to complete** (check logs: `tail -f logs/setup_h100-*.out`)

### Step 2: Precompile Packages (Optional but Recommended)

After setup completes, precompile packages for faster startup:

```bash
bash precompile_packages.sh
```

Or submit as a job:
```bash
sbatch -p nsfqm -t 1:00:00 --wrap="bash precompile_packages.sh"
```

### Step 3: Run Training

Once setup is complete:

```bash
sbatch train.sh
```

## What Was Fixed

1. **Permission Issues**: 
   - Properly sets `JULIA_DEPOT_PATH` to avoid hpcadm paths
   - Clears all problematic caches
   - Sets `JULIA_LOAD_PATH` correctly

2. **H100 Support**:
   - CUDA.jl v5.x installed
   - Configured for sm_80 (A100) and sm_90 (H100)
   - All GPU packages updated

3. **Package Compatibility**:
   - All packages updated for Julia 1.12.2
   - Dependencies resolved correctly

## Troubleshooting

### If you still get permission errors:

```bash
# Clear cache manually
rm -rf ~/.julia/compiled/v1.12

# Then re-run setup
sbatch setup_h100_complete.sh
```

### If packages fail to load:

```bash
# Check package status
julia --project -e "using Pkg; Pkg.status()"

# Update specific package
julia --project -e "using Pkg; Pkg.update(\"PackageName\")"
```

### To check CUDA on GPU node:

```bash
srun --gres=gpu:1 --pty bash
module load julia/1.12.2
export JULIA_DEPOT_PATH="/home/018192122/.julia:/app/rl9.x/julia/1.12.2/depot"
julia --project
```

Then in Julia:
```julia
using CUDA
CUDA.versioninfo()
CUDA.device()
```

## Files Created

- `setup_h100_complete.sh` - Complete automated setup script
- `train.sh` - Clean training script
- `precompile_packages.sh` - Package precompilation script
- `README_H100_SETUP.md` - This guide

## Notes

- The setup script runs as a SLURM job to ensure proper environment
- All caches are cleared to avoid permission issues
- Packages are precompiled for faster startup
- CUDA is configured for both A100 and H100 GPUs

