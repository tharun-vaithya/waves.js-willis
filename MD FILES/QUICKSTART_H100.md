# Quick Start - H100 Setup

## 🚀 Fastest Way (Auto-Run Everything)

```bash
bash auto_setup_and_run.sh
```

This will:
1. Run complete setup automatically
2. Wait for setup to finish
3. Submit training job automatically

## 📋 Manual Steps (Recommended for First Time)

### Step 1: Complete Setup (Run Once)

```bash
sbatch setup_h100_complete.sh
```

**Wait for completion** (check: `tail -f logs/setup_h100-*.out`)

This does:
- ✅ Clears all problematic caches
- ✅ Updates all packages for Julia 1.12.2
- ✅ Installs CUDA.jl v5.x for H100
- ✅ Configures CUDA for sm_80 (A100) and sm_90 (H100)
- ✅ Precompiles packages
- ✅ Verifies installation

### Step 2: Precompile Packages (Optional but Recommended)

After setup completes:

```bash
bash precompile_packages.sh
```

This makes startup faster.

### Step 3: Run Training

```bash
sbatch train.sh
```

Monitor with:
```bash
tail -f logs/log-*.out
```

## 🔧 What Was Fixed

1. **Permission Issues**: 
   - Proper `JULIA_DEPOT_PATH` setup
   - All caches cleared
   - No hpcadm path access

2. **H100 Support**:
   - CUDA.jl v5.x installed
   - Configured for sm_80 and sm_90
   - All GPU packages updated

3. **Clean Scripts**:
   - No wrappers
   - Direct Julia execution
   - Proper environment setup

## 📁 Files Created

- `setup_h100_complete.sh` - Complete automated setup
- `train.sh` - Clean training script  
- `precompile_packages.sh` - Package precompilation
- `auto_setup_and_run.sh` - Auto-run everything
- `README_H100_SETUP.md` - Detailed guide

## ⚠️ Troubleshooting

### Permission Errors Still Happening?

```bash
rm -rf ~/.julia/compiled/v1.12
sbatch setup_h100_complete.sh
```

### Check CUDA on GPU Node

```bash
srun --gres=gpu:1 --pty bash
module load julia/1.12.2
export JULIA_DEPOT_PATH="/home/018192122/.julia:/app/rl9.x/julia/1.12.2/depot"
julia --project
```

Then:
```julia
using CUDA
CUDA.versioninfo()
CUDA.device()
```

## ✅ Success Indicators

Setup is successful when you see:
- `✓ Setup Complete!` in logs
- Packages load without permission errors
- CUDA.jl v5.x installed
- Training starts without errors

