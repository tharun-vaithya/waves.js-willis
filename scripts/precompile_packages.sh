#!/bin/bash
# Precompile all packages once to avoid slow startup
# Run this after setup_h100_complete.sh

export http_proxy=http://172.16.1.2:3128
export https_proxy=http://172.16.1.2:3128

export JULIA_DEPOT_PATH="/home/018192122/.julia:/app/rl9.x/julia/1.12.2/depot"
export JULIA_LOAD_PATH="/app/rl9.x/julia/1.12.2/environments:@:@stdlib"
unset JULIAUP_ROOT 2>/dev/null || true

module load julia/1.12.2

export JULIA_DEPOT_PATH="/home/018192122/.julia:/app/rl9.x/julia/1.12.2/depot"
export JULIA_LOAD_PATH="/app/rl9.x/julia/1.12.2/environments:@:@stdlib"

cd /home/018192122/Waves.jl-willis

echo "Precompiling all packages..."
julia --project << 'JULIAEOF'
using Pkg
Pkg.activate(".")

println("Precompiling packages (this may take several minutes)...")
try
    Pkg.precompile()
    println("✓ Precompilation complete!")
catch e
    println("Precompilation completed with warnings: ", e)
end

# Test loading key packages
println("\nTesting package loading...")
try
    using CUDA
    println("✓ CUDA loaded")
catch e
    println("⚠ CUDA: ", e)
end

try
    using Flux
    println("✓ Flux loaded")
catch e
    println("⚠ Flux: ", e)
end

try
    using BSON
    println("✓ BSON loaded")
catch e
    println("⚠ BSON: ", e)
end

println("\n✓ Precompilation and testing complete!")
JULIAEOF

