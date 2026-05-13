module Waves

export 
    AbstractDim, 
    AbstractDesign, 
    AbstractSource,
    AbstractInitialWave, 
    AbstractInitialDesign, 
    AbstractDynamics,
    AbstractSensor,
    Recur  # Custom Recur wrapper (Flux.Recur was removed)

using SparseArrays
using IntervalSets
using Distributions: Uniform
using CairoMakie
using Interpolations
using Interpolations: Extrapolation

using Flux
using Flux: 
    flatten, 
    batch, 
    unbatch, 
    pullback, 
    trainable, 
    mean, 
    norm, 
    mse, 
    DataLoader
    # Recur removed - using custom implementation where needed
using CUDA  # CUDA is no longer exported from Flux in newer versions

# Recur wrapper - Flux.Recur was removed in newer versions, so we define our own
mutable struct Recur{F,S}
    cell::F
    state::S
end

function (r::Recur)(x...)
    r.state, y = r.cell(r.state, x...)
    return y
end

Flux.@functor Recur
Flux.trainable(r::Recur) = (; cell = r.cell)

using ChainRulesCore
using Optimisers
using ReinforcementLearning
using ProgressMeter: @showprogress
using BSON
using FileIO
import LinearAlgebra
using DataStructures: CircularBuffer

abstract type AbstractDim end

abstract type AbstractDesign end
abstract type AbstractScatterers <: AbstractDesign end

abstract type AbstractSource end

abstract type AbstractInitialWave end

abstract type AbstractDynamics end
abstract type AbstractSensor end

include("dims.jl")                          ## Core structures for defining dimensional spaces
include("metrics.jl")
include("operators.jl")
include("pml.jl")                           ## Perfectly Matched Layer

include("designs.jl")
include("sources.jl")
include("initial_wave.jl")                  ## Pulses, waves, etc...
include("dynamics.jl")                      ## Defines the dynamics of the wave simulation
include("env.jl")

include("data.jl")
end