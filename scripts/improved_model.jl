using BSON
using CairoMakie
using Flux
using Flux: DataLoader
using Statistics: mean
using Optimisers
using ReinforcementLearning
using Waves: Recur  # Use Recur from Waves module (custom implementation)
using Adapt  # For proper GPU transfer
using CUDA  # For GPU operations
using Waves: WaveEnvState, NoDesign  # WaveEnvState / NoDesign for GPU transfer helpers

const EPSILON = Float32(1e-3)
# Scale Willis asymmetry targets to order-1 so gradients are healthy; unscale at inference.
# Checkpoints trained before this change used unscaled targets; use new training for correct predictions.
const WILLIS_ASYMMETRY_SCALE = Float32(parse(Float64, get(ENV, "WAVES_ASYMMETRY_SCALE", "1e4")))

# Same weights everywhere: training, validation, evaluate_willis.jl, predictions.jl
# Tuned for final runs: stronger asymmetry + peak emphasis so L/R curves track GT (not collapsed / flat).
const WILLIS_LOSS_ASYM_WEIGHT = Float32(parse(Float64, get(ENV, "WAVES_WILLIS_ASYM_WEIGHT", "3.2")))
const WILLIS_LOSS_PEAK_WEIGHT = Float32(parse(Float64, get(ENV, "WAVES_WILLIS_PEAK_WEIGHT", "3.6")))
const WILLIS_LOSS_WEIGHT_FLOOR = Float32(parse(Float64, get(ENV, "WAVES_WILLIS_WEIGHT_FLOOR", "0.15")))
const WILLIS_LOSS_WEIGHT_GAIN = Float32(parse(Float64, get(ENV, "WAVES_WILLIS_WEIGHT_GAIN", "3.0")))
const WILLIS_LOSS_CHANNEL_WEIGHT = Float32(parse(Float64, get(ENV, "WAVES_WILLIS_CHANNEL_WEIGHT", "0.5")))
const WILLIS_LOSS_COLLAPSE_WEIGHT = Float32(parse(Float64, get(ENV, "WAVES_WILLIS_COLLAPSE_WEIGHT", "6.0")))
const WILLIS_LOSS_MIN_ASYM_RATIO = Float32(parse(Float64, get(ENV, "WAVES_WILLIS_MIN_ASYM_RATIO", "0.42")))
# Design update interval used to compute dc/dt in latent design dynamics.
# Default 1e-3 matches data defaults (integration_steps=100, dt=1e-5); override if those change.
const WAVES_DESIGN_DT = Float32(parse(Float64, get(ENV, "WAVES_DESIGN_DT", "1e-3")))

"""
    willis_targets_scaled_batch(targets, tspans)

Build `(time_flat, 2, batch)` scaled targets exactly like `train_loop` (Willis branch).
"""
function willis_targets_scaled_batch(targets, tspans)
    if length(targets) == 0 || size(targets[1], 1) != 2
        return nothing
    end
    horizon = size(tspans[1], 2)
    time_steps_per_seq = size(tspans[1], 1)
    left_mats = AbstractMatrix{Float32}[]
    right_mats = AbstractMatrix{Float32}[]
    for target in targets
        left = reshape(vec(target[1, :]), time_steps_per_seq, horizon)
        right = reshape(vec(target[2, :]), time_steps_per_seq, horizon)
        push!(left_mats, left)
        push!(right_mats, right)
    end
    left_f = flatten_repeated_last_dim(left_mats)
    right_f = flatten_repeated_last_dim(right_mats)
    left_3 = reshape(left_f, size(left_f, 1), 1, size(left_f, 2))
    right_3 = reshape(right_f, size(right_f, 1), 1, size(right_f, 2))
    y = cat(left_3, right_3; dims = 2)
    return y .* WILLIS_ASYMMETRY_SCALE
end

"""Move `y` to GPU when `pred` is a `CuArray` so loss/adjoint never mixes host arrays."""
function align_loss_targets(pred::AbstractArray{T}, y::AbstractArray{S}) where {T,S}
    pred isa CUDA.CuArray || return y
    y isa CUDA.CuArray && return y
    CUDA.functional() || return y
    return CUDA.cu(Float32.(y))
end

"""
    willis_focal_loss(pred, y)

Training / validation loss for Willis 2-channel focal signals (scaled space).
- channel MSE
- asymmetry MSE on (L−R)
- peak-weighted MSE (emphasizes spikes vs long quiet regions)
"""
function willis_focal_loss(pred, y)
    if ndims(pred) < 3 || size(pred, 2) != 2 || ndims(y) < 3 || size(y, 2) != 2
        return Flux.mse(pred, y)
    end
    y = align_loss_targets(pred, y)
    channel_mse = Flux.mse(pred, y)
    pred_asym = pred[:, 1, :] .- pred[:, 2, :]
    true_asym = y[:, 1, :] .- y[:, 2, :]
    asym_mse = Flux.mse(pred_asym, true_asym)
    amp = max.(abs.(y[:, 1, :]), abs.(y[:, 2, :]))
    max_amp = maximum(amp) + Float32(1e-8)
    w = WILLIS_LOSS_WEIGHT_FLOOR .+ WILLIS_LOSS_WEIGHT_GAIN .* (amp ./ max_amp)
    # (T, B) -> (T, 1, B) so peak weights broadcast with pred .- y of shape (T, 2, B)
    T, B = size(w)
    weights = reshape(w, T, 1, B)
    peak_mse = mean(weights .* (pred .- y) .^ 2)
    pred_asym_amp = mean(abs.(pred_asym))
    true_asym_amp = mean(abs.(true_asym)) + Float32(1e-8)
    asym_ratio = pred_asym_amp / true_asym_amp
    collapse_penalty = max(Float32(0), WILLIS_LOSS_MIN_ASYM_RATIO - asym_ratio)^2
    return WILLIS_LOSS_CHANNEL_WEIGHT * channel_mse +
           WILLIS_LOSS_ASYM_WEIGHT * asym_mse +
           WILLIS_LOSS_PEAK_WEIGHT * peak_mse +
           WILLIS_LOSS_COLLAPSE_WEIGHT * collapse_penalty
end

"""
    willis_focal_loss_components(pred, y) -> (total, channel_mse, asym_mse, peak_mse)

Diagnostics only (same decomposition as `willis_focal_loss`).
"""
function willis_focal_loss_components(pred, y)
    if ndims(pred) < 3 || size(pred, 2) != 2 || ndims(y) < 3 || size(y, 2) != 2
        c = Flux.mse(pred, y)
        return (c, c, zero(Float32), zero(Float32))
    end
    y = align_loss_targets(pred, y)
    channel_mse = Flux.mse(pred, y)
    pred_asym = pred[:, 1, :] .- pred[:, 2, :]
    true_asym = y[:, 1, :] .- y[:, 2, :]
    asym_mse = Flux.mse(pred_asym, true_asym)
    amp = max.(abs.(y[:, 1, :]), abs.(y[:, 2, :]))
    max_amp = maximum(amp) + Float32(1e-8)
    w = WILLIS_LOSS_WEIGHT_FLOOR .+ WILLIS_LOSS_WEIGHT_GAIN .* (amp ./ max_amp)
    T, B = size(w)
    weights = reshape(w, T, 1, B)
    peak_mse = mean(weights .* (pred .- y) .^ 2)
    pred_asym_amp = mean(abs.(pred_asym))
    true_asym_amp = mean(abs.(true_asym)) + Float32(1e-8)
    asym_ratio = pred_asym_amp / true_asym_amp
    collapse_penalty = max(Float32(0), WILLIS_LOSS_MIN_ASYM_RATIO - asym_ratio)^2
    total = WILLIS_LOSS_CHANNEL_WEIGHT * channel_mse +
        WILLIS_LOSS_ASYM_WEIGHT * asym_mse +
        WILLIS_LOSS_PEAK_WEIGHT * peak_mse +
        WILLIS_LOSS_COLLAPSE_WEIGHT * collapse_penalty
    return (total, channel_mse, asym_mse, peak_mse)
end

"""
Helper function to transfer AbstractDesign arrays to GPU.
Moves arrays inside Cylinders to GPU while keeping the struct on CPU.
Checks array types first to avoid CUDA.functional() call in differentiable path.
"""
function transfer_design_to_gpu(design::Cylinders)
    # Check if already on GPU by type, avoiding CUDA.functional() call
    if design.pos isa CUDA.CuArray
        return design  # Already on GPU
    elseif CUDA.functional()
        return Cylinders(
            CUDA.cu(design.pos),
            CUDA.cu(design.r),
            CUDA.cu(design.c)
        )
    else
        return design
    end
end

function transfer_design_to_gpu(design::AdjustablePositionScatterers)
    return AdjustablePositionScatterers(transfer_design_to_gpu(design.cylinders))
end

function transfer_design_to_gpu(design::AdjustableRadiiScatterers)
    return AdjustableRadiiScatterers(transfer_design_to_gpu(design.cylinders))
end

transfer_design_to_gpu(::NoDesign) = NoDesign()

transfer_design_space_to_gpu(ds::DesignSpace) =
    DesignSpace(transfer_design_to_gpu(ds.low), transfer_design_to_gpu(ds.high))

"""One trajectory `Vector{<:AbstractDesign}` → GPU arrays inside each design."""
function transfer_action_sequence_to_gpu(seq::Vector{<:AbstractDesign})
    return [transfer_design_to_gpu(d) for d in seq]
end

"""
Helper function to transfer WaveEnvState arrays to GPU.
Flux.gpu() doesn't always work with @functor structs in tuples, so we manually transfer arrays.
"""
function transfer_to_gpu(s::WaveEnvState)
    return WaveEnvState(
        s.dim,  # Keep dim on CPU (used for plotting)
        CUDA.cu(s.tspan),  # Transfer tspan to GPU
        CUDA.cu(s.wave_total),  # Transfer wave_total to GPU
        transfer_design_to_gpu(s.design)  # Transfer design arrays to GPU
    )
end

function transfer_to_gpu(batch::Tuple)
    states, actions, tspans, targets = batch  # Generic name 'targets' works for both sigmas and signals
    if CUDA.functional()
        # Transfer states (WaveEnvState structs) - only arrays inside go to GPU
        states_gpu = [transfer_to_gpu(s) for s in states]
        # Actions must use GPU arrays too: Zygote accumulates ∂L/∂actions; CPU Matrix + CuArray → KernelError
        actions_gpu = [transfer_action_sequence_to_gpu(seq) for seq in actions]
        # Transfer tspans - it's Vector{Matrix{Float32}}, convert each matrix individually
        tspans_gpu = [CUDA.cu(t) for t in tspans]
        # Transfer targets (sigmas or signals) - it's Vector{Matrix{Float32}}, convert each matrix individually
        targets_gpu = [CUDA.cu(s) for s in targets]
        return (states_gpu, actions_gpu, tspans_gpu, targets_gpu)
    else
        return batch
    end
end

"""
WaveInputLayer is an abstract input layer which handles the conversion from a WaveEnvState
or a vector of WaveEnvState(s) to the correct input format to a CNN model.
"""
abstract type WaveInputLayer end
(input::WaveInputLayer)(s::Vector{WaveEnvState}) = cat(input.(s)..., dims = 4)

struct TotalWaveInput <: WaveInputLayer end
Flux.@functor TotalWaveInput
(input::TotalWaveInput)(s::WaveEnvState) = s.wave_total[:, :, :, :] .+ 1f-5

struct ResidualBlock
    main::Chain
    skip::Conv
    activation::Function
    pool::MaxPool
end

Flux.@functor ResidualBlock

function ResidualBlock(k::Tuple{Int, Int}, in_channels::Int, out_channels::Int, activation::Function)
    main = Chain(
        Conv(k, in_channels => out_channels, pad = SamePad()),
        BatchNorm(out_channels),
        activation,
        Conv(k, out_channels => out_channels, pad = SamePad())
    )

    skip = Conv((1, 1), in_channels => out_channels, pad = SamePad())

    return ResidualBlock(main, skip, activation, MaxPool((2, 2)))
end

function (block::ResidualBlock)(x::AbstractArray{Float32})
    return (block.main(x) .+ block.skip(x)) |> block.activation |> block.pool
end

struct FrequencyDomain
    domain::AbstractMatrix{Float32}
end

Flux.@functor FrequencyDomain
Flux.trainable(::FrequencyDomain) = (;)

function FrequencyDomain(dim::OneDim, nfreq::Int)
    dim = cpu(dim)
    L = dim.x[end] - dim.x[1]
    frequencies = (Float32.(collect(1:nfreq)) .* dim.x') / L
    domain = vcat(sin.(2.0f0 * pi * frequencies), cos.(2.0f0 * pi * frequencies))
    return FrequencyDomain(domain)
end

function (freq::FrequencyDomain)(m)
    return m(freq.domain)
end

struct Hypernet
    dense::Dense
    re::Optimisers.Restructure
    domain::FrequencyDomain
end

Flux.@functor Hypernet

function Hypernet(in_size::Int, base::Chain, domain::FrequencyDomain)
    ps, re = destructure(base)
    dense = Dense(in_size, length(ps), bias = false)
    return Hypernet(dense, re, domain)
end

function (hypernet::Hypernet)(x::AbstractVector{Float32})
    m = hypernet.re(hypernet.dense(x))
    return hypernet.domain(m)
end

function (hypernet::Hypernet)(x::AbstractMatrix{Float32})
    models = hypernet.re.(eachcol(hypernet.dense(x)))
    return cat([hypernet.domain(m) for m in models]..., dims = ndims(x) + 1)
end

struct SinWaveEmbedder
    frequencies::AbstractMatrix{Float32}
end

Flux.@functor SinWaveEmbedder
Flux.trainable(::SinWaveEmbedder) = (;)

function SinWaveEmbedder(dim::OneDim, nfreq::Int)
    dim = cpu(dim)
    L = dim.x[end] - dim.x[1]
    C = L / 2.0f0

    n = Float32.(collect(1:nfreq))
    frequencies = (pi * n .* (dim.x' .- C)) / L
    return SinWaveEmbedder(permutedims(sin.(frequencies), (2, 1)))
end

function (embedder::SinWaveEmbedder)(x::AbstractMatrix{Float32})
    x_norm = x ./ sum(abs, x, dims = 1)
    return (embedder.frequencies * x_norm)
end

function (embedder::SinWaveEmbedder)(x::AbstractArray{Float32, 3})
    x_norm = x ./ sum(abs, x, dims = 1)
    return batched_mul(embedder.frequencies, x_norm)
end

struct NonTrainableScale
    x::AbstractVector{Float32}
end

Flux.@functor NonTrainableScale
Flux.trainable(::NonTrainableScale) = (;)

function (nts::NonTrainableScale)(x::AbstractArray{Float32})
    return nts.x .* x
end

struct LatentWaveNormalization
    weight::AbstractArray{Float32}
end

Flux.@functor LatentWaveNormalization
Flux.trainable(::LatentWaveNormalization) = (;)

sigmoid_step(x, l) = sigmoid.(-5.0f0 * (x .- l)) - sigmoid.(-5.0f0 * (x .+ l))

function LatentWaveNormalization(dim::OneDim, C::Float32)
    damper = sigmoid_step(dim.x, dim.x[end] - 5.0f0)
    return LatentWaveNormalization(hcat(damper, damper, damper ./ C, damper ./ C, damper)[:, :, :])
end

function (n::LatentWaveNormalization)(x)
    return n.weight .* x
end

# Named layers to avoid BSON world age issues with anonymous functions
struct AddEpsilon end
Flux.@functor AddEpsilon
Flux.trainable(::AddEpsilon) = (;)

function (::AddEpsilon)(w)
    return w .+ 1.0f-5
end

struct ReshapeToFreq
    nfreq::Int
end
Flux.@functor ReshapeToFreq
Flux.trainable(::ReshapeToFreq) = (;)

function (r::ReshapeToFreq)(b)
    return reshape(b, r.nfreq, 5, :)
end

function build_split_hypernet_wave_encoder(;
        latent_dim::OneDim,
        nfreq::Int,
        h_size::Int,
        activation::Function)

    latent_elements = size(latent_dim, 1)

    ## zero out forces in pml
    model = Chain(
        # TotalWaveInput(),
        # MeanPool((4, 4)),
        AddEpsilon(),
        ResidualBlock((3, 3), 3, 32, activation),
        ResidualBlock((3, 3), 32, 64, activation),
        ResidualBlock((3, 3), 64, h_size, activation),
        GlobalMaxPool(),
        Flux.flatten,
        Dense(h_size, 5 * nfreq, tanh),
        ReshapeToFreq(nfreq),
        SinWaveEmbedder(latent_dim, nfreq), ## embed into sine wave
        LatentWaveNormalization(latent_dim, WATER)
    )

    return model
end

struct HypernetDesignEncoder
    design_space::DesignSpace
    action_space::DesignSpace
    layers::Chain
end

Flux.@functor HypernetDesignEncoder
Flux.trainable(m::HypernetDesignEncoder) = (; layers = m.layers)

function HypernetDesignEncoder(
        design_space::DesignSpace,
        action_space::DesignSpace,
        nfreq::Int,
        h_size::Int,
        activation::Function,
        latent_dim::OneDim)

    in_size = length(vec(design_space.low))

    layers = Chain(
        Dense(in_size, h_size, activation),
        Dense(h_size, h_size, activation),
        Dense(h_size, h_size, activation),
        Dense(h_size, h_size, activation),
        Dense(h_size, nfreq, tanh),
        SinWaveEmbedder(latent_dim, nfreq),
        sigmoid
    )

    return HypernetDesignEncoder(design_space, action_space, layers)
end

design_fields_on_gpu(d::Cylinders) = d.pos isa CUDA.CuArray
design_fields_on_gpu(d::AdjustableRadiiScatterers) = design_fields_on_gpu(d.cylinders)
design_fields_on_gpu(d::AdjustablePositionScatterers) = design_fields_on_gpu(d.cylinders)
design_fields_on_gpu(::NoDesign) = false
design_fields_on_gpu(::AbstractDesign) = false

"""
Normalizes the design parameter vector between -1 and 1.
Keep all operands on one device to avoid CUDA/Zygote mixed host-device broadcasts.
"""
function normalize(design::AbstractDesign, ds::DesignSpace)
    scale = 2.0f0
    if CUDA.functional() && design_fields_on_gpu(design)
        d = transfer_design_to_gpu(design)
        low = transfer_design_to_gpu(ds.low)
        high = transfer_design_to_gpu(ds.high)
        return scale * (vec(d) .- vec(low)) ./ (vec(high) .- vec(low) .+ EPSILON) .- (scale / 2.0f0)
    end
    return scale * (vec(design) .- vec(ds.low)) ./ (vec(ds.high) .- vec(ds.low) .+ EPSILON) .- (scale / 2.0f0)
end

"""
A single propagation step for the design, increments the design to the next one by applying the
action. Produces the wavespeed representation for the new design.
"""
function (model::HypernetDesignEncoder)(d1::AbstractDesign, a::AbstractDesign)
    # Ensure designs are on GPU for DesignSpace operations
    d1_gpu = transfer_design_to_gpu(d1)
    a_gpu = transfer_design_to_gpu(a)
    d2 = model.design_space(d1_gpu, a_gpu)
    return (d2, d2)
end

function (model::HypernetDesignEncoder)(d1::Vector{<: AbstractDesign}, a::Vector{<: AbstractDesign})
    # Ensure designs and actions are on GPU for DesignSpace operations
    d1_gpu = [transfer_design_to_gpu(d) for d in d1]
    a_gpu = [transfer_design_to_gpu(act) for act in a]
    d2 = model.design_space.(d1_gpu, a_gpu)
    return (d2, d2)
end

"""
Generates a sequence of wavespeed functions by evaluating the design after applying each
action.
"""
function (model::HypernetDesignEncoder)(d::AbstractDesign, a::DesignSequence)
    d_gpu = transfer_design_to_gpu(d)
    a_gpu = transfer_action_sequence_to_gpu(collect(a))
    recur = Recur(model, d_gpu)  # Custom Recur wrapper (Flux.Recur was removed)
    design_sequence = vcat(d_gpu, [recur(action) for action in a_gpu])
    x = hcat(normalize.(design_sequence, [model.design_space])...)[:, :, :]
    return model.layers(x)
end

(model::HypernetDesignEncoder)(s::WaveEnvState, a::DesignSequence) = model(s.design, a)
(model::HypernetDesignEncoder)(states::Vector{WaveEnvState}, actions::Vector{<: DesignSequence}) = model(
    [transfer_design_to_gpu(s.design) for s in states],  # Ensure designs are on GPU
    hcat(actions...)
    )

function (model::HypernetDesignEncoder)(d::Vector{<: AbstractDesign}, a::Matrix{<: AbstractDesign})
    # Ensure designs are on GPU
    d_gpu = [transfer_design_to_gpu(design) for design in d]
    # Ensure actions are on GPU - use comprehension instead of mutation to avoid Zygote issues
    # Convert matrix row by row to avoid mutation
    a_gpu_rows = [[transfer_design_to_gpu(a[i, j]) for j in axes(a, 2)] for i in axes(a, 1)]
    # Convert to matrix format (but keep as vector of vectors to avoid mutation)
    # We'll process row by row instead
    
    recur = Recur(model, d_gpu)  # Custom Recur wrapper (Flux.Recur was removed)

    # Process each row separately to avoid matrix mutation
    design_sequences = hcat(d_gpu, [recur(a_gpu_rows[i]) for i in axes(a_gpu_rows, 1)]...)
    x = normalize.(design_sequences, [model.design_space])
    x_batch = cat([hcat(x[i, :]...) for i in axes(x, 1)]..., dims = 3)
    return model.layers(x_batch)
end

"""
Converts a sequence of wavespeed fields into an array of (elements x steps x 2) where the 
last dimention contains the initial wavespeed field and dwavespeed/dt.
"""
function build_wavespeed_fields(c::AbstractMatrix{Float32})
    dc = diff(c, dims = 2) ./ WAVES_DESIGN_DT
    return cat(c[:, 1:size(c, ndims(c))-1], dc, dims = 3)
end

"""
Batchwise implementation
"""
function build_wavespeed_fields(c::AbstractArray{Float32, 3})
    dc = diff(c, dims = 2) ./ WAVES_DESIGN_DT

    return cat(
        Flux.unsqueeze(c[:, 1:end-1, :], dims = 3),
        Flux.unsqueeze(dc, dims = 3),
        dims = 3
        )
end

struct LatentDynamics <: AbstractDynamics
    C0::Float32
    freq::Float32
    pml::AbstractVector{Float32}
    grad::AbstractMatrix{Float32}
    bc::AbstractVector{Float32}
end

Flux.@functor LatentDynamics
Flux.trainable(::LatentDynamics) = (;)

function LatentDynamics(dim::OneDim; ambient_speed, freq, pml_width, pml_scale)
    pml = build_pml(dim, pml_width, pml_scale)
    grad = build_gradient(dim)
    bc = dirichlet(dim)
    return LatentDynamics(ambient_speed, freq, pml, grad, bc)
end

## batch implementation
function (dyn::LatentDynamics)(wave::AbstractArray{Float32, 3}, t::AbstractVector{Float32})
    u_inc = wave[:, 1, :]
    u_tot = wave[:, 2, :]
    v_inc = wave[:, 3, :]
    v_tot = wave[:, 4, :]
    f = wave[:, 5, :]
    c = wave[:, 6, :]
    dc = wave[:, 7, :]

    force = f .* sin.(2.0f0 * pi * dyn.freq * permutedims(t))
    du_inc = dyn.C0 ^ 2 * (dyn.grad * v_inc) .- dyn.pml .* u_inc
    du_tot = dyn.C0 ^ 2 * c .* (dyn.grad * v_tot) .- dyn.pml .* u_tot

    dv_inc = (dyn.grad * (u_inc .+ force)) .- dyn.pml .* v_inc
    dv_tot = (dyn.grad * (u_tot .+ force)) .- dyn.pml .* v_tot

    return hcat(
        Flux.unsqueeze(du_inc .* dyn.bc, dims = 2),
        Flux.unsqueeze(du_tot .* dyn.bc, dims = 2),
        Flux.unsqueeze(dv_inc, dims = 2),
        Flux.unsqueeze(dv_tot, dims = 2),
        Flux.unsqueeze(f * 0.0f0, dims = 2),
        Flux.unsqueeze(dc, dims = 2),
        Flux.unsqueeze(dc * 0.0f0, dims = 2)
        )
end

struct ScatteredEnergyModel{D <: AbstractDynamics}
    wave_encoder::Chain
    design_encoder::HypernetDesignEncoder
    latent_dim::OneDim
    iter::Integrator{D}
    design_space::DesignSpace
    mlp_left::Chain
    mlp_right::Chain
end

Flux.@functor ScatteredEnergyModel
Flux.trainable(m::ScatteredEnergyModel) = (
    wave_encoder = m.wave_encoder,
    design_encoder = m.design_encoder,
    mlp_left = m.mlp_left,
    mlp_right = m.mlp_right,
)

"""Load a `ScatteredEnergyModel` from BSON (requires `mlp_left` and `mlp_right`)."""
function load_scattered_energy_model(path::String)
    m = BSON.load(path)[:model]
    if hasproperty(m, :mlp_left) && hasproperty(m, :mlp_right)
        return m
    end
    error(
        "Model at $path does not have mlp_left/mlp_right (dual decoders). " *
        "Retrain with scripts/main.jl; old single-decoder checkpoints are incompatible.",
    )
end

function _bson_type_name_is_chain(nm)
    isempty(nm) && return false
    lastnm = nm[end]
    return lastnm === :Chain || lastnm == "Chain" || (lastnm isa AbstractString && lastnm == "Chain")
end

"""
Fix BSON trees where `Flux.Chain` was stored with one tuple field but deserialized as many `data` entries.

Uses an explicit stack + `IdDict` visited set so large checkpoints do not `StackOverflowError` (mpc-33867).
"""
function _patch_flux_chain_struct_nodes!(root)::Int
    nfix = 0
    seen = IdDict{Any, Nothing}()
    stack = Any[root]
    while !isempty(stack)
        x = pop!(stack)
        if x isa AbstractDict
            haskey(seen, x) && continue
            seen[x] = nothing
            if get(x, :tag, nothing) == "struct" && haskey(x, :type) && haskey(x, :data)
                t = x[:type]
                if t isa AbstractDict &&
                   get(t, :tag, nothing) == "datatype" &&
                   haskey(t, :name) &&
                   _bson_type_name_is_chain(t[:name]) &&
                   x[:data] isa AbstractVector &&
                   length(x[:data]) > 1
                    x[:data] = Any[Dict{Symbol, Any}(:tag => "tuple", :data => Any[x[:data]...])]
                    nfix += 1
                end
            end
            for v in values(x)
                if v isa AbstractDict || v isa AbstractVector
                    push!(stack, v)
                end
            end
        elseif x isa AbstractVector
            haskey(seen, x) && continue
            seen[x] = nothing
            for v in x
                if v isa AbstractDict || v isa AbstractVector
                    push!(stack, v)
                end
            end
        end
    end
    return nfix
end

function _bson_datatype_last_name(t)::Union{Nothing, String}
    t isa AbstractDict || return nothing
    get(t, :tag, nothing) == "datatype" || return nothing
    haskey(t, :name) || return nothing
    n = t[:name]
    (n isa AbstractVector || n isa Tuple) && !isempty(n) || return nothing
    return String(n[end])
end

"""Append flattened bitstype array payloads from a parsed BSON tree (DFS), skipping fixed embeddings."""
function _append_bson_trainable_arrays!(d, out::Vector{Float32}, skip_arrays::Bool)
    # Some BSON/Flux versions expose numeric arrays directly in the parsed tree
    # (instead of `:tag => "array"` nodes). Harvest those first.
    if d isa AbstractArray{<:AbstractFloat}
        skip_arrays || append!(out, vec(Float32.(d)))
        return nothing
    elseif d isa Tuple || d isa NamedTuple
        for x in d
            if x isa AbstractDict || x isa AbstractVector || x isa Tuple || x isa NamedTuple || x isa AbstractArray
                _append_bson_trainable_arrays!(x, out, skip_arrays)
            end
        end
        return nothing
    elseif d isa AbstractDict
        tag = get(d, :tag, nothing)
        if tag == "array" && !skip_arrays && haskey(d, :type) && haskey(d, :data) && haskey(d, :size)
            typ = d[:type]
            sz = Tuple(Int.(d[:size]))
            nbytes = prod(sz) * sizeof(typ)
            buf = d[:data]
            buf = buf isa Vector{UInt8} ? buf : Vector{UInt8}(buf)
            length(buf) == nbytes || return
            if typ === Float32
                append!(out, vec(reshape(reinterpret(Float32, buf), sz)))
            elseif typ === Float64
                tmp = vec(reshape(reinterpret(Float64, buf), sz))
                append!(out, Float32.(tmp))
            end
            return
        end
        if tag == "struct" && haskey(d, :data)
            nm = _bson_datatype_last_name(get(d, :type, nothing))
            child_skip =
                skip_arrays ||
                (nm !== nothing && nm in (
                    "SinWaveEmbedder",
                    "LatentWaveNormalization",
                    "FrequencyDomain",
                    "NonTrainableScale",
                    "AddEpsilon",
                    "LatentDynamics",
                    "LatentWillisDynamics",
                    "DesignSpace",
                    "Cylinders",
                    "AdjustablePositionScatterers",
                ))
            for x in d[:data]
                _append_bson_trainable_arrays!(x, out, child_skip)
            end
            return
        end
        if tag == "tuple" && haskey(d, :data)
            for x in d[:data]
                _append_bson_trainable_arrays!(x, out, skip_arrays)
            end
            return
        end
        for v in values(d)
            if v isa AbstractDict || v isa AbstractVector || v isa Tuple || v isa NamedTuple || v isa AbstractArray
                _append_bson_trainable_arrays!(v, out, skip_arrays)
            end
        end
    elseif d isa AbstractVector
        for x in d
            if x isa AbstractDict || x isa AbstractVector || x isa Tuple || x isa NamedTuple || x isa AbstractArray
                _append_bson_trainable_arrays!(x, out, skip_arrays)
            end
        end
    end
    return nothing
end

"""
Rebuild trainable weights from raw BSON when full `raise` fails (mpc-33873 / invalid struct allocation).
`template` must be CPU and match the checkpoint architecture (same hyperparameters as training).
"""
function graft_scattered_energy_weights_from_bson(template::ScatteredEnergyModel, path::String)
    raw = BSON.parse(path)
    haskey(raw, :model) || error("BSON file has no :model entry: $path")
    flat = Float32[]
    _append_bson_trainable_arrays!(raw[:model], flat, false)
    ps, re = Flux.destructure(cpu(template))
    length(flat) == length(ps) || error(
        "Checkpoint parameter length $(length(flat)) does not match freshly built model $(length(ps)). " *
        "Check that the model run folder name matches training (latent_gs, latent_elements, h, nfreq, …).",
    )
    copyto!(ps, flat)
    return re(ps)
end

"""
Load a `ScatteredEnergyModel` with BSON workarounds:
- Some Flux/BSON combinations fail `Chain` reconstruction (`invalid struct allocation`); we patch the
  parsed document so `Chain` layers are wrapped in a single tuple field before raising.
- Older checkpoints may expose one `mlp` decoder; duplicate to `mlp_left` / `mlp_right`.
- If BSON `raise` still fails, pass `template_supplier` (zero-arg, returns CPU `ScatteredEnergyModel`);
  we then graft flat weights from BSON (`graft_scattered_energy_weights_from_bson`).
"""
function load_scattered_energy_model_compat(path::String; template_supplier = nothing)
    try
        return load_scattered_energy_model(path)
    catch err
        raw = BSON.parse(path)
        nfix = _patch_flux_chain_struct_nodes!(raw)
        nfix > 0 &&
            @warn "Patched $nfix Flux.Chain BSON node(s) for deserialization (flattened layer list)."
        try
            m = BSON.raise_recursive(raw, Main)[:model]
            if hasproperty(m, :mlp_left) && hasproperty(m, :mlp_right)
                return m
            end
            if hasproperty(m, :mlp) &&
               hasproperty(m, :wave_encoder) &&
               hasproperty(m, :design_encoder) &&
               hasproperty(m, :latent_dim) &&
               hasproperty(m, :iter) &&
               hasproperty(m, :design_space)
                @warn "Legacy single-decoder checkpoint detected; duplicating decoder for left/right compatibility."
                mlp_left = getproperty(m, :mlp)
                mlp_right = deepcopy(mlp_left)
                return ScatteredEnergyModel(
                    getproperty(m, :wave_encoder),
                    getproperty(m, :design_encoder),
                    getproperty(m, :latent_dim),
                    getproperty(m, :iter),
                    getproperty(m, :design_space),
                    mlp_left,
                    mlp_right,
                )
            end
            error("Loaded BSON model has unexpected fields (no mlp_left/mlp_right or legacy mlp).")
        catch err2
            template_supplier === nothing && rethrow(err2)
            @warn "BSON.raise_recursive failed ($(typeof(err2))); grafting weights onto a fresh CPU template." exception =
                (err2, catch_backtrace())
            tpl = template_supplier()::ScatteredEnergyModel
            return graft_scattered_energy_weights_from_bson(tpl, path)
        end
    end
end

mutable struct CustomRecur{T,S}
    cell::T
    state::S
end

function (m::CustomRecur)(x...)
    m.state, y = m.cell(m.state, x...)
    return y
end

Flux.@functor CustomRecur
trainable(a::CustomRecur) = (; cell = a.cell)

"""
Inputs to this function are the latent state containing displacement, velocity and force fields
and also the c_dc which is the current design state and the rate at which the design changes.
"""
function (model::ScatteredEnergyModel)(latent_state::AbstractArray{Float32, 3}, c_dc::AbstractArray{Float32, 3}, t::AbstractMatrix{Float32})
    zi = hcat(latent_state, c_dc)
    z = model.iter(zi, t)

    ## last two fields are always wavespeed fields. c and dc
    next_latent_state = z[:, 1:end-2, :, end] ## (features x fields x batch x sequence)
    return (next_latent_state, z)
end

function preprocess_times(t::AbstractMatrix{Float32})
    return t[:, :, :]
end

function preprocess_times(t::Vector{<: AbstractMatrix{Float32}})
    return cat(t..., dims = 3)
end

"""
Propagates the latent solutions batchwise. Outputs a tensor: (elements x fields x sequence x batch)
"""
function generate_latent_solution(model::ScatteredEnergyModel, s, a, t)

    ## uvf is a tensor of shape (elements x fields x batch)
    # uvf = model.wave_encoder(s)
    uvf = encode_wave(model, s)

    ## c_dc is a tensor of shape (elements x sequence x 2 x batch)
    ## the first of the third dimention is the starting wavespeed field
    ## the second of the third dimention is the time derivative of the starting wavespeed field
    c_dc = build_wavespeed_fields(model.design_encoder(s, a))

    ## times are a stack of (timesteps x sequence x batch)
    t = preprocess_times(t)

    recur = CustomRecur(model, uvf)

    z = flatten_repeated_last_dim(
        cat(
            [recur(c_dc[:, i, :, :], t[:, i, :]) for i in axes(c_dc, 2)]..., 
            dims = 5)
            )

    return permutedims(z, (1, 2, 4, 3))
end

function (model::ScatteredEnergyModel)(
        s::Union{WaveEnvState, Vector{WaveEnvState}}, 
        a::Union{
            DesignSequence, 
            Vector{<: DesignSequence}},
        t::Union{
            <: AbstractMatrix{Float32}, 
            Vector{<: AbstractMatrix{Float32}}})

    z = generate_latent_solution(model, s, a, t)

    return decode_signal(model, z)
    # return model.mlp(z)
end

function plot_latent_simulation_and_scattered_energy!(model::ScatteredEnergyModel, tspan::Vector, z::Array{Float32, 3}, sigma_pred::Vector, sigma_true::Vector; path::String)

    dim = cpu(model.latent_dim)

    fig = Figure(resolution = (1920, 1080), fontsize = 30)
    z_grid = fig[1, 1] = GridLayout()

    ax1, hm1 = heatmap(z_grid[1, 1], dim.x, tspan, z[:, 2, :] .- z[:, 1, :], colormap = :ice)
    Colorbar(z_grid[1, 2], hm1)
    ax1.title = "Displacement"
    ax1.ylabel = "Time (s)"
    ax1.xticklabelsvisible = false
    ax1.xticksvisible = false

    ax2, hm2 = heatmap(z_grid[1, 3], dim.x, tspan, z[:, 4, :] .- z[:, 3, :], colormap = :ice)
    Colorbar(z_grid[1, 4], hm2)
    ax2.title = "Velocity"
    ax2.xticklabelsvisible = false
    ax2.xticksvisible = false
    ax2.yticklabelsvisible = false
    ax2.yticksvisible = false

    ax3, hm3 = heatmap(z_grid[2, 1], dim.x, tspan, z[:, 5, :], colormap = :ice, colorrange = (-1.0, 1.0))
    Colorbar(z_grid[2, 2], hm3)
    ax3.title = "Force"
    ax3.xlabel = "Distance (m)"
    ax3.ylabel = "Time (s)"

    ax4, hm4 = heatmap(z_grid[2, 3], dim.x, tspan, z[:, 6, :], colormap = :ice, colorrange = (0.0, 1.2))
    Colorbar(z_grid[2, 4], hm4)
    ax4.title = "Wave Speed"
    ax4.xlabel = "Distance (m)"
    ax4.yticklabelsvisible = false
    ax4.yticksvisible = false

    p_grid = fig[1, 2] = GridLayout()
    p_axis = Axis(p_grid[1, 1], title = "Prediction of Scattered Energy Versus Ground Truth", xlabel = "Time (s)", ylabel = "Scattered Energy (σ)")
    lines!(p_axis, tspan, sigma_true, color = :blue, label = "True")
    lines!(p_axis, tspan, sigma_pred, color = :orange, label = "Predicted")
    axislegend(p_axis, position = :rb)
    save(path, fig)
end

function visualize!(model, s::WaveEnvState, a::Vector{<: AbstractDesign}, tspan::AbstractMatrix, sigma::AbstractMatrix; path::String, render::Bool = false)
    z = generate_latent_solution(model, s, a, tspan)
    
    tspan = cpu(flatten_repeated_last_dim(tspan))
    sigma_pred = vec(cpu(model.mlp_left(z[:, :, :, [1]])))
    sigma_true = cpu(flatten_repeated_last_dim(sigma))

    plot_latent_simulation_and_scattered_energy!(model, tspan, cpu(z[:, :, :, 1]), sigma_pred, sigma_true, path = joinpath(path, "latent.png"))

    z_sc = cpu(z[:, 2, :] .- z[:, 1, :])
    
    if render
        render!(cpu(model.latent_dim), z_sc, path = joinpath(path, "vid.mp4"))
    end

    return nothing
end

"""
    train_loop(model; loss_func, train_loader, val_loader, ...)

Each epoch runs up to `train_steps` / `val_steps` batches from the loaders.

**Learning rate:** epoch 1 uses the learning rate from `Optimisers.setup(Adam(lr), ...)`.
For epoch ≥ 2, at the **start** of the epoch we apply `Optimisers.adjust` with
`lr * decay_rate^(epoch-1)`, which matches the previous behavior of adjusting with
`lr * decay_rate^i` at the **end** of epoch `i`.

**Fixes:** validation inner loop no longer shadowed the epoch counter; train/val means
average only the batch losses actually computed (safe if a loader yields fewer batches
than `train_steps` / `val_steps`).
"""
function train_loop(
        model::ScatteredEnergyModel;
        loss_func::Function,
        train_steps::Int,
        train_loader::DataLoader,
        val_steps::Int,
        val_loader::DataLoader,
        epochs::Int,
        lr::AbstractFloat,
        decay_rate::Float32,
        evaluation_samples::Int,
        checkpoint_every::Int,
        path::String,
        opt)

    opt_state = Optimisers.setup(opt, model)
    metrics = Dict(:train_loss => Vector{Float32}(), :val_loss => Vector{Float32}())
    lr_f = Float32(lr)

    for epoch in 1:epochs
        if epoch > 1
            epoch_lr = lr_f * (decay_rate ^ (epoch - 1))
            opt_state = Optimisers.adjust(opt_state, epoch_lr)
        end

        train_losses = Float32[]
        trainmode!(model)

        for (j, batch) in enumerate(train_loader)
            print("#")
            states, actions, tspans, targets = if CUDA.functional()
                transfer_to_gpu(batch)
            else
                batch
            end

            y = if length(targets) > 0 && size(targets[1], 1) == 2
                wt = willis_targets_scaled_batch(targets, tspans)
                wt === nothing && error("willis_targets_scaled_batch returned nothing; expected 2-row Willis signals.")
                wt
            else
                flatten_repeated_last_dim(targets)
            end

            if epoch == 1 && j == 1
                y_cpu = cpu(y)
                println(
                    "\n[Train] target y: size=$(size(y_cpu)), mean(|y|)=",
                    sum(abs.(y_cpu)) / max(1, length(y_cpu)),
                    ", max(|y|)=", maximum(abs.(y_cpu)),
                )
            end

            loss, back = Flux.pullback(m -> loss_func(m(states, actions, tspans), y), model)
            gs = back(one(loss))[1]
            push!(train_losses, Float32(loss))
            opt_state, model = Optimisers.update(opt_state, model, gs)

            j >= train_steps && break
        end

        println("")
        n_train = length(train_losses)
        n_train == 0 && error("train_loader produced no batches; check DataLoader / dataset.")
        train_mean = mean(train_losses)
        push!(metrics[:train_loss], train_mean)

        epoch_path = mkpath(joinpath(path, "epoch_$epoch"))
        val_losses = Float32[]
        testmode!(model)

        eval_path = evaluation_samples > 0 ? mkpath(joinpath(epoch_path, "eval")) : ""

        viz_k = 1
        for (j, batch) in enumerate(val_loader)
            states, actions, tspans, targets = if CUDA.functional()
                transfer_to_gpu(batch)
            else
                batch
            end

            y = if length(targets) > 0 && size(targets[1], 1) == 2
                wt = willis_targets_scaled_batch(targets, tspans)
                wt === nothing && error("willis_targets_scaled_batch returned nothing; expected 2-row Willis signals.")
                wt
            else
                flatten_repeated_last_dim(targets)
            end

            loss = loss_func(model(states, actions, tspans), y)
            push!(val_losses, Float32(loss))

            if viz_k <= evaluation_samples
                for (_, (s, a, tspan, target)) in enumerate(zip(states, actions, tspans, targets))
                    sigma_viz = if size(target, 1) == 2
                        target[1:1, :] .- target[2:2, :]
                    else
                        target
                    end
                    @time visualize!(model, s, a, tspan, sigma_viz, path = mkpath(joinpath(eval_path, "$viz_k")))
                    viz_k += 1
                    viz_k > evaluation_samples && break
                end
            end

            j >= val_steps && break
        end

        n_val = length(val_losses)
        n_val == 0 && error("val_loader produced no batches; check DataLoader / dataset.")
        val_mean = mean(val_losses)
        push!(metrics[:val_loss], val_mean)

        fig = Figure()
        ax = Axis(fig[1, 1], title = "Loss History", xlabel = "Epoch", ylabel = "Loss Value")
        lines!(ax, metrics[:train_loss], color = :blue, label = "Train")
        lines!(ax, metrics[:val_loss], color = :orange, label = "Val")
        axislegend(ax)
        save(joinpath(epoch_path, "loss.png"), fig)

        cur_lr = epoch == 1 ? lr_f : lr_f * (decay_rate ^ (epoch - 1))
        println(
            "Epoch: $epoch  lr=$(round(cur_lr, sigdigits=6))  Train: $train_mean ($n_train batches)  Val: $val_mean ($n_val batches)",
        )

        if epoch % checkpoint_every == 0 || epoch == epochs
            println("Checkpointing")
            BSON.bson(joinpath(epoch_path, "model.bson"), model = cpu(model))
            BSON.bson(joinpath(epoch_path, "opt_state.bson"), opt_state = cpu(opt_state))
        end
    end

    return metrics
end

function overfit(
        model::ScatteredEnergyModel, 
        s::Union{WaveEnvState, Vector{WaveEnvState}},
        a::Union{DesignSequence, Vector{<: DesignSequence}},
        t::Union{AbstractMatrix{Float32}, Vector{ <: AbstractMatrix{Float32}}}, 
        sigma::Union{AbstractMatrix{Float32}, Vector{ <: AbstractMatrix{Float32}}},
        n::Int; 
        opt,
        path::String = "")

    y = flatten_repeated_last_dim(sigma)
    opt_state = Optimisers.setup(opt, model)

    trainmode!(model)

    for i in 1:n

        loss, back = Flux.pullback(m -> Flux.mse(m(s, a), y), model)
        gs = back(one(loss))[1]
        println("Update: $i, Loss: $loss")
        opt_state, model = Optimisers.update(opt_state, model, gs)
    end

    testmode!(model)

    visualize!(model, s[1], a[1], t[1], sigma[1], path = mkpath("1"))
    visualize!(model, s[2], a[2], t[2], sigma[2], path = mkpath("2"))
    visualize!(model, s[3], a[3], t[3], sigma[3], path = mkpath("3"))
    return model
end

function build_mlp_decoder(latent_elements::Int, h_size::Int, activation::Function)
    return Chain(
        Dense(4 * latent_elements, h_size, activation),
        Dense(h_size, h_size, activation),
        Dense(h_size, h_size, activation),
        Dense(h_size, h_size, activation),
        Dense(h_size, h_size, activation),
        Dense(h_size, 1),
        flatten
    )
end

function build_scattered_wave_decoder(latent_elements::Int, h_size::Int, k_size::Int, activation::Function)
    return Chain(

        x -> vcat(
            x[:, 2, :, :] .- x[:, 1, :, :], 
            x[:, 4, :, :] .- x[:, 3, :, :],
            x[:, end-1, :, :]),

        x -> permutedims(x, (2, 1, 3)),

        x -> pad_reflect(x, (k_size - 1, 0)),
        Conv((k_size,), 3 * latent_elements => h_size, activation),

        x -> pad_reflect(x, (k_size - 1, 0)),
        Conv((k_size,), h_size => h_size, activation),

        x -> pad_reflect(x, (k_size - 1, 0)),
        Conv((k_size,), h_size => h_size, activation),

        x -> pad_reflect(x, (k_size - 1, 0)),
        Conv((k_size,), h_size => h_size, activation),

        x -> pad_reflect(x, (k_size - 1, 0)),
        Conv((k_size,), h_size => h_size, activation),

        Conv((1,), h_size => 1),
        # Physical constraint: focal scattered-energy signal is nonnegative.
        x -> softplus.(x),
        # Flux.flatten
    )
end