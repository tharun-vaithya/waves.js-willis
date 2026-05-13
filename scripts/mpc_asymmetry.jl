# Willis MPC — random shooting to **maximize predicted asymmetry** (left − right focal signal).
# Layout mirrors the AEM/WaveEnv MPC style: top-level config, helpers, `log_message`, multi-run loop,
# and per-run BSON outputs (`mpc_*.bson`, `random_*.bson`, `zero_action_*.bson`).
#
# Run from repo root:  julia --project=. scripts/mpc_asymmetry.jl
# Or:  cd scripts && julia --project=.. mpc_asymmetry.jl

println("Loading packages")
using BSON
using Flux
using Flux: flatten, destructure, Scale, Recur, DataLoader
using ReinforcementLearning
using FileIO
using CairoMakie
using Optimisers
using Waves

Flux.CUDA.allowscalar(false)
dev = parse(Int, get(ENV, "CUDA_DEVICE", "0"))
Flux.device!(dev)
println("CUDA device: ", Flux.device())

include("improved_model.jl")
include("plot.jl")
include("willis.jl")

# --- action / time helpers (same as scripts/mpc.jl) ---

function build_action_sequence(policy::AbstractPolicy, env::AbstractEnv, horizon::Int)
    return [policy(env) for i in 1:horizon]
end

function build_action_sequence(policy::AbstractPolicy, env::AbstractEnv, horizon::Int, shots::Int)
    return [build_action_sequence(policy, env, horizon) for i in 1:shots]
end

function Waves.build_tspan(ti::Float32, dt::Float32, steps::Int, horizon::Int)
    tspans = []
    for i in 1:horizon
        tspan = build_tspan(ti, dt, steps)
        push!(tspans, tspan)
        ti = tspan[end]
    end
    return hcat(tspans...)
end

function Waves.build_tspan(ti::Float32, dt::Float32, steps::Int, horizon::Int, shots::Int)
    tspan = build_tspan(ti, dt, steps, horizon)
    return fill(tspan, shots)
end

struct RandomShooting <: AbstractPolicy
    policy::AbstractPolicy
    model::ScatteredEnergyModel
    horizon::Int
    shots::Int
    beta::Float32
end

function compute_action_penalty(a::DesignSequence)
    sum(sqrt.(sum(hcat(vec.(a)...) .^ 2, dims = 1)))
end

function compute_action_penalty(a::Vector{<:DesignSequence})
    f = _a -> hcat(vec.(_a)...)
    control_penalty = cat(map(f, a)..., dims = 3)
    return vec(sum(sqrt.(sum(control_penalty .^ 2, dims = 1)), dims = 2))
end

"""Penalty for scatterer overlap: sum of (min_dist - dist)^2 for pairs closer than r_i + r_j."""
function overlap_penalty(design::AdjustablePositionScatterers)
    pos = cpu(design.cylinders.pos)
    r = cpu(design.cylinders.r)
    n = size(pos, 1)
    penalty = 0.0f0
    for i in 1:(n - 1), j in (i + 1):n
        dx = pos[i, 1] - pos[j, 1]
        dy = pos[i, 2] - pos[j, 2]
        dist = sqrt(dx^2 + dy^2)
        min_dist = r[i] + r[j]
        if dist < min_dist
            penalty += (min_dist - dist)^2
        end
    end
    return penalty
end

function overlap_penalty(::AbstractDesign)
    return 0.0f0
end

# Minimize: -asymmetry + beta * action_penalty + λ_overlap * overlap  ⇒ maximize asymmetry
function (mpc::RandomShooting)(env::WillisEnv)
    λ_overlap = 1.0f3
    batch_size = 32

    s = gpu(fill(state(env), mpc.shots))
    a = gpu(build_action_sequence(mpc.policy, env, mpc.horizon, mpc.shots))
    t = gpu(build_tspan(time(env), env.dt, env.integration_steps, mpc.horizon, mpc.shots))

    n_batches = div(mpc.shots, batch_size)
    remaining = mpc.shots % batch_size
    pred_signals = []

    for i in 1:n_batches
        start_idx = (i - 1) * batch_size + 1
        end_idx = i * batch_size
        push!(pred_signals, mpc.model(s[start_idx:end_idx], a[start_idx:end_idx], t[start_idx:end_idx]))
    end
    if remaining > 0
        start_idx = n_batches * batch_size + 1
        push!(pred_signals, mpc.model(s[start_idx:end], a[start_idx:end], t[start_idx:end]))
    end

    pred_signal = hcat(pred_signals...)
    signal_total = vec(sum(pred_signal, dims = 1))

    s0 = state(env)
    start_design = cpu(s0.design)
    design_after_first = [env.design_space(start_design, cpu(a[i][1])) for i in 1:length(a)]
    overlap_costs = Float32[overlap_penalty(d) for d in design_after_first]

    cost = .-signal_total .+ mpc.beta * compute_action_penalty(a) .+ λ_overlap .* gpu(overlap_costs)
    idx = argmin(cost)
    return a[idx][1]
end

# --- baseline policy: no motion ---

struct ZeroDesignActionPolicy <: AbstractPolicy end

function (p::ZeroDesignActionPolicy)(env::AbstractEnv)
    return zero(rand(action_space(env)))
end

# --- set initial scatterer layout (after reset!) — same idea as willis_field_plot.jl ---

function set_willis_initial_design!(env::WillisEnv, design::AbstractDesign)
    d = cpu(design)
    if d isa AdjustablePositionScatterers
        d_c = AdjustablePositionScatterers(
            Cylinders(cpu(d.cylinders.pos), cpu(d.cylinders.r), cpu(d.cylinders.c)),
        )
    else
        d_c = d
    end
    env.dynamics = Waves.update_design(env.dynamics, DesignInterpolator(d_c))
    env.signal .*= 0.0f0
    return nothing
end

"""Collect a full rollout without calling `reset!` (caller controls initial design)."""
function collect_willis_episode(env::WillisEnv, policy::AbstractPolicy)
    states = WaveEnvState[]
    actions = AbstractDesign[]
    tspans = Vector{Float32}[]
    signals = Matrix{Float32}[]
    while !is_terminated(env)
        action = policy(env)
        push!(states, state(env))
        push!(actions, action)
        push!(tspans, build_tspan(env))
        env(action)
        push!(signals, cpu(env.signal))
    end
    return WillisData(states, actions, tspans, signals)
end

function create_willis_data(env::WillisEnv, policy::AbstractPolicy, output_path::AbstractString, title::AbstractString)
    ep = collect_willis_episode(env, policy)
    BSON.bson(
        output_path,
        states = ep.states,
        actions = ep.actions,
        tspans = ep.tspans,
        signals = ep.signals,
        title = title,
    )
    return output_path
end

function log_message(logpath, message)
    logfile = open(joinpath(logpath, "log.txt"), "a")
    println(logfile, message)
    close(logfile)
end

# ============================================================================
# Dataset & model paths (names aligned with scripts/mpc.jl and scripts/data.jl)
# ============================================================================

const STORAGE_PATH = get(ENV, "WAVES_DATA_PATH", joinpath(@__DIR__, "..", "scratch", "data"))
const DATASET_NAME = get(ENV, "WAVES_MPC_DATASET", "Positional_adjustment_radius=2.0_n=2_freq=121.83311_Ka=1.0_non_overlap=true")

main_path = joinpath(STORAGE_PATH, DATASET_NAME)
data_path = joinpath(main_path, "episodes")

latent_grid_size = 30.0f0
latent_elements = 700
horizon_train = 20
nfreq = 200
pml_scale = 10000.0f0
lr = 1e-4
batchsize = 16
MODEL_PATH = joinpath(
    main_path,
    "models/RERUN/latent_gs=$(latent_grid_size)_latent_elements=$(latent_elements)_horizon=$(horizon_train)_nfreq=$(nfreq)_pml=$(pml_scale)_lr=$(lr)_batchsize=$(batchsize)",
)
epoch_number = parse(Int, get(ENV, "WAVES_MPC_EPOCH", "400"))
willis_model_path = joinpath(MODEL_PATH, "epoch_$(epoch_number)/model.bson")

println("Loading Willis environment: ", data_path)
env_bson = joinpath(data_path, "env.bson")
if !isfile(env_bson)
    error("Dataset not found. Expected env at: $env_bson\nGenerate data with scripts/data.jl or set WAVES_DATA_PATH / WAVES_MPC_DATASET.")
end
env = gpu(BSON.load(env_bson)[:env])

println("Loading model: ", willis_model_path)
willis_model = gpu(load_scattered_energy_model(willis_model_path))
testmode!(willis_model)

policy = RandomDesignPolicy(action_space(env))
zero_policy = ZeroDesignActionPolicy()

# Output folder (similar to AEM script: descriptive tag + .mpc suffix)
run_tag = "asymmetry_epoch=$(epoch_number)_$(DATASET_NAME)"
output_folder = mkpath(joinpath(@__DIR__, "..", "scratch", "mpc_runs", run_tag * ".mpc"))
log_message(output_folder, "dataset: $(DATASET_NAME)\nmain_path: $(main_path)\nmodel: $(willis_model_path)\nCUDA_DEVICE=$(dev)")

# Reproducible initial scatterer layouts (optional cache)
runs = 6
positions_path = joinpath(output_folder, "positions.bson")
if isfile(positions_path)
    initial_positions = BSON.load(positions_path)[:pos]
else
    initial_positions = AbstractDesign[]
    for _ in 1:runs
        reset!(env)
        push!(initial_positions, cpu(env.dynamics.design(0.0f0)))
    end
    BSON.bson(positions_path, pos = initial_positions)
end

# MPC hyperparameters (prediction horizon / shots / action penalty)
for horizon in [20]
    shots = parse(Int, get(ENV, "WAVES_MPC_SHOTS", "256"))
    beta = parse(Float32, get(ENV, "WAVES_MPC_BETA", "1.0"))
    mpc = RandomShooting(policy, willis_model, horizon, shots, beta)

    env.actions = parse(Int, get(ENV, "WAVES_MPC_ACTIONS", "100"))
    log_message(
        output_folder,
        "horizon=$(horizon) shots=$(shots) beta=$(beta) env.actions=$(env.actions) batch_MPC=32",
    )

    for run_idx in 1:runs
        try
            init = initial_positions[run_idx]

            reset!(env)
            set_willis_initial_design!(env, init)
            @time create_willis_data(env, mpc, joinpath(output_folder, "mpc_$(run_idx).bson"), "MPC asymmetry (random shooting)")

            reset!(env)
            set_willis_initial_design!(env, init)
            @time create_willis_data(env, policy, joinpath(output_folder, "random_$(run_idx).bson"), "Random design actions")

            reset!(env)
            set_willis_initial_design!(env, init)
            @time create_willis_data(env, zero_policy, joinpath(output_folder, "zero_action_$(run_idx).bson"), "Zero actions (fixed initial design)")

            println("\n *** Finished run $(run_idx) / $(runs) ***\n")
        catch e
            println("Error on run $(run_idx): ", e)
            GC.gc()
        end
    end
end

println("Done. Outputs under: ", output_folder)
