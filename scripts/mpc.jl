println("Importing Packages")
using BSON
using Flux
using Flux: flatten, destructure, Scale, Recur, DataLoader
using ReinforcementLearning
using FileIO
using CairoMakie
using Optimisers
using Waves

Flux.CUDA.allowscalar(false)
include("improved_model.jl")
include("plot.jl")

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

function random_shooting(model::ScatteredEnergyModel, policy::AbstractPolicy, env::AbstractEnv, horizon::Int, shots::Int)
    s = state(env)
    states = gpu(fill(s, shots))
    actions = gpu(build_action_sequence(policy, env, horizon, shots))
    tspan = build_tspan(time(env), model.iter.dt, model.iter.steps, horizon)
    tspans = gpu(fill(tspan, shots))

    sigma_pred = model(states, actions, tspans)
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

function compute_action_penalty(a::Vector{<: DesignSequence})
    f = _a -> hcat(vec.(_a)...)
    control_penalty = cat(map(f, a)..., dims = 3)
    return vec(sum(sqrt.(sum(control_penalty .^ 2, dims = 1)), dims = 2))
end

function (mpc::RandomShooting)(env::WaveEnv)

    s = gpu(fill(state(env), mpc.shots))
    a = gpu(build_action_sequence(mpc.policy, env, mpc.horizon, mpc.shots))
    t = gpu(build_tspan(time(env), env.dt, env.integration_steps, mpc.horizon, mpc.shots))
    
    pred_sigma = mpc.model(s, a, t)
    cost = vec(sum(pred_sigma, dims = 1)) .+ mpc.beta * compute_action_penalty(a)
    idx = argmin(cost)
    return a[idx][1]
end

include("willis.jl")

"""Penalty for scatterer overlap: sum of (min_dist - dist)^2 for close pairs."""
function overlap_penalty(cyls::Cylinders)
    pos = cpu(cyls.pos)
    r = cpu(cyls.r)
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

overlap_penalty(design::AdjustablePositionScatterers) = overlap_penalty(design.cylinders)
overlap_penalty(design::AdjustableRadiiScatterers) = overlap_penalty(design.cylinders)

function (mpc::RandomShooting)(env::WillisEnv)
    s = gpu(fill(state(env), mpc.shots))
    a = gpu(build_action_sequence(mpc.policy, env, mpc.horizon, mpc.shots))
    t = gpu(build_tspan(time(env), env.dt, env.integration_steps, mpc.horizon, mpc.shots))

    # Smaller batches reduce peak VRAM usage during shot evaluation.
    batch_size = parse(Int, get(ENV, "WAVES_MPC_BATCH_SIZE", "16"))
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

    pred_signal = cat(pred_signals...; dims = 3)  # (time, channels, shots)
    size(pred_signal, 2) == 2 || error("Willis MPC expects 2 channels (left/right), got size=$(size(pred_signal))")

    # Explicit asymmetry objective:
    # maximize temporal L-R separation for each shot.
    left = pred_signal[:, 1, :]
    right = pred_signal[:, 2, :]
    pred_asym = left .- right
    asym_mode = lowercase(get(ENV, "WAVES_MPC_ASYM_MODE", "report"))
    ϵ = 1.0f-8
    asym_score = if asym_mode == "signed"
        # Signed asymmetry (could cancel over time if sign flips).
        vec(sum(pred_asym, dims = 1))
    elseif asym_mode == "squared"
        # Strongly rewards large asymmetry peaks.
        vec(sum(pred_asym .^ 2, dims = 1))
    elseif asym_mode == "hybrid"
        # Reward sustained separation and large peaks.
        asym_abs = abs.(pred_asym)
        temporal = vec(sum(asym_abs, dims = 1))
        peak = vec(maximum(asym_abs, dims = 1))
        peak_weight = parse(Float32, get(ENV, "WAVES_MPC_PEAK_WEIGHT", "2.0"))
        temporal .+ peak_weight .* peak
    elseif asym_mode == "report" || asym_mode == "all"
        # Match scalars in willis_mpc_metrics_report.txt / symmetry reports (same definitions as
        # willis_analysis_plot.jl `compute_symmetry_metrics`, evaluated on the *predicted* series).
        asym_abs = abs.(pred_asym)
        mean_abs = vec(mean(asym_abs, dims = 1))
        peak_abs = vec(maximum(asym_abs, dims = 1))
        mean_amp = vec(mean(0.5f0 .* (abs.(left) .+ abs.(right)), dims = 1))
        peak_amp = vec(maximum(max.(abs.(left), abs.(right)), dims = 1))
        ratio_mean = mean_abs ./ (mean_amp .+ ϵ)
        ratio_peak = peak_abs ./ (peak_amp .+ ϵ)
        # Bring O(1e-6) focal units up to O(1) so they compete with ratios ~ O(1).
        S = parse(Float32, get(ENV, "WAVES_MPC_REPORT_SCALE", "1.0e6"))
        w_ma = parse(Float32, get(ENV, "WAVES_MPC_W_MEAN_ABS", "1.0"))
        w_pa = parse(Float32, get(ENV, "WAVES_MPC_W_PEAK_ABS", "1.0"))
        w_mamp = parse(Float32, get(ENV, "WAVES_MPC_W_MEAN_AMP", "0.35"))
        w_pamp = parse(Float32, get(ENV, "WAVES_MPC_W_PEAK_AMP", "0.35"))
        w_rmu = parse(Float32, get(ENV, "WAVES_MPC_W_RATIO_MEAN", "3.0"))
        w_rpk = parse(Float32, get(ENV, "WAVES_MPC_W_RATIO_PEAK", "3.0"))
        S .* (w_ma .* mean_abs .+ w_pa .* peak_abs .+ w_mamp .* mean_amp .+ w_pamp .* peak_amp) .+
            w_rmu .* ratio_mean .+
            w_rpk .* ratio_peak
    else
        # abs mode: maximize |L-R| over time.
        vec(sum(abs.(pred_asym), dims = 1))
    end
    asym_gain = parse(Float32, get(ENV, "WAVES_MPC_ASYM_GAIN", "1.0"))

    s0 = state(env)
    start_design = cpu(s0.design)
    design_after_first = [env.design_space(start_design, cpu(a[i][1])) for i in 1:length(a)]
    overlap_costs = Float32[overlap_penalty(d) for d in design_after_first]
    λ_overlap = parse(Float32, get(ENV, "WAVES_MPC_OVERLAP_LAMBDA", "1000.0"))

    action_penalty = compute_action_penalty(a)
    overlap_penalty_vec = gpu(overlap_costs)
    if !(length(asym_score) == length(action_penalty) == length(overlap_penalty_vec))
        error(
            "MPC shape mismatch: asym_score=$(length(asym_score)), " *
            "action_penalty=$(length(action_penalty)), overlap=$(length(overlap_penalty_vec)), shots=$(mpc.shots)",
        )
    end

    cost = .-(asym_gain .* asym_score) .+ mpc.beta .* action_penalty .+ λ_overlap .* overlap_penalty_vec
    idx = argmin(cost)
    return a[idx][1]
end

const DEFAULT_DATASET_NAME =
    "fully_adjustable_rmin=0.25_rmax=1.5_n=4_freq=243.66621_Ka=2.0_non_overlap=true"

mpc_device = parse(Int, get(ENV, "WAVES_MPC_DEVICE", get(ENV, "WAVES_TRAIN_DEVICE", "0")))
Flux.device!(mpc_device)

const STORAGE_PATH = get(ENV, "WAVES_DATA_PATH", joinpath(@__DIR__, "..", "scratch", "data"))
main_path = joinpath(STORAGE_PATH, get(ENV, "WAVES_DATASET_NAME", DEFAULT_DATASET_NAME))
data_path = joinpath(main_path, "episodes")

function _epoch_num_from_dir(d::String)
    m = match(r"epoch_(\d+)", basename(d))
    m === nothing && return nothing
    return parse(Int, m.captures[1])
end

function pick_rerun_model_base(run_dir::String)
    isdir(run_dir) || return run_dir
    subs = filter(isdir, [joinpath(run_dir, x) for x in readdir(run_dir)])
    isempty(subs) && return run_dir
    sort!(subs; by = d -> stat(d).mtime, rev = true)
    return subs[1]
end

function resolve_model_path(model_base::String, requested_epoch::String; nearest::Bool = true, strict::Bool = false)
    requested = joinpath(model_base, requested_epoch, "model.bson")
    if isfile(requested)
        return (requested, requested_epoch, false)
    end
    strict && return ("", requested_epoch, false)

    epoch_dirs = filter(
        d -> startswith(basename(d), "epoch_") && isfile(joinpath(d, "model.bson")),
        [joinpath(model_base, d) for d in readdir(model_base)],
    )
    isempty(epoch_dirs) && return ("", requested_epoch, false)

    req = _epoch_num_from_dir(requested_epoch)
    if !nearest || req === nothing
        epoch_num(d) = something(_epoch_num_from_dir(d), -1)
        chosen_dir = sort(epoch_dirs; by = epoch_num)[end]
        chosen_epoch = basename(chosen_dir)
        return (joinpath(chosen_dir, "model.bson"), chosen_epoch, true)
    end

    best = first(
        sort(
            epoch_dirs,
            by = d -> (abs(something(_epoch_num_from_dir(d), 0) - req), -something(_epoch_num_from_dir(d), 0)),
        ),
    )
    alt = basename(best)
    return (joinpath(best, "model.bson"), alt, true)
end

const DEFAULT_MODEL_RUN_DIR = get(
    ENV,
    "WAVES_MPC_MODEL_RUN_DIR",
    "",
)
run_dir = joinpath(main_path, "models", "RERUN")
model_base = !isempty(DEFAULT_MODEL_RUN_DIR) ? DEFAULT_MODEL_RUN_DIR : pick_rerun_model_base(run_dir)
isdir(model_base) || error("MPC model run directory not found: $model_base")
epoch_number = parse(Int, get(ENV, "WAVES_MPC_EPOCH", "158"))
requested_epoch = "epoch_$(epoch_number)"
strict_epoch = lowercase(get(ENV, "WAVES_STRICT_EPOCH", "0")) in ("1", "true", "yes", "y", "on")
willis_model_path, resolved_epoch, fallback_used = resolve_model_path(
    model_base,
    requested_epoch;
    nearest = !strict_epoch,
    strict = strict_epoch,
)
isempty(willis_model_path) && error("MPC checkpoint not found under $model_base (requested $requested_epoch)")
fallback_used && @warn "Requested $requested_epoch not found under $model_base; using $resolved_epoch"

println("Loading Willis Environment")
env_bson = joinpath(data_path, "env.bson")
if !isfile(env_bson)
    error("Dataset not found. Run data generation first:\n  julia scripts/data.jl\nExpected env at: $env_bson")
end
env = gpu(BSON.load(env_bson)[:env])
reset!(env)
policy = RandomDesignPolicy(action_space(env))

println("Loading Willis Model")
println("Model path: $willis_model_path")
willis_model = gpu(load_scattered_energy_model_compat(willis_model_path))
testmode!(willis_model)
println("Model loaded successfully!")

println("Creating Random Shooting MPC Policy (continuous)")
println(
    "MPC asym mode: ",
    lowercase(get(ENV, "WAVES_MPC_ASYM_MODE", "report")),
    " (set WAVES_MPC_ASYM_MODE=hybrid|abs|squared|signed|report for alternatives)",
)
horizon = parse(Int, get(ENV, "WAVES_MPC_HORIZON", "36"))
beta = parse(Float32, get(ENV, "WAVES_MPC_BETA", "0.06"))
shots = parse(Int, get(ENV, "WAVES_MPC_SHOTS", "192"))
min_shots = parse(Int, get(ENV, "WAVES_MPC_MIN_SHOTS", "4"))
shots = max(shots, min_shots)

println("Running MPC Episode (this may take a while...)")
env.actions = parse(Int, get(ENV, "WAVES_MPC_ACTIONS", "60"))
episode = nothing
mpc = nothing
retry_on_oom = lowercase(get(ENV, "WAVES_MPC_RETRY_ON_OOM", "0")) in ("1", "true", "yes", "y", "on")
if !retry_on_oom
    # Default behavior: run once with the configured shots (no automatic retry loop).
    mpc = RandomShooting(policy, willis_model, horizon, shots, beta)
    episode = WillisData(mpc, env)
else
    let shots_local = shots
        while episode === nothing
            mpc_try = RandomShooting(policy, willis_model, horizon, shots_local, beta)
            try
                episode = WillisData(mpc_try, env)
                mpc = mpc_try
            catch e
                msg = sprint(showerror, e)
                is_oom = occursin("Out of GPU memory", msg) || occursin("CUDA", msg) && occursin("memory", lowercase(msg))
                if !is_oom || shots_local <= min_shots
                    rethrow(e)
                end
                new_shots = max(min_shots, shots_local ÷ 2)
                @warn "MPC OOM with shots=$shots_local. Retrying with shots=$new_shots (set WAVES_MPC_SHOTS / WAVES_MPC_MIN_SHOTS to control)." exception =
                    (e, catch_backtrace())
                shots_local = new_shots
                GC.gc()
                try
                    Flux.CUDA.reclaim()
                catch
                end
            end
        end
    end
end

println("Saving MPC episode")
save(episode, joinpath(main_path, "willis_mpc_episode.bson"))
println("MPC episode saved to: $(joinpath(main_path, "willis_mpc_episode.bson"))")

render_video = lowercase(get(ENV, "WAVES_MPC_RENDER_VIDEO", "0")) in ("1", "true", "yes", "y", "on")
if render_video
    println("Rendering video...")
    render!(mpc, env, path = joinpath(main_path, "willis_mpc_video_n=4.mp4"), seconds = env.actions * 0.08f0)
    println("Video saved to: $(joinpath(main_path, "willis_mpc_video_n=4.mp4"))")
else
    println("Skipping video render (set WAVES_MPC_RENDER_VIDEO=1 to enable).")
end
