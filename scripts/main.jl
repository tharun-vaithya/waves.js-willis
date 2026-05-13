# =============================================================================
# Willis training — learns 2-channel focal scattered energy from `WillisData`
# =============================================================================
#
# Default dataset: fully adjustable, M=4, Ka=2, freq≈243.666 (defaults in scripts/data.jl).
#   Or explicitly:  julia --project=. scripts/data.jl
#   Slurm:          sbatch scripts/data_fully_adjustable_n4.sh
#   <WAVES_DATA_PATH>/<WAVES_DATASET_NAME>/episodes/env.bson
#   and episode1 … episodeN / episode.bson
#
# Targets and loss match `predictions.jl` / `evaluate_willis.jl`:
#   - `willis_focal_loss` on scaled L/R focal signals (`WILLIS_ASYMMETRY_SCALE` in improved_model.jl)
#   - same `horizon` as evaluation (set `WAVES_HORIZON` everywhere, default 20)
#
# Optional environment variables:
#   WAVES_DATA_PATH, WAVES_DATASET_NAME
#   WAVES_TRAIN_DEVICE          — GPU index for Flux.device! only (no explicit CUDA.device!; friendlier on some A100/driver stacks)
#   WAVES_CPU_ONLY              — if 1, skip GPU (not default for this script)
#   WAVES_HORIZON               — sliding window for prepare_data (default 20)
#   WAVES_PML_WIDTH             — latent PML width; default 5.0 to match data.jl
#   WAVES_PML_SCALE             — default 10000.0
#   WAVES_DATA_EPISODE_COUNT    — declared max episode index; trailing episode*.bson much smaller than episode1 are auto-excluded (failed Slurm/export)
#   WAVES_NUM_TRAIN_EPISODES    — default (quality): DATA_COUNT - default val  |  fast: 80
#   WAVES_NUM_VAL_EPISODES      — default (quality): 52  |  fast: 10
#   WAVES_BATCHSIZE, WAVES_LR, WAVES_EPOCHS, WAVES_TRAIN_STEPS, WAVES_VAL_STEPS
#   WAVES_CHECKPOINT_EVERY, WAVES_LR_DECAY, WAVES_CLIP_NORM, WAVES_SEED, WAVES_H_SIZE
#
println("Importing Packages")
using BSON
using Flux
using Flux: flatten, destructure, Scale, Recur, DataLoader
using ReinforcementLearning
using FileIO
using CairoMakie
using Optimisers
using Random
using Statistics: mean, std
using CUDA
using Waves

Flux.CUDA.allowscalar(false)

# Select GPU *before* includes so no submodule triggers CUDA on the wrong device (avoids error 999 on some nodes/drivers).
const TRAIN_DEVICE_ID = parse(Int, get(ENV, "WAVES_TRAIN_DEVICE", "0"))
const FORCE_CPU_TRAIN = parse(Bool, get(ENV, "WAVES_CPU_ONLY", "0"))

function select_training_device!()
    if FORCE_CPU_TRAIN
        println(
            "[main.jl:",
            @__LINE__,
            "] WAVES_CPU_ONLY=1 — skipping Flux.device! (CPU training).",
        )
        return
    end
    if !CUDA.functional()
        error(
            "GPU training expected (set WAVES_CPU_ONLY=1 to force CPU) but CUDA.functional() is false.",
        )
    end
    try
        Flux.device!(TRAIN_DEVICE_ID)
    catch e
        error(
            "Flux.device!($(TRAIN_DEVICE_ID)) failed: $e\n" *
            "Check Slurm GPU allocation (e.g. #SBATCH --gres=gpu:1), CUDA_VISIBLE_DEVICES, and WAVES_TRAIN_DEVICE.",
        )
    end
    println(
        "[main.jl:",
        @__LINE__,
        "] Flux GPU context: logical id=",
        TRAIN_DEVICE_ID,
        " (Flux.device! only; no CUDA.device! — use nvidia-smi / Slurm for hardware name)",
    )
    return
end

select_training_device!()

include("improved_model.jl")
include("plot.jl")
include("willis.jl")

# --- paths & dataset (must match scripts/data.jl output) ---
const STORAGE_PATH = get(ENV, "WAVES_DATA_PATH", joinpath(@__DIR__, "..", "scratch", "data"))
# Folder under WAVES_DATA_PATH (default: repo scratch/data) — must match scripts/data.jl output:
#   fully_adjustable_rmin=0.25_rmax=1.5_n=4_freq=243.66621_Ka=2.0_non_overlap=true
const DEFAULT_DATASET_NAME =
    "fully_adjustable_rmin=0.25_rmax=1.5_n=6_freq=243.66621_Ka=2.0_non_overlap=true"

main_path = joinpath(STORAGE_PATH, get(ENV, "WAVES_DATASET_NAME", DEFAULT_DATASET_NAME))
data_path = joinpath(main_path, "episodes")
env_bson = joinpath(data_path, "env.bson")

"""Use episodes `1:N` where each `episode.bson` exists and is not tiny vs `episode1` (truncated BSON → EOFError). Only the trailing index may be auto-dropped; a bad middle file is an error."""
function effective_bson_episode_span(data_path::String, declared::Int)::Int
    ref_path = joinpath(data_path, "episode1", "episode.bson")
    isfile(ref_path) || return 0
    ref_sz = filesize(ref_path)
    ref_sz == 0 && return 0
    for ep in 1:declared
        p = joinpath(data_path, "episode$ep", "episode.bson")
        if !isfile(p)
            ep == 1 && error("episode1 missing at $ref_path")
            @warn "Missing $p; using episodes 1:$(ep - 1) (declared=$declared)."
            return ep - 1
        end
        sz = filesize(p)
        if sz == 0 || sz < div(ref_sz, 2)
            if ep == declared
                @warn "Episode $ep BSON looks truncated ($(div(sz, 1_048_576)) MiB vs ~$(div(ref_sz, 1_048_576)) MiB for episode1). " *
                    "Using episodes 1:$(ep - 1). Regenerate with scripts/data.jl or delete $p."
                return ep - 1
            else
                error(
                    "Episode $ep BSON looks corrupt ($(sz) bytes vs $(ref_sz) for episode1). Fix or regenerate: $p",
                )
            end
        end
    end
    return declared
end

if !isfile(env_bson)
    error(
        "Dataset not found. Run data generation first:\n" *
        "  julia --project=. scripts/data.jl\n" *
        "Expected env at: $(env_bson)",
    )
end

Random.seed!(parse(Int, get(ENV, "WAVES_SEED", "42")))
if !FORCE_CPU_TRAIN && CUDA.functional()
    try
        CUDA.seed!(parse(Int, get(ENV, "WAVES_SEED", "42")))
    catch
    end
end

println("Loading Willis Environment")
env = FORCE_CPU_TRAIN ? cpu(BSON.load(env_bson)[:env]) : gpu(BSON.load(env_bson)[:env])
dim = cpu(env.dim)

"""Number of cylinders in design_space.low (Cylinders or wrapped)."""
function _count_scatterers(ds)
    low = ds.low
    pos = low isa Cylinders ? low.pos : low.cylinders.pos
    return size(cpu(pos), 1)
end

expected_M = parse(Int, get(ENV, "WAVES_EXPECT_NUM_SCATTERERS", "6"))
n_cyl = _count_scatterers(env.design_space)
if n_cyl != expected_M
    error(
        "env.bson has M=$n_cyl cylinders but WAVES_EXPECT_NUM_SCATTERERS=$expected_M. " *
        "Wrong dataset — regenerate with scripts/data.jl or set WAVES_DATASET_NAME to the correct folder.",
    )
end
freq_env = env.dynamics.source¹.freq
freq_ref = let
    ka = parse(Float32, get(ENV, "WAVES_EXPECT_KA", "2.0"))
    ur = parse(Float32, get(ENV, "WAVES_EXPECT_UNIFORM_RADIUS", "2.0"))
    c = parse(Float64, get(ENV, "WAVES_EXPECT_SOUND_SPEED", "1531.0"))
    Float32((ka / ur * c) / (2π))
end
if abs(freq_env - freq_ref) > Float32(0.05)
    @warn "Source freq in env ($freq_env) differs from expected Ka/reference formula ($freq_ref). " *
        "Training may be misaligned with data generation (check Ka, WAVES_UNIFORM_RADIUS, c)."
end

reset!(env)
policy = RandomDesignPolicy(action_space(env))

# --- training hyperparameters (keep in sync with predictions.jl / evaluate_willis.jl / mpc.jl) ---
const HORIZON = parse(Int, get(ENV, "WAVES_HORIZON", "20"))
# FAST: smaller model & subsampled windows for quick experiments. Default OFF for quality (MPC-ready).
const FAST_MODE = lowercase(get(ENV, "WAVES_FAST_DEADLINE_MODE", "0")) in ("1", "true", "yes")

nfreq = parse(Int, get(ENV, "WAVES_NFREQ", FAST_MODE ? "128" : "200"))
h_size = parse(Int, get(ENV, "WAVES_H_SIZE", FAST_MODE ? "192" : "256"))
activation = leakyrelu
latent_grid_size = parse(Float32, get(ENV, "WAVES_LATENT_GRID_SIZE", "20.0"))
latent_elements = parse(Int, get(ENV, "WAVES_LATENT_ELEMENTS", FAST_MODE ? "384" : "512"))

batchsize = parse(Int, get(ENV, "WAVES_BATCHSIZE", FAST_MODE ? "12" : "8"))
# Fully adjustable n=4: default 412 declared; if the last BSON is truncated, effective count drops (e.g. 411).
data_episode_declared = parse(Int, get(ENV, "WAVES_DATA_EPISODE_COUNT", "412"))
const DATA_EPISODE_COUNT = effective_bson_episode_span(data_path, data_episode_declared)
const DEFAULT_QUALITY_VAL_EPISODES = parse(Int, get(ENV, "WAVES_DEFAULT_VAL_EPISODES", "52"))
default_train_quality = max(1, DATA_EPISODE_COUNT - DEFAULT_QUALITY_VAL_EPISODES)
num_train_episodes = parse(
    Int,
    get(ENV, "WAVES_NUM_TRAIN_EPISODES", FAST_MODE ? "80" : string(default_train_quality)),
)
num_val_episodes = parse(
    Int,
    get(ENV, "WAVES_NUM_VAL_EPISODES", FAST_MODE ? "10" : string(DEFAULT_QUALITY_VAL_EPISODES)),
)
# More batches per epoch → stabler gradients; more val batches → val loss tracks generalization better
train_steps = parse(Int, get(ENV, "WAVES_TRAIN_STEPS", FAST_MODE ? "20" : "32"))
val_steps = parse(Int, get(ENV, "WAVES_VAL_STEPS", FAST_MODE ? "6" : "12"))

# Latent PML: match data.jl defaults unless overridden (data.jl uses WAVES_PML_WIDTH default 5)
pml_width = parse(Float32, get(ENV, "WAVES_PML_WIDTH", "5.0"))
pml_scale = parse(Float32, get(ENV, "WAVES_PML_SCALE", "10000.0"))

# Slightly stronger LR in fast mode reaches useful predictions sooner.
lr = parse(Float64, get(ENV, "WAVES_LEARNING_RATE", FAST_MODE ? "1.2e-4" : "8e-5"))
decay_rate = parse(Float32, get(ENV, "WAVES_LR_DECAY", FAST_MODE ? "0.9990" : "0.9993"))
k_size = 2
epochs = parse(Int, get(ENV, "WAVES_EPOCHS", FAST_MODE ? "220" : "720"))
checkpoint_every = parse(Int, get(ENV, "WAVES_CHECKPOINT_EVERY", FAST_MODE ? "2" : "4"))
clip_norm = parse(Float32, get(ENV, "WAVES_CLIP_NORM", "1.0"))
# Quality mode: more asymmetric/informative windows per episode; fast mode keeps a small cap for RAM.
_default_max_win_train = FAST_MODE ? 20 : 56
_default_max_win_val = FAST_MODE ? 20 : 56
max_windows_train_episode = parse(
    Int,
    get(ENV, "WAVES_MAX_WINDOWS_PER_TRAIN_EPISODE", string(_default_max_win_train)),
)
max_windows_val_episode = parse(
    Int,
    get(ENV, "WAVES_MAX_WINDOWS_PER_VAL_EPISODE", string(_default_max_win_val)),
)

steps = train_steps

println("=== Willis training config ===")
println("  dataset: ", main_path)
println("  device: ", TRAIN_DEVICE_ID, "  |  horizon: ", HORIZON, " (set WAVES_HORIZON for predictions/eval)")
println("  fast deadline mode: ", FAST_MODE)
println(
    "  train/val episodes: ",
    num_train_episodes,
    " / ",
    num_val_episodes,
    "  (episodes on disk: ",
    DATA_EPISODE_COUNT,
    data_episode_declared == DATA_EPISODE_COUNT ? "" : ", declared $(data_episode_declared) — truncated tail excluded",
    ")  |  batchsize: ",
    batchsize,
)
println("  latent: gs=", latent_grid_size, " el=", latent_elements, "  h_size=", h_size)
println("  pml_width=", pml_width, " pml_scale=", pml_scale, "  |  lr=", lr, " decay=", decay_rate, " clip=", clip_norm)
println("  windows/episode (train,val): ", max_windows_train_episode, ", ", max_windows_val_episode, "  (0 means all)")
println("  scatterers M=$n_cyl (checked)  |  source freq (env): ", freq_env, "  (ref Ka=2, r=2: ", freq_ref, ")")
println("==============================")

total_needed = num_train_episodes + num_val_episodes
if total_needed > DATA_EPISODE_COUNT
    error(
        "train+val episodes ($total_needed) exceed WAVES_DATA_EPISODE_COUNT=$DATA_EPISODE_COUNT. " *
        "Lower WAVES_NUM_TRAIN_EPISODES / WAVES_NUM_VAL_EPISODES or raise WAVES_DATA_EPISODE_COUNT if you added data.",
    )
end
for ep_i in 1:total_needed
    ep_file = joinpath(data_path, "episode$ep_i", "episode.bson")
    if !isfile(ep_file)
        error(
            "Missing episode file: $ep_file\n" *
            "Generate at least $total_needed episodes (see WAVES_NUM_EPISODES in scripts/data.jl).",
        )
    end
end

MODEL_PATH = mkpath(
    joinpath(
        main_path,
        "models/RERUN/latent_gs=$(latent_grid_size)_latent_elements=$(latent_elements)_h=$(h_size)_horizon=$(HORIZON)_nfreq=$(nfreq)_pml=$(pml_scale)_lr=$(lr)_batchsize=$(batchsize)",
    ),
)
println("Model checkpoints: ", MODEL_PATH)

"""
Select top informative windows from one episode so training focuses on asymmetry-rich samples.
If `max_windows <= 0`, all windows are kept.
"""
function select_informative_windows(states, actions, tspans, signals, max_windows::Int)
    n = length(states)
    n == 0 && return (states, actions, tspans, signals)
    if max_windows <= 0 || max_windows >= n
        return (states, actions, tspans, signals)
    end

    scores = Vector{Float32}(undef, n)
    for i in 1:n
        sig = signals[i]
        diff = sig[1, :] .- sig[2, :]
        ad = abs.(diff)
        amp = max.(abs.(sig[1, :]), abs.(sig[2, :]))
        sstd = length(ad) > 1 ? std(ad) : 0.0f0
        # Prioritize L/R mismatch (asymmetry) and time-varying asymmetry; secondary: focal activity.
        scores[i] =
            1.4f0 * maximum(ad) +
            0.85f0 * mean(ad) +
            0.25f0 * sstd +
            0.18f0 * maximum(amp)
    end
    keep = sortperm(scores; rev = true)[1:max_windows]
    return (states[keep], actions[keep], tspans[keep], signals[keep])
end

"""
Load episode BSONs incrementally and keep only informative windows.
This avoids loading all episodes into RAM at once.
"""
function build_window_dataset(data_path::String, episode_indices::UnitRange{Int}, horizon::Int, max_windows_per_episode::Int)
    states_all = WaveEnvState[]
    actions_all = Vector{<:AbstractDesign}[]
    tspans_all = AbstractMatrix{Float32}[]
    signals_all = AbstractMatrix{Float32}[]

    for ep_i in episode_indices
        ep_file = joinpath(data_path, "episode$ep_i", "episode.bson")
        ep = try
            WillisData(path = ep_file)
        catch e
            error("BSON load failed for episode $ep_i: $ep_file\nUnderlying error: $e")
        end
        states, actions, tspans, signals = prepare_data(ep, horizon)
        states, actions, tspans, signals = select_informative_windows(states, actions, tspans, signals, max_windows_per_episode)
        append!(states_all, states)
        append!(actions_all, actions)
        append!(tspans_all, tspans)
        append!(signals_all, signals)
    end
    return (states_all, actions_all, tspans_all, signals_all)
end

println("Initializing Model Components")
latent_dim = OneDim(latent_grid_size, latent_elements)
wave_encoder = build_split_hypernet_wave_encoder(
    latent_dim = latent_dim,
    nfreq = nfreq,
    h_size = h_size,
    activation = activation,
)
design_encoder = HypernetDesignEncoder(
    env.design_space,
    action_space(env),
    nfreq,
    h_size,
    activation,
    latent_dim,
)
dynamics = LatentWillisDynamics(
    latent_dim,
    ambient_speed = env.dynamics.ambient_speed,
    freq = env.dynamics.source¹.freq,
    pml_width = pml_width,
    pml_scale = pml_scale,
)
iter = Integrator(runge_kutta, dynamics, 0.0f0, env.dt, env.integration_steps)
mlp_left = build_scattered_wave_decoder(latent_elements, h_size, k_size, activation)
mlp_right = build_scattered_wave_decoder(latent_elements, h_size, k_size, activation)
println("Constructing Model")
model = let m = ScatteredEnergyModel(wave_encoder, design_encoder, latent_dim, iter, env.design_space, mlp_left, mlp_right)
    FORCE_CPU_TRAIN ? cpu(m) : gpu(m)
end

println("Initializing DataLoaders (train episodes: $num_train_episodes, val episodes: $num_val_episodes)")
@time begin
    train_range = 1:num_train_episodes
    val_range = (num_train_episodes + 1):(num_train_episodes + num_val_episodes)
    train_windows = build_window_dataset(data_path, train_range, HORIZON, max_windows_train_episode)
    val_windows = build_window_dataset(data_path, val_range, HORIZON, max_windows_val_episode)
    println("  train windows: ", length(train_windows[1]), "  val windows: ", length(val_windows[1]))
    train_loader = DataLoader(
        train_windows,
        shuffle = true,
        batchsize = batchsize,
        partial = false,
    )
    val_loader = DataLoader(
        val_windows,
        shuffle = true,
        batchsize = batchsize,
        partial = false,
    )
end

opt = Optimisers.OptimiserChain(Optimisers.ClipNorm(clip_norm), Optimisers.Adam(lr))

println("Training (loss: willis_focal_loss — L/R + asymmetry + peak-weighted; see WILLIS_* weights in improved_model.jl)")
train_loop(
    model,
    loss_func = willis_focal_loss,
    train_steps = steps,
    val_steps = val_steps,
    train_loader = train_loader,
    val_loader = val_loader,
    epochs = epochs,
    lr = Float32(lr),
    decay_rate = decay_rate,
    evaluation_samples = 0,
    checkpoint_every = checkpoint_every,
    path = MODEL_PATH,
    opt = opt,
)
