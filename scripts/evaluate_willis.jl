# Evaluate Willis prediction model: compare predicted vs actual Willis signal
# to check whether the model is right.
#
# Usage:
#   julia --project=. scripts/evaluate_willis.jl
# Optional ENV:
#   WAVES_DATA_PATH, WAVES_DATASET_NAME, WAVES_MODEL_EPOCH (e.g. epoch_400), WAVES_CPU_ONLY=1,
#   WAVES_HORIZON — must match main.jl (default 20)
#
# Output: Primary metric matches training: `willis_focal_loss` (channel + asym + peak-weighted MSE
#         in scaled space). Also reports asymmetry (L−R) correlation in physical units for reference.

using BSON
using Flux
using Statistics  # for mean
using FileIO
using ReinforcementLearning
using Waves
using CUDA
using CairoMakie

include("improved_model.jl")
include("willis.jl")

env_flag(name::String; default::Bool = false) =
    lowercase(get(ENV, name, default ? "1" : "0")) in ("1", "true", "yes", "y", "on")

# Paths (override with ENV or edit)
#   WAVES_DATA_PATH      — scratch root (default: repo scratch/data)
#   WAVES_DATASET_NAME   — folder under WAVES_DATA_PATH (default: same as data.jl / main.jl)
#   WAVES_MODEL_EPOCH    — e.g. epoch_400 (must match a checkpoint under models/RERUN/.../)
const STORAGE_PATH = get(ENV, "WAVES_DATA_PATH", joinpath(@__DIR__, "..", "scratch", "data"))
const DEFAULT_DATASET_NAME = get(
    ENV,
    "WAVES_DATASET_NAME",
    "Positional_adjustment_radius=2.0_n=4_freq=243.66621_Ka=2.0_non_overlap=true",
)
const DEFAULT_MAIN_PATH = joinpath(STORAGE_PATH, DEFAULT_DATASET_NAME)
const DEFAULT_MODEL_EPOCH = get(ENV, "WAVES_MODEL_EPOCH", "epoch_80")
const HORIZON = parse(Int, get(ENV, "WAVES_HORIZON", "20"))
# Validation episodes when train=100, val=10 (episodes 101–110). Override e.g. 401:410 for older splits.
const EVAL_EPISODE_INDICES = let
    s = get(ENV, "WAVES_VAL_EPISODE_RANGE", "101:110")
    parts = split(s, ":")
    length(parts) == 2 || error("WAVES_VAL_EPISODE_RANGE must be like 101:110")
    parse(Int, parts[1]):parse(Int, parts[2])
end
const MODEL_RUN_DIR = get(ENV, "WAVES_MODEL_RUN_DIR", "")

# Force CPU even if GPU is available (e.g. set WAVES_CPU_ONLY=1 or CUDA_VISIBLE_DEVICES="")
const FORCE_CPU = env_flag("WAVES_CPU_ONLY"; default = false)

"""
    check_gpu_before_run(; device_id=0, force_cpu=false) -> (use_gpu::Bool, msg::String)

Run before main evaluation: verify CUDA is available, device can be selected, and a small
test allocation works. Returns (false, message) on any failure so caller can fall back to CPU.
"""
function check_gpu_before_run(; device_id::Int = 0, force_cpu::Bool = FORCE_CPU)
    if force_cpu
        return (false, "CPU requested (WAVES_CPU_ONLY=1 or force_cpu=true). Skipping GPU.")
    end
    if !CUDA.functional()
        return (false, "CUDA.functional() is false (no GPU or CUDA not usable). Using CPU.")
    end
    try
        Flux.device!(device_id)
    catch e
        return (false, "Flux.device!($device_id) failed: $e. Using CPU.")
    end
    dev_info = try
        d = CUDA.device()
        name = CUDA.name(d)
        mem = CUDA.totalmem(d)
        "GPU $device_id: $name, total memory: $(round(Int, mem / 2^30)) GiB"
    catch e
        "GPU device info unavailable: $e"
    end
    # Small test allocation and transfer to catch OOM / driver errors early
    try
        x = CUDA.zeros(Float32, 100, 100)
        y = sum(x)
        CUDA.synchronize()
    catch e
        return (false, "GPU test allocation failed: $e. Using CPU.")
    end
    return (true, "GPU OK. $dev_info")
end

function build_y_true_willis(targets, tspans)
    # Replicate the same target format as in train_loop (Willis branch)
    if length(targets) == 0 || size(targets[1], 1) != 2
        return nothing
    end
    horizon = size(tspans[1], 2)
    time_steps_per_seq = size(tspans[1], 1)
    signal_matrices = AbstractMatrix{Float32}[]
    for target in targets
        diff = vec(target[1, :] .- target[2, :])
        reshaped = reshape(diff, time_steps_per_seq, horizon)
        push!(signal_matrices, reshaped)
    end
    return flatten_repeated_last_dim(signal_matrices)
end

function evaluate_willis_model(;
    main_path::String = DEFAULT_MAIN_PATH,
    model_epoch::String = DEFAULT_MODEL_EPOCH,
    model_dir::Union{String,Nothing} = nothing,  # if set, full path to epoch folder parent (e.g. .../RERUN/latent_gs=...)
    horizon::Int = HORIZON,
    eval_episode_indices = EVAL_EPISODE_INDICES,
    device = CUDA.functional() ? gpu : cpu,  # use CPU when no GPU available
    save_plot::Bool = true,
    plot_path::Union{String,Nothing} = nothing,
)
    data_path = joinpath(main_path, "episodes")
    if model_dir !== nothing
        model_file = joinpath(model_dir, model_epoch, "model.bson")
    elseif !isempty(MODEL_RUN_DIR)
        model_file = joinpath(MODEL_RUN_DIR, model_epoch, "model.bson")
    else
        run_dir = joinpath(main_path, "models", "RERUN")
        subs = filter(isdir, [joinpath(run_dir, d) for d in readdir(run_dir)])
        model_base = if isempty(subs)
            run_dir
        else
            sort!(subs; by = d -> stat(d).mtime, rev = true)
            subs[1]
        end
        model_file = joinpath(model_base, model_epoch, "model.bson")
    end

    if !isfile(model_file)
        error("Model file not found: $model_file. Set model_epoch or paths.")
    end

    println("Loading env from ", joinpath(data_path, "env.bson"))
    env = BSON.load(joinpath(data_path, "env.bson"))[:env]
    env = device(env)
    dim = cpu(env.dim)
    reset!(env)

    println("Loading model from ", model_file)
    model = load_scattered_energy_model(model_file)
    model = device(model)
    Flux.testmode!(model)

    println("Loading evaluation episodes: $eval_episode_indices")
    eval_data = Vector{WillisData}([
        WillisData(path = joinpath(data_path, "episode$i", "episode.bson"))
        for i in eval_episode_indices
        if isfile(joinpath(data_path, "episode$i", "episode.bson"))
    ])
    if isempty(eval_data)
        error("No episodes found under $data_path for indices $eval_episode_indices")
    end

    (states_all, actions_all, tspans_all, signals_all) = prepare_data(eval_data, horizon)
    n_samples = length(states_all)

    total_focal_loss = 0.0f0
    n_focal_batches = 0

    total_mse = 0.0f0
    total_rel_l2 = 0.0f0
    total_corr_num = 0.0f0
    total_corr_denom_pred = 0.0f0
    total_corr_denom_true = 0.0f0
    n_done = 0

    # Process in small batches to avoid OOM
    batch_size = 8
    for start_idx in 1:batch_size:n_samples
        end_idx = min(start_idx + batch_size - 1, n_samples)
        states = states_all[start_idx:end_idx]
        actions = actions_all[start_idx:end_idx]
        tspans = tspans_all[start_idx:end_idx]
        targets = signals_all[start_idx:end_idx]

        if CUDA.functional()
            states = [transfer_to_gpu(s) for s in states]
            tspans = [CUDA.cu(t) for t in tspans]
            targets = [CUDA.cu(t) for t in targets]
        end

        y_scaled = willis_targets_scaled_batch(targets, tspans)
        if y_scaled === nothing
            continue
        end

        pred_lr = Base.invokelatest(model, states, actions, tspans)
        if size(pred_lr, 2) != 2
            @warn "Expected 2-channel Willis prediction (left/right), got $(size(pred_lr)); skipping batch"
            continue
        end

        # Same loss as training / validation (scaled space)
        focal = willis_focal_loss(cpu(pred_lr), cpu(y_scaled))
        total_focal_loss += focal
        n_focal_batches += 1

        # Supplementary: asymmetry in physical units (for intuition)
        y_true_asym = build_y_true_willis(targets, tspans)
        if y_true_asym !== nothing
            pred_lr_phys = cpu(pred_lr) ./ WILLIS_ASYMMETRY_SCALE
            y_true = cpu(y_true_asym)
            pred = view(pred_lr_phys, :, 1, :) .- view(pred_lr_phys, :, 2, :)
            diff = pred .- y_true
            mse = sum(diff .^ 2) / length(diff)
            n_done += size(pred, 2)
            total_mse += mse * size(pred, 2)
            nrm_true = sqrt(sum(y_true .^ 2)) + 1.0f-10
            rel_l2 = sqrt(sum(diff .^ 2)) / nrm_true
            total_rel_l2 += rel_l2
            for j in 1:size(pred, 2)
                p = vec(pred[:, j])
                t = vec(y_true[:, j])
                mp = mean(p)
                mt = mean(t)
                cp = sum((p .- mp) .^ 2)
                ct = sum((t .- mt) .^ 2)
                if cp > 1.0f-20 && ct > 1.0f-20
                    c = sum((p .- mp) .* (t .- mt)) / (sqrt(cp) * sqrt(ct))
                    total_corr_num += c
                    total_corr_denom_pred += 1.0f0
                    total_corr_denom_true += 1.0f0
                end
            end
        end
    end

    n_done = max(n_done, 1)
    mean_focal = n_focal_batches > 0 ? total_focal_loss / n_focal_batches : NaN
    mean_mse = total_mse / n_done
    mean_rel_l2 = total_rel_l2 / max(length(1:batch_size:n_samples), 1)
    mean_corr = total_corr_denom_pred > 0 ? total_corr_num / total_corr_denom_pred : NaN

    println("")
    println("========== Willis model evaluation ==========")
    println("  Episodes: $eval_episode_indices  (sequences: $n_samples)")
    println("  willis_focal_loss (same as train/val): ", mean_focal)
    println("  (ref) MSE asymmetry L−R (physical):   ", mean_mse)
    println("  (ref) Relative L2 (asymmetry):        ", mean_rel_l2)
    println("  (ref) Correlation (asymmetry):        ", mean_corr)
    println("=============================================")

    if save_plot && n_samples > 0
        # One plot: first sequence, predicted vs true
        s1 = length(states_all) >= 1 ? states_all[1] : nothing
        a1 = length(actions_all) >= 1 ? actions_all[1] : nothing
        t1 = length(tspans_all) >= 1 ? tspans_all[1] : nothing
        tg1 = length(signals_all) >= 1 ? signals_all[1] : nothing
        if s1 !== nothing && a1 !== nothing && t1 !== nothing && tg1 !== nothing
            try
                if CUDA.functional()
                    s1g = transfer_to_gpu(s1)
                    t1g = CUDA.cu(t1)
                    tg1g = CUDA.cu(tg1)
                else
                    s1g = s1
                    t1g = t1
                    tg1g = tg1
                end
                y1_true = build_y_true_willis([tg1g], [t1g])
                pred1 = Base.invokelatest(model, [s1g], [a1], [t1g])
                pred1p = cpu(pred1) ./ WILLIS_ASYMMETRY_SCALE
                asym_pred = vec(pred1p[:, 1, 1] .- pred1p[:, 2, 1])
                y1_true = vec(cpu(y1_true))
                t_flat = vec(cpu(flatten_repeated_last_dim(t1)))

                fig = Figure()
                ax = Axis(fig[1, 1], title = "Willis asymmetry (L−R): predicted vs true", xlabel = "Time (s)", ylabel = "Signal")
                lines!(ax, t_flat, y1_true, label = "True", color = :blue)
                lines!(ax, t_flat, asym_pred, label = "Predicted", color = :orange)
                axislegend(ax, position = :rb)
                out_path = plot_path !== nothing ? plot_path : joinpath(main_path, "evaluate_willis_pred_vs_true.png")
                save(out_path, fig)
                println("Saved plot: ", out_path)
            catch e
                @warn "Could not save plot: $e"
            end
        end
    end

    return (
        focal_loss = mean_focal,
        mse = mean_mse,
        rel_l2 = mean_rel_l2,
        correlation = mean_corr,
    )
end

# Run when script is executed
if abspath(PROGRAM_FILE) == @__FILE__
    println("========== GPU/CPU check (before evaluation) ==========")
    use_gpu, gpu_msg = check_gpu_before_run(device_id = 0, force_cpu = FORCE_CPU)
    println("  ", gpu_msg)
    if !use_gpu
        println("  Running evaluation on CPU.")
    end
    println("=======================================================")

    device = use_gpu ? gpu : cpu
    evaluate_willis_model(
        main_path = DEFAULT_MAIN_PATH,
        model_epoch = DEFAULT_MODEL_EPOCH,
        horizon = HORIZON,
        eval_episode_indices = EVAL_EPISODE_INDICES,
        device = device,
        save_plot = true,
    )
end
