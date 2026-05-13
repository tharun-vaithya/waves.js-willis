# Willis prediction plot for the same supervised target used in training:
# two-channel focal signals (left/right) and their asymmetry (left-right) vs time.
#
# Usage:
#   julia --project=. scripts/predictions.jl
# Optional ENV:
#   WAVES_DATA_PATH, WAVES_DATASET_NAME, WAVES_MODEL_EPOCH, WAVES_PRED_EPISODE,
#   WAVES_PRED_WINDOW — which sliding window from prepare_data (1 = first), default 1
#   WAVES_HORIZON, WAVES_MODEL_RUN_DIR, WAVES_STRICT_EPOCH
#   WAVES_ASYMMETRY_SCALE — must match training (improved_model.jl)
#
# Defaults below target latest positional M=4 training run:
#   dataset: Positional_adjustment_radius=2.0_n=4_freq=243.66621_Ka=2.0_non_overlap=true
#   epoch:   epoch_158
#   episode: 81

using Waves
using CairoMakie
using Flux
using Flux: cpu, gpu
using BSON
using CUDA
using FileIO

include("improved_model.jl")
include("willis.jl")

println("Loaded Packages")

env_flag(name::String; default::Bool = false) =
    lowercase(get(ENV, name, default ? "1" : "0")) in ("1", "true", "yes", "y", "on")

my_theme = Theme(fontsize = 34)
set_theme!(my_theme)

const STORAGE_PATH = get(ENV, "WAVES_DATA_PATH", joinpath(@__DIR__, "..", "scratch", "data"))
const DEFAULT_DATASET_NAME = get(
    ENV,
    "WAVES_DATASET_NAME",
    "Positional_adjustment_radius=2.0_n=4_freq=243.66621_Ka=2.0_non_overlap=true",
)
const DEFAULT_MODEL_EPOCH = get(ENV, "WAVES_MODEL_EPOCH", "epoch_158")
const PRED_EPISODE = parse(Int, get(ENV, "WAVES_PRED_EPISODE", "81"))
const HORIZON = parse(Int, get(ENV, "WAVES_HORIZON", "20"))
const PRED_WINDOW = parse(Int, get(ENV, "WAVES_PRED_WINDOW", "1"))

datasets = [DEFAULT_DATASET_NAME]
run_tuples = [(datasets[1], DEFAULT_MODEL_EPOCH)]

function _epoch_num_from_dir(d::String)
    m = match(r"epoch_(\d+)", basename(d))
    m === nothing && return nothing
    return parse(Int, m.captures[1])
end

"""Pick the training run directory under RERUN (newest mtime wins)."""
function pick_rerun_model_base(run_dir::String)
    isdir(run_dir) || return run_dir
    subs = filter(isdir, [joinpath(run_dir, x) for x in readdir(run_dir)])
    isempty(subs) && return run_dir
    sort!(subs; by = d -> stat(d).mtime, rev = true)
    return subs[1]
end

"""
Resolve `.../epoch_k/model.bson`. If missing and `nearest` is true, pick the checkpoint whose epoch
number is closest to the requested one.
If `strict` is true, do not substitute — caller should error.
"""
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
    if isempty(epoch_dirs)
        return ("", requested_epoch, false)
    end

    req = _epoch_num_from_dir(requested_epoch)
    if !nearest || req === nothing
        epoch_num(d) = something(_epoch_num_from_dir(d), -1)
        sorted = sort(epoch_dirs; by = epoch_num)
        chosen_dir = sorted[end]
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

const STRICT_EPOCH = env_flag("WAVES_STRICT_EPOCH"; default = false)
const MODEL_RUN_DIR = get(
    ENV,
    "WAVES_MODEL_RUN_DIR",
    joinpath(
        STORAGE_PATH,
        DEFAULT_DATASET_NAME,
        "models/RERUN/latent_gs=15.0_latent_elements=384_h=192_horizon=20_nfreq=128_pml=10000.0_lr=0.00012_batchsize=12",
    ),
)

for (dataset_name, model_epoch) in run_tuples
    DATA_PATH = joinpath(STORAGE_PATH, dataset_name)
    data_path = joinpath(DATA_PATH, "episodes")

    run_dir = joinpath(DATA_PATH, "models", "RERUN")
    model_base = if !isempty(MODEL_RUN_DIR)
        isdir(MODEL_RUN_DIR) || error("WAVES_MODEL_RUN_DIR is not a directory: $(MODEL_RUN_DIR)")
        MODEL_RUN_DIR
    else
        pick_rerun_model_base(run_dir)
    end
    nearest = !STRICT_EPOCH
    MODEL_PATH, resolved_epoch, fallback_used = resolve_model_path(
        model_base,
        model_epoch;
        nearest,
        strict = STRICT_EPOCH,
    )
    if isempty(MODEL_PATH)
        msg = "Checkpoint not found under $model_base (requested $model_epoch). " *
            "Copy the exact path from main.jl output or set WAVES_MODEL_RUN_DIR."
        STRICT_EPOCH ? error(msg) : (@warn(msg * " Skipping."); continue)
    end
    if fallback_used
        @warn "Requested $model_epoch not found under $model_base; using nearest saved checkpoint $resolved_epoch (set WAVES_STRICT_EPOCH=1 to error instead)."
    end

    model = load_scattered_energy_model(MODEL_PATH)
    model = CUDA.functional() ? gpu(model) : model
    Flux.testmode!(model)

    for episode_number in [PRED_EPISODE]
        ep_path = joinpath(data_path, "episode$episode_number", "episode.bson")
        if !isfile(ep_path)
            @warn "Episode not found: $ep_path; skipping."
            continue
        end

        ep = WillisData(path = ep_path)
        s, a, t, y = prepare_data(ep, HORIZON)
        n_win = length(s)
        if PRED_WINDOW < 1 || PRED_WINDOW > n_win
            error("WAVES_PRED_WINDOW=$PRED_WINDOW invalid for this episode (1..$n_win windows).")
        end

        state = s[PRED_WINDOW]
        actions = a[PRED_WINDOW]
        tspan = t[PRED_WINDOW]
        target = y[PRED_WINDOW]

        if CUDA.functional()
            state_g = transfer_to_gpu(state)
            tspan_g = CUDA.cu(tspan)
        else
            state_g = state
            tspan_g = tspan
        end

        # Same time axis as evaluate_willis.jl (matches training batch layout).
        t_flat = vec(cpu(flatten_repeated_last_dim(tspan)))
        n = length(t_flat)

        # Exact supervised targets as train_loop (Willis branch): scaled (T,2,1).
        y_scaled = willis_targets_scaled_batch([target], [tspan])
        if y_scaled === nothing || size(y_scaled, 1) != n
            @warn "willis_targets_scaled_batch failed or length mismatch vs time; skipping."
            continue
        end

        output_folder = mkpath(joinpath(@__DIR__, "..", "predictions", dataset_name))
        base_name = "$(resolved_epoch)_ep$(episode_number)_w$(PRED_WINDOW)"

        @time pred_raw = Base.invokelatest(model, [state_g], [actions], [tspan_g])
        pred_raw = cpu(pred_raw)
        if size(pred_raw, 2) != 2
            error("Expected 2-channel Willis prediction (left/right), got size=$(size(pred_raw))")
        end

        total, ch_mse, asym_mse, peak_mse = willis_focal_loss_components(pred_raw, y_scaled)
        println("Training-aligned willis_focal_loss = $total  (channel=$ch_mse, asym=$asym_mse, peak=$peak_mse)")
        println("  pred size=$(size(pred_raw))  y_scaled size=$(size(y_scaled))  episode=$episode_number window=$PRED_WINDOW")

        pred_plot = pred_raw ./ WILLIS_ASYMMETRY_SCALE
        left_hat = vec(pred_plot[:, 1, 1])
        right_hat = vec(pred_plot[:, 2, 1])
        left_gt = vec(y_scaled[:, 1, 1]) ./ WILLIS_ASYMMETRY_SCALE
        right_gt = vec(y_scaled[:, 2, 1]) ./ WILLIS_ASYMMETRY_SCALE
        asym_gt = left_gt .- right_gt
        asym_hat = left_hat .- right_hat

        if !(length(left_gt) == length(right_gt) == length(left_hat) == length(right_hat) == n)
            error(
                "Length mismatch: t=$n, left_gt=$(length(left_gt)), right_gt=$(length(right_gt)), left_pred=$(length(left_hat)), right_pred=$(length(right_hat)).",
            )
        end

        all_y = vcat(left_gt, left_hat, right_gt, right_hat, asym_gt, asym_hat)
        y_lo = minimum(all_y)
        y_hi = maximum(all_y)
        span = y_hi - y_lo
        pad = if span > Float32(0)
            span * Float32(0.05)
        else
            max(abs(y_lo) * Float32(0.1), Float32(1e-9))
        end
        y_lim_lo = y_lo - pad
        y_lim_hi = y_hi + pad

        fig = Figure(; size = (1200, 1250), figure_padding = (10, 30, 10, 10))
        axL = Axis(
            fig[1, 1],
            xlabel = "Time (s)",
            ylabel = "Left focal signal",
            title = "Willis two-channel focal signals: prediction vs ground truth",
        )
        xlims!(axL, 0, t_flat[end])
        ylims!(axL, y_lim_lo, y_lim_hi)
        lines!(axL, t_flat, left_gt, label = "Left GT", linewidth = 2, color = :blue)
        lines!(axL, t_flat, left_hat, label = "Left Model", linewidth = 3, color = :cyan, linestyle = :dash)
        axislegend(axL, position = :lt)

        axR = Axis(
            fig[2, 1],
            xlabel = "Time (s)",
            ylabel = "Right focal signal",
            title = "Right channel",
        )
        xlims!(axR, 0, t_flat[end])
        ylims!(axR, y_lim_lo, y_lim_hi)
        lines!(axR, t_flat, right_gt, label = "Right GT", linewidth = 2, color = :red)
        lines!(axR, t_flat, right_hat, label = "Right Model", linewidth = 3, color = :orange, linestyle = :dash)
        axislegend(axR, position = :lt)

        axA = Axis(
            fig[3, 1],
            xlabel = "Time (s)",
            ylabel = "Asymmetry (L-R)",
            title = "Training target check: asymmetry",
        )
        xlims!(axA, 0, t_flat[end])
        ylims!(axA, y_lim_lo, y_lim_hi)
        lines!(axA, t_flat, asym_gt, label = "Asym GT", linewidth = 2, color = :purple)
        lines!(axA, t_flat, asym_hat, label = "Asym Model", linewidth = 3, color = :magenta, linestyle = :dash)
        axislegend(axA, position = :lt)

        out_file = joinpath(output_folder, "$(base_name).png")
        save(out_file, fig)
        println("Saved: ", out_file)
    end
end
