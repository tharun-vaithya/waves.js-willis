# Willis prediction: same flow as the other project's prediction_new — load episode, run model, plot predicted vs ground truth.
# For our project: WillisData, models under models/RERUN/.../epoch_X/model.bson, episodes under episodes/episode<N>/episode.bson.
#
# Usage: set STORAGE_PATH (or WAVES_DATA_PATH), run_tuples, horizon, episode_number, start_index below.
# Run: julia --project=. scripts/prediction_new.jl

using Waves, CairoMakie, Flux, BSON
using CUDA
using FileIO

include("improved_model.jl")
include("willis.jl")

println("Loaded Packages")

my_theme = Theme(fontsize = 34)
set_theme!(my_theme)

# Paths: data under scratch/older/<dataset_name> (override with WAVES_DATA_PATH)
const STORAGE_PATH = get(ENV, "WAVES_DATA_PATH", joinpath(@__DIR__, "..", "scratch", "older"))

# (dataset_name, model_epoch) — dataset_name is folder under STORAGE_PATH (must have models/RERUN and episodes)
datasets = [
    "willis_actions=40_fully_adjustable_rmin=0.2_rmax=0.8_n=60_freq=235.55_non_overlap=true",
]
run_tuples = [
    (datasets[1], "epoch_450"),
]

# Build y_true for Willis (asymmetry: left - right), same as evaluate_willis / predictions.jl
function build_y_true_willis(targets, tspans)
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

for (dataset_name, model_epoch) in run_tuples
    DATA_PATH = joinpath(STORAGE_PATH, dataset_name)
    data_path = joinpath(DATA_PATH, "episodes")

    # Model path: models/RERUN/<hyper>/epoch_<N>/model.bson
    run_dir = joinpath(DATA_PATH, "models", "RERUN")
    if !isdir(run_dir)
        @warn "Dataset or models not found: $run_dir (dataset $dataset_name missing or no models/RERUN); skipping."
        continue
    end
    run_subdirs = filter(isdir, [joinpath(run_dir, d) for d in readdir(run_dir)])
    model_base = isempty(run_subdirs) ? run_dir : run_subdirs[1]
    MODEL_PATH = joinpath(model_base, model_epoch, "model.bson")

    if !isfile(MODEL_PATH)
        @warn "Model not found: $MODEL_PATH; skipping."
        continue
    end

    model = load_scattered_energy_model(MODEL_PATH)
    model = CUDA.functional() ? gpu(model) : model
    Flux.testmode!(model)

    horizon = 40  # longer horizon => more time steps in one sequence (longer x-axis)
    for s_i in [1]
        for episode_number in [450]  # e.g. 450, 477 or 475:480
            ep_path = joinpath(data_path, "episode$episode_number", "episode.bson")
            if !isfile(ep_path)
                @warn "Episode not found: $ep_path; skipping."
                continue
            end

            ## loading data
            ep = WillisData(path = ep_path)
            s, a, t, y = prepare_data(ep, horizon)
            start_index = s_i
            s = s[start_index:end]
            a = a[start_index:end]
            t = t[start_index:end]
            y = y[start_index:end]

            # Single sequence for inference and plot
            state = s[1]
            actions = a[1]
            tspan = t[1]
            target = y[1]

            if CUDA.functional()
                state_g = transfer_to_gpu(state)
                tspan_g = CUDA.cu(tspan)
            else
                state_g = state
                tspan_g = tspan
            end

            ## inference
            # Model now outputs LEFT and RIGHT channels: (time_flat, 2, 1).
            @time y_hat_lr = Base.invokelatest(model, [state_g], [actions], [tspan_g])
            y_hat_lr = cpu(y_hat_lr) ./ WILLIS_ASYMMETRY_SCALE

            if size(y_hat_lr, 2) != 2
                error("Expected 2-channel Willis prediction (left/right), got size=$(size(y_hat_lr))")
            end

            left_hat  = vec(y_hat_lr[:, 1, 1])
            right_hat = vec(y_hat_lr[:, 2, 1])
            y_hat = left_hat .- right_hat

            y_true_mat = build_y_true_willis([target], [tspan])
            y_true = y_true_mat === nothing ? similar(y_hat, 0) : vec(cpu(y_true_mat))
            t_flat = vec(cpu(flatten_repeated_last_dim(tspan)))

            ## plotting: large figure and thick lines so prediction is easy to see over longer time
            fig = Figure(; size = (2400, 1600), figure_padding = (40, 50, 40, 40))
            ax = Axis(fig[1, 1], xlabel = "Time (s)", ylabel = "Willis asymmetry (L−R)", title = "Willis prediction: predicted vs ground truth")
            xlims!(ax, 0, t_flat[end])

            lines!(ax, t_flat, y_true, label = "Ground Truth", linewidth = 4)
            lines!(ax, t_flat, y_hat, color = (:green, 0.7), label = "Model", linewidth = 4)
            axislegend(ax, position = :lt)

            output_folder = mkpath(joinpath(@__DIR__, "..", "predictions2", dataset_name))
            save(joinpath(output_folder, "$(model_epoch)_$(episode_number)_$(start_index).png"), fig)
            println("Saved: ", joinpath(output_folder, "$(model_epoch)_$(episode_number)_$(start_index).png"))
        end
    end
end
