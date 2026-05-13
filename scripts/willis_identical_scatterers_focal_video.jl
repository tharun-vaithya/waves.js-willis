# Fixed scatterers: one shared layout for both Willis channels (WillisDynamics uses the same
# `speed(design, grid, …)` for source 1 and source 2 — not a mirrored duplicate geometry).
#
# Outputs:
#   - MP4: top row = Re(total pressure) for left-traveling excitation vs right-traveling;
#     bottom = focal scattered-energy signals vs time with a vertical time cursor.
#   - PNG `willis_same_scatterers_focal_static.png`: instantaneous focal signals vs time.
#   - PNG `willis_same_scatterers_focal_cumulative.png`: cumulative focal energy (as in
#     willis_analysis_plot.jl) + cumulative ∫(L−R)dt for side-by-side comparison with trained/MPC runs.
#   - PNG `willis_same_scatterers_asymmetry.png`: asymmetry trace (L−R) and normalized asymmetry ratio.
#   - TXT `willis_same_scatterers_symmetry_report.txt`: scalar diagnostics showing near-symmetric behavior.
#
# Run from repo root (use the same Julia/Project setup as other scripts, e.g. scripts/mpc.jl):
#   julia --project=. scripts/willis_identical_scatterers_focal_video.jl [output_dir]
#
# In `main()`: set `target_sim_time_s` to control how long the physics runs (~ n_actions * integration_steps * dt).
# `focal_time_x_hi_floor` only changes the focal plot x-axis padding, not simulation length.
#
# Domain / scatterers / sources: match scripts/data.jl (Positional_adjustment_* episodes) via the same
# WAVES_* variables (defaults here use grid 15 m half-width to pair with typical episode renders; data.jl
# defaults WAVES_GRID_SIZE=20 — set WAVES_GRID_SIZE if your episodes used another value).
#   WAVES_GRID_SIZE, WAVES_ELEMENTS, WAVES_DT, WAVES_ACTION_SPEED, WAVES_PML_WIDTH, WAVES_PML_SCALE
#   WAVES_DATA_INTEGRATION_STEPS, WAVES_IMAGE_RES
#   WAVES_UNIFORM_RADIUS (= scatterer radius), WAVES_CIRCLE_RADIUS, WAVES_KA, WAVES_SOUND_SPEED
#   WAVES_SOURCE_X_LEFT, WAVES_SOURCE_X_RIGHT  (plane-wave columns; default ±14 as in data.jl)
#
# Optional ENV (same spirit as scripts/evaluate_willis.jl and scripts/mpc_asymmetry.jl):
#   WAVES_CPU_ONLY=1     — force CPU even if CUDA is available
#   CUDA_DEVICE=N        — GPU index for Flux.device!(N); default 0. Set in the shell, e.g.
#                          scripts/willis_identical_scatterers_focal_video.sh (CUDA_DEVICE=…),
#                          or:  CUDA_DEVICE=2 julia --project=. scripts/willis_identical_scatterers_focal_video.jl
#   WAVES_PLOT_SCALE       — same as verify_forward.jl / willis_analysis_plot.jl: if > 0, multiply
#                          displayed focal y-values (plots, video focal strip, scaled txt rows); if 0,
#                          auto scale from max|value| so curves are O(1). Ratios in txt unchanged.
#   WAVES_RENDER_COLOR_PERCENTILE — field heatmap limits (same as scripts/render_episode.jl): percentile
#                          of |Re(p)| across the run; default 0.99. Set 1.0 for full max-abs range.
#
using CairoMakie
using Flux
using CUDA
using Random
using Printf
using Waves
using Interpolations
using Interpolations: Flat

Flux.CUDA.allowscalar(false)

# plot.jl must load after ReinforcementLearning is in scope (mpc.jl does that via improved_model.jl
# first; here willis.jl pulls in improved_model + ReinforcementLearning before plot.jl).
include(joinpath(@__DIR__, "willis.jl"))
include(joinpath(@__DIR__, "plot.jl"))

# Field panel styling matches WillisEnv `render!` / scripts/render_episode.jl (blue–white–red + percentile |p|).
const IDENTICAL_VIDEO_COLOR_PERCENTILE = parse(Float32, get(ENV, "WAVES_RENDER_COLOR_PERCENTILE", "0.99"))

"""Return (use_gpu, message). Mirrors scripts/evaluate_willis.jl `check_gpu_before_run`."""
function check_gpu_before_run(; device_id::Int, force_cpu::Bool)
    if force_cpu
        return (false, "CPU requested (WAVES_CPU_ONLY=1). Skipping GPU.")
    end
    if !CUDA.functional()
        return (false, "CUDA.functional() is false. Using CPU.")
    end
    try
        Flux.device!(device_id)
    catch e
        return (false, "Flux.device!($device_id) failed: $e. Using CPU.")
    end
    dev_info = try
        d = CUDA.device()
        "$(CUDA.name(d)), $(round(Int, CUDA.totalmem(d) / 2^30)) GiB"
    catch e
        "device info: $e"
    end
    try
        x = CUDA.zeros(Float32, 100, 100)
        sum(x)
        CUDA.synchronize()
    catch e
        return (false, "GPU test allocation failed: $e. Using CPU.")
    end
    return (true, "GPU OK (device $device_id: $dev_info)")
end

"""Like `scripts/predictions.jl` (`xlims!(ax, 0, t_flat[end])`). Optional `x_hi_floor` pads the right x-limit (plot-only; does not extend the simulation)."""
function style_willis_focal_time_axis!(ax, t_data_end::Float32; x_hi_floor::Float32 = 0.0f0)
    t_hi = max(t_data_end, x_hi_floor)
    xlims!(ax, 0.0, Float64(t_hi))
    ax.xtickformat = vs -> [@sprintf("%.2f", Float64(v)) for v in vs]
    return nothing
end

const PLOT_SCALE_OVERRIDE = parse(Float32, get(ENV, "WAVES_PLOT_SCALE", "0"))

"""Match verify_forward.jl / willis_analysis_plot.jl: plot-only scale for focal y data."""
function plot_scale_from_maxabs(maxabs::Float32)::Tuple{Float32, Int}
    if PLOT_SCALE_OVERRIDE > 0
        return (PLOT_SCALE_OVERRIDE, 0)
    end
    if !(isfinite(maxabs)) || maxabs <= 0
        return (1.0f0, 0)
    end
    p = floor(Int, log10(Float64(maxabs)))
    pow10 = -p
    scale = 10.0f0^pow10
    return (scale, pow10)
end

function collect_willis_run(env::WillisEnv, fixed_design::AdjustablePositionScatterers, zero_action)
    reset!(env)
    env.dynamics = Waves.update_design(env.dynamics, DesignInterpolator(fixed_design))

    # Guard against mixed CPU/GPU design arithmetic in env(action):
    # ensure the action lives on the same device as the active design.
    design_now = env.dynamics.design(time(env))
    if design_now isa AdjustablePositionScatterers && design_now.cylinders.pos isa CuArray
        zero_action = transfer_design_to_gpu(cpu(zero_action))
    else
        zero_action = cpu(zero_action)
    end

    t_chunks = Vector{Float32}[]
    u_chunks = []
    signal_chunks = Matrix{Float32}[]
    tau = Float32[time(env)]
    designs = AbstractDesign[cpu(env.dynamics.design(time(env)))]

    while !is_terminated(env)
        tspan, u_frame = env(zero_action)
        push!(t_chunks, tspan)
        push!(u_chunks, u_frame)
        push!(signal_chunks, cpu(env.signal))
        push!(tau, time(env))
        push!(designs, cpu(env.dynamics.design(time(env))))
    end

    return t_chunks, u_chunks, signal_chunks, tau, designs
end

"""
Align focal `signal` columns with the time axis used by `render!` / `flatten_repeated_last_dim`.

Each env step returns `tspan` of length `integration_steps + 1`; the last sample equals the first
sample of the next chunk. `flatten_repeated_last_dim(hcat(t_chunks...))` drops those duplicates
(40×101 − 39 = 4001). Raw `hcat(signal_chunks...)` keeps every column (4040) — mismatch.
"""
function flatten_times_and_signals(t_chunks, signal_chunks)
    @assert length(t_chunks) == length(signal_chunks)
    if length(t_chunks) == 1
        all_times = t_chunks[1]
        all_sig = signal_chunks[1]
    else
        all_times = vec(flatten_repeated_last_dim(hcat(t_chunks...)))
        all_sig = signal_chunks[1]
        for i in 2:length(signal_chunks)
            all_sig = hcat(all_sig, signal_chunks[i][:, 2:end])
        end
    end
    n_t = length(all_times)
    n_s = size(all_sig, 2)
    n_t == n_s || error("time/signal length mismatch: $n_t vs $n_s")
    return all_times, all_sig
end

function save_focal_plot(path::String, all_times, left_sig, right_sig; x_hi_floor::Float32 = 0.0f0)
    maxabs = max(maximum(abs.(left_sig)), maximum(abs.(right_sig)))
    s, _ = plot_scale_from_maxabs(Float32(maxabs))
    fig = Figure(resolution = (1100, 450), fontsize = 16)
    ax = Axis(
        fig[1, 1],
        title = "Focal scattered energy (same scatterer layout for both simulations)",
        xlabel = "Time (s)",
        ylabel = "Focal signal",
    )
    style_willis_focal_time_axis!(ax, all_times[end]; x_hi_floor = x_hi_floor)
    lines!(ax, all_times, left_sig .* s, label = "Left focal (x = 10 m)", color = :blue, linewidth = 2, linestyle = :solid)
    lines!(ax, all_times, right_sig .* s, label = "Right focal (x = −10 m)", color = :red, linewidth = 2, linestyle = :dash)
    axislegend(ax, position = :rt)
    save(path, fig)
end

"""Same `dt` weighting as `scripts/willis_analysis_plot.jl` (Plot 3 cumulative)."""
function focal_cumulative_series(all_times::AbstractVector{Float32}, left_sig, right_sig)
    n = length(all_times)
    @assert length(left_sig) == n && length(right_sig) == n
    n < 2 && return (
        zeros(Float32, n),
        zeros(Float32, n),
        zeros(Float32, n),
        zeros(Float32, n),
    )
    dt = diff(all_times)
    dt_ext = vcat(dt[1], dt)
    total = left_sig .+ right_sig
    asym = left_sig .- right_sig
    cum_L = cumsum(left_sig .* dt_ext)
    cum_R = cumsum(right_sig .* dt_ext)
    cum_T = cumsum(total .* dt_ext)
    cum_asym = cumsum(asym .* dt_ext)
    return cum_L, cum_R, cum_T, cum_asym
end

"""
Cumulative focal signals for **baseline** (fixed scatterers, zero control). Compare to
`willis_analysis/willis_cumulative_signal.png` from a trained/MPC episode to show learned asymmetry.
"""
function save_focal_cumulative_plot(
        path::String,
        all_times,
        left_sig,
        right_sig;
        x_hi_floor::Float32 = 0.0f0,
    )
    cum_L, cum_R, cum_T, cum_asym = focal_cumulative_series(all_times, left_sig, right_sig)
    maxabs1 = max(maximum(abs.(cum_L)), maximum(abs.(cum_R)), maximum(abs.(cum_T)))
    s1, _ = plot_scale_from_maxabs(Float32(maxabs1))
    maxabs2 = maximum(abs.(cum_asym))
    s2, _ = plot_scale_from_maxabs(Float32(maxabs2))

    fig = Figure(resolution = (1100, 780), fontsize = 15)
    ax1 = Axis(
        fig[1, 1],
        title = "Cumulative focal scattered signal (baseline — fixed layout, no MPC / no training)",
        xlabel = "Time (s)",
        ylabel = "Cumulative ∫ (focal signal) dt",
    )
    style_willis_focal_time_axis!(ax1, all_times[end]; x_hi_floor = x_hi_floor)
    lines!(ax1, all_times, cum_L .* s1, label = "Left (cumulative)", linewidth = 2, color = :blue)
    lines!(ax1, all_times, cum_R .* s1, label = "Right (cumulative)", linewidth = 2, color = :red)
    lines!(ax1, all_times, cum_T .* s1, label = "Total (cumulative)", linewidth = 2, color = :green, linestyle = :dash)
    axislegend(ax1, position = :lt)

    ax2 = Axis(
        fig[2, 1],
        title = "Cumulative ∫ (left − right) focal signal dt  — trained/MPC often grows faster than this baseline",
        xlabel = "Time (s)",
        ylabel = "Asymmetry integral",
    )
    style_willis_focal_time_axis!(ax2, all_times[end]; x_hi_floor = x_hi_floor)
    lines!(ax2, all_times, cum_asym .* s2, linewidth = 2, color = :purple, label = "∫(L−R)dt")
    hlines!(ax2, [0.0], color = (:black, 0.35), linestyle = :dot, linewidth = 1)
    axislegend(ax2, position = :lt)

    save(path, fig)
end

function compute_symmetry_metrics(left_sig, right_sig)
    asym = left_sig .- right_sig
    mean_abs_asym = mean(abs.(asym))
    peak_abs_asym = maximum(abs.(asym))
    mean_amp = mean(0.5f0 .* (abs.(left_sig) .+ abs.(right_sig)))
    peak_amp = maximum(max.(abs.(left_sig), abs.(right_sig)))
    asym_ratio_mean = mean_abs_asym / (mean_amp + 1.0f-8)
    asym_ratio_peak = peak_abs_asym / (peak_amp + 1.0f-8)
    return (; asym, mean_abs_asym, peak_abs_asym, mean_amp, peak_amp, asym_ratio_mean, asym_ratio_peak)
end

function save_asymmetry_plot(path::String, all_times, left_sig, right_sig; x_hi_floor::Float32 = 0.0f0)
    m = compute_symmetry_metrics(left_sig, right_sig)
    maxabs_asym = maximum(abs.(m.asym))
    s_asym, _ = plot_scale_from_maxabs(Float32(maxabs_asym))
    fig = Figure(resolution = (1100, 760), fontsize = 15)

    ax1 = Axis(
        fig[1, 1],
        title = "Static-layout asymmetry trace (left - right)",
        xlabel = "Time (s)",
        ylabel = "L - R focal signal",
    )
    style_willis_focal_time_axis!(ax1, all_times[end]; x_hi_floor = x_hi_floor)
    lines!(ax1, all_times, m.asym .* s_asym, color = :purple, linewidth = 2, label = "L-R")
    hlines!(ax1, [0.0], color = (:black, 0.35), linestyle = :dot, linewidth = 1)
    axislegend(ax1, position = :lt)

    ratio_t = abs.(m.asym) ./ (0.5f0 .* (abs.(left_sig) .+ abs.(right_sig)) .+ 1.0f-8)
    ax2 = Axis(
        fig[2, 1],
        title = @sprintf(
            "Normalized asymmetry |L-R|/(0.5*(|L|+|R|))  [mean=%.4f, peak=%.4f]",
            Float64(m.asym_ratio_mean),
            Float64(m.asym_ratio_peak),
        ),
        xlabel = "Time (s)",
        ylabel = "Relative asymmetry",
    )
    style_willis_focal_time_axis!(ax2, all_times[end]; x_hi_floor = x_hi_floor)
    lines!(ax2, all_times, ratio_t, color = :orange, linewidth = 2, label = "relative asymmetry")
    hlines!(ax2, [0.05], color = (:green, 0.6), linestyle = :dash, linewidth = 1, label = "5% guide")
    axislegend(ax2, position = :rt)

    save(path, fig)
    return m
end

function save_symmetry_report(path::String, m, abs_scale::Float32)
    open(path, "w") do io
        println(io, "Static scatterer symmetry diagnostics")
        println(io, "-----------------------------------")
        println(
            io,
            "Absolute focal quantities use the same display scale as focal plots " *
            "(WAVES_PLOT_SCALE or auto, as in verify_forward.jl). Ratios are unchanged.",
        )
        println(io, "")
        println(io, @sprintf("mean(|L-R|)                  = %.8e", Float64(m.mean_abs_asym * abs_scale)))
        println(io, @sprintf("peak(|L-R|)                  = %.8e", Float64(m.peak_abs_asym * abs_scale)))
        println(io, @sprintf("mean amplitude               = %.8e", Float64(m.mean_amp * abs_scale)))
        println(io, @sprintf("peak amplitude               = %.8e", Float64(m.peak_amp * abs_scale)))
        println(io, @sprintf("mean asymmetry ratio         = %.8e", Float64(m.asym_ratio_mean)))
        println(io, @sprintf("peak asymmetry ratio         = %.8e", Float64(m.asym_ratio_peak)))
        println(io, "")
        println(io, "Interpretation:")
        println(io, "  Smaller asymmetry ratios indicate near-symmetric static behavior.")
        println(io, "  Compare these values against trained/MPC runs to demonstrate asymmetry amplification.")
    end
end

function render_willis_lr_and_focal!(
        env::WillisEnv,
        fixed_design::AdjustablePositionScatterers,
        zero_action;
        path::String,
        seconds::Float32,
        colormap = WILLIS_RENDER_HEATMAP_COLORS,
        color_abs_percentile::Float32 = IDENTICAL_VIDEO_COLOR_PERCENTILE,
        focal_time_x_hi_floor::Float32 = 0.0f0,
    )
    t_chunks, u_chunks, signal_chunks, tau, designs = collect_willis_run(env, fixed_design, zero_action)
    all_times, all_sig = flatten_times_and_signals(t_chunks, signal_chunks)
    left_sig = vec(all_sig[1, :])
    right_sig = vec(all_sig[2, :])
    maxabs_focal = max(maximum(abs.(left_sig)), maximum(abs.(right_sig)))
    s_focal, _ = plot_scale_from_maxabs(Float32(maxabs_focal))
    left_plot = left_sig .* s_focal
    right_plot = right_sig .* s_focal

    t = flatten_repeated_last_dim(hcat(t_chunks...))
    u = flatten_repeated_last_dim(cat(u_chunks..., dims = 5))
    z_extreme = _render_abs_scale(u, color_abs_percentile)
    lo = -z_extreme
    hi = z_extreme
    u_itp = linear_interpolation(t, Flux.unbatch(u))
    design_itp = linear_interpolation(tau, designs, extrapolation_bc = Flat())

    t_min = max(t[1], tau[1])
    t_max = min(t[end], tau[end])
    sim_span = t_max - t_min

    frames = Int(round(FRAMES_PER_SECOND * seconds))
    video_time_range = range(0.0f0, seconds, frames)

    dim = cpu(env.dim)
    kwargs = Dict(:colormap => colormap, :colorrange => (lo, hi))

    sig_lo = min(minimum(left_plot), minimum(right_plot))
    sig_hi = max(maximum(left_plot), maximum(right_plot))
    if sig_lo ≈ sig_hi
        sig_lo -= 1.0f-6
        sig_hi += 1.0f-6
    end

    fig = Figure(resolution = (1280, 720), fontsize = 14)
    axL = Axis(fig[1, 1], aspect = 1.0f0, title = "Re(p_tot), source 1 (left, +x)", xlabel = "x (m)", ylabel = "y (m)")
    axR = Axis(fig[1, 2], aspect = 1.0f0, title = "Re(p_tot), source 2 (right, −x)", xlabel = "x (m)", ylabel = "y (m)")
    axS = Axis(
        fig[2, 1:2],
        title = "Focal scattered energy (same scatterer layout for both simulations)",
        xlabel = "Time (s)",
        ylabel = "∫∫ (p_tot − p_inc)² dA (weighted)",
    )
    style_willis_focal_time_axis!(axS, all_times[end]; x_hi_floor = focal_time_x_hi_floor)
    ylims!(axS, sig_lo, sig_hi)
    lines!(axS, all_times, left_plot, label = "Left focal (x = 10 m)", color = :blue, linewidth = 2, linestyle = :solid)
    lines!(axS, all_times, right_plot, label = "Right focal (x = −10 m)", color = :red, linewidth = 2, linestyle = :dash)
    axislegend(axS, position = :rt)

    mkpath(dirname(path))
    CairoMakie.record(fig, path, video_time_range, framerate = FRAMES_PER_SECOND) do video_time
        sim_time = sim_span > 0 ? clamp(t_min + (video_time / seconds) * sim_span, t_min, t_max) : t_min

        u_i = cpu(u_itp(sim_time))
        d_i = cpu(design_itp(sim_time))
        u_plot1 = clamp.(u_i[:, :, 1], lo, hi)
        u_plot2 = clamp.(u_i[:, :, 2], lo, hi)

        empty!(axL)
        empty!(axR)
        heatmap!(axL, dim.x, dim.y, u_plot1; kwargs...)
        mesh!(axL, d_i)
        heatmap!(axR, dim.x, dim.y, u_plot2; kwargs...)
        mesh!(axR, d_i)

        empty!(axS)
        style_willis_focal_time_axis!(axS, all_times[end]; x_hi_floor = focal_time_x_hi_floor)
        ylims!(axS, sig_lo, sig_hi)
        lines!(axS, all_times, left_plot, color = :blue, linewidth = 2, linestyle = :solid)
        lines!(axS, all_times, right_plot, color = :red, linewidth = 2, linestyle = :dash)
        vlines!(axS, [Float64(sim_time)], color = :black, linewidth = 2)
    end

    return all_times, left_sig, right_sig
end

function main()
    out = length(ARGS) ≥ 1 ? ARGS[1] : joinpath(@__DIR__, "..", "scratch", "willis_identical_scatterers")
    mkpath(out)
    video_path = joinpath(out, "willis_same_scatterers_lr_focal.mp4")
    plot_path = joinpath(out, "willis_same_scatterers_focal_static.png")
    cumulative_plot_path = joinpath(out, "willis_same_scatterers_focal_cumulative.png")
    asymmetry_plot_path = joinpath(out, "willis_same_scatterers_asymmetry.png")
    symmetry_report_path = joinpath(out, "willis_same_scatterers_symmetry_report.txt")

    force_cpu = parse(Bool, get(ENV, "WAVES_CPU_ONLY", "0"))
    cuda_device = parse(Int, get(ENV, "CUDA_DEVICE", "0"))
    use_gpu, gpu_msg = check_gpu_before_run(; device_id = cuda_device, force_cpu = force_cpu)
    device = use_gpu ? gpu : cpu
    println("Device: ", gpu_msg)

    # Same knobs as scripts/data.jl `read_config()` for Positional_adjustment datasets (uniform radius, Ka, …).
    # Default WAVES_GRID_SIZE=15 matches common episode renders; set to 20 to match data.jl’s default file.
    grid_size = parse(Float32, get(ENV, "WAVES_GRID_SIZE", "15.0"))
    elements = parse(Int, get(ENV, "WAVES_ELEMENTS", "1024"))
    dt = Float32(parse(Float64, get(ENV, "WAVES_DT", "1e-5")))
    action_speed = parse(Float32, get(ENV, "WAVES_ACTION_SPEED", "500.0"))
    pml_width = parse(Float32, get(ENV, "WAVES_PML_WIDTH", "5.0"))
    pml_scale = parse(Float32, get(ENV, "WAVES_PML_SCALE", "10000.0"))
    integration_steps = parse(Int, get(ENV, "WAVES_DATA_INTEGRATION_STEPS", "100"))
    image_res = parse(Int, get(ENV, "WAVES_IMAGE_RES", "512"))
    image_resolution = (image_res, image_res)

    scatterer_radius = parse(Float32, get(ENV, "WAVES_UNIFORM_RADIUS", "2.0"))
    circle_radius = parse(Float32, get(ENV, "WAVES_CIRCLE_RADIUS", "8.0"))
    ka = parse(Float32, get(ENV, "WAVES_KA", "2.0"))
    c_sound = Float32(parse(Float64, get(ENV, "WAVES_SOUND_SPEED", "1531.0")))
    k = ka / scatterer_radius
    freq = Float32((Float64(k) * Float64(c_sound)) / (2π))

    source_x_left = parse(Float32, get(ENV, "WAVES_SOURCE_X_LEFT", "-14.0"))
    source_x_right = parse(Float32, get(ENV, "WAVES_SOURCE_X_RIGHT", "14.0"))

    # Physical time (WillisEnv): each `env(action)` advances `time_step` by `integration_steps`,
    # and `time(env) = time_step * dt`. So end-of-episode clock ≈ n_actions * integration_steps * dt.
    target_sim_time_s = parse(Float32, get(ENV, "WAVES_IDENTICAL_TARGET_TIME_S", "0.10"))
    n_actions = max(1, ceil(Int, target_sim_time_s / (Float32(integration_steps) * dt)))

    # --------------------------------------------------------------------------
    # Scatterer count and positions — edit here
    # --------------------------------------------------------------------------
    # Same `scatterer_radius` for every scatterer (fixed radii).
    #
    # • Random layout: `use_random_non_overlapping = true` — set only `n_scatterers` and
    #   `random_seed`. You do **not** need manual coordinates; they are sampled inside
    #   `circle_radius` with non-overlap (same helper as in willis.jl / data generation).
    #
    # • Manual layout: `use_random_non_overlapping = false` — presets below were authored for a
    #   12 m placement circle and are scaled by `circle_radius / 12` so they stay inside `WAVES_CIRCLE_RADIUS`.
    use_random_non_overlapping =
        lowercase(strip(get(ENV, "WAVES_IDENTICAL_RANDOM_LAYOUT", "0"))) in ("1", "true", "yes", "y", "on")
    n_scatterers = parse(Int, get(ENV, "WAVES_NUM_SCATTERERS", "4"))
    random_seed = parse(Int, get(ENV, "WAVES_IDENTICAL_RANDOM_SEED", "12345"))
    layout_circle_ref = 12.0f0
    layout_scale = circle_radius / layout_circle_ref
    scatterer_positions = if use_random_non_overlapping
        Random.seed!(random_seed)
        sample_non_overlapping_circular_positions(n_scatterers, scatterer_radius, circle_radius)
    else
        config = get(ENV, "WAVES_SCATTERER_CONFIG", "MPC")
        raw = if config == "MPC"
            Float32[
                -5.618268f0  -0.8081093f0
                6.6440606f0   3.4663713f0
               -0.30791146f0 -3.1577091f0
                7.3889384f0  -0.777921f0
            ]
        elseif config == "xshape"
            Float32[
                 6.2   6.2
                 6.2  -6.2
                -6.2   6.2
                -6.2  -6.2
            ]
        else # "pacman" (right-facing mouth)
            Float32[
                -8.4   3.6
                -8.4  -3.6
                3.8   8.4
                3.8  -8.4
            ]
        end
        layout_scale .* raw
    end

    num_scatterers = size(scatterer_positions, 1)

    dist2 = sum(scatterer_positions .^ 2, dims = 2)
    @assert all(dist2 .≤ (circle_radius^2 + 1.0f-5)) "scatterer center outside circle_radius (check WAVES_CIRCLE_RADIUS vs manual preset scale)"

    DESIGN_SPEED = 3 * AIR
    r = fill(scatterer_radius, num_scatterers)
    c_sc = fill(DESIGN_SPEED, num_scatterers)
    fixed_design_cpu = AdjustablePositionScatterers(Cylinders(scatterer_positions, r, c_sc))

    dim = TwoDim(grid_size, elements)
    idxL = argmin(abs.(dim.x .- source_x_left))
    idxR = argmin(abs.(dim.x .- source_x_right))
    plane_wave_left = zeros(Float32, size(dim))
    plane_wave_left[idxL, :] .= 1.0f0
    plane_wave_right = zeros(Float32, size(dim))
    plane_wave_right[idxR, :] .= 1.0f0
    source¹ = Source(plane_wave_left, freq = freq)
    source² = Source(plane_wave_right, freq = freq)

    design_space = build_moving_scatterers_design_space(num_scatterers, scatterer_radius, circle_radius)
    dynamics = WillisDynamics(
        dim,
        ambient_speed = WATER,
        pml_width = pml_width,
        pml_scale = pml_scale,
        design = rand(design_space),
        source¹ = source¹,
        source² = source²,
    )

    env = WillisEnv(
        dim,
        design_space = design_space,
        action_speed = action_speed,
        dynamics = dynamics,
        actions = n_actions,
        integration_steps = integration_steps,
        dt = dt,
        image_resolution = image_resolution,
    )
    env = device(env)
    fixed_design = use_gpu ? transfer_design_to_gpu(fixed_design_cpu) : fixed_design_cpu

    # Keep action device consistent with run mode to avoid Matrix + CuArray in design updates.
    zero_action = use_gpu ? transfer_design_to_gpu(zero(rand(action_space(env)))) : cpu(zero(rand(action_space(env))))
    video_seconds = Float32(n_actions * 0.08f0)

    # Plot-only: right edge of focal x-axis = max(last data time, this). Use 0f0 so the axis matches the run.
    # Set e.g. 0.1f0 only if you want extra empty space on the right without longer physics.
    focal_time_x_hi_floor = 0.0f0

    t_approx = Float32(n_actions * integration_steps) * dt
    println(
        "Setup (aligned with scripts/data.jl Positional_adjustment): grid±=$(grid_size) m, elements=$elements, " *
        "r=$(scatterer_radius), circle=$(circle_radius), Ka=$(ka), freq=$(freq), sources x=$(source_x_left),$(source_x_right)",
    )
    println("Scatterers: $num_scatterers (fixed mirrored layout); n_actions=$n_actions → ~$(round(t_approx, digits=4)) s simulated; writing:\n  $video_path\n  $plot_path\n  $cumulative_plot_path\n  $asymmetry_plot_path\n  $symmetry_report_path")
    all_times, left_sig, right_sig = render_willis_lr_and_focal!(
        env, fixed_design, zero_action;
        path = video_path,
        seconds = video_seconds,
        focal_time_x_hi_floor = focal_time_x_hi_floor,
    )
    save_focal_plot(plot_path, all_times, left_sig, right_sig; x_hi_floor = focal_time_x_hi_floor)
    save_focal_cumulative_plot(cumulative_plot_path, all_times, left_sig, right_sig; x_hi_floor = focal_time_x_hi_floor)
    m = save_asymmetry_plot(asymmetry_plot_path, all_times, left_sig, right_sig; x_hi_floor = focal_time_x_hi_floor)
    maxabs_focal_txt = max(maximum(abs.(left_sig)), maximum(abs.(right_sig)))
    s_focal_txt, _ = plot_scale_from_maxabs(Float32(maxabs_focal_txt))
    save_symmetry_report(symmetry_report_path, m, s_focal_txt)
    println(
        @sprintf(
            "Symmetry diagnostics: mean ratio=%.4e, peak ratio=%.4e",
            Float64(m.asym_ratio_mean),
            Float64(m.asym_ratio_peak),
        ),
    )
    println("Done.")
end

main()
