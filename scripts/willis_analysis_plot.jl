# =============================================================================
# Willis MPC episode → static plots (+ optional video). CPU-only analysis.
# =============================================================================
#
# This script is intentionally CPU-only so analysis can run without CUDA/device context.
# It reads saved MPC episode signals directly and generates plots/metrics.
#
# Env vars:
#   WAVES_DATA_PATH, WAVES_DATASET_NAME
#   WAVES_WILLIS_ANALYSIS_EPISODE, WAVES_WILLIS_ANALYSIS_OUTDIR
#   WAVES_WILLIS_VIDEO_SECONDS, WAVES_WILLIS_RENDER_VIDEO
#   WAVES_PLOT_SCALE — same as verify_forward.jl: if > 0, multiply plotted y by this; if 0 (default),
#     auto scale from max|value| so curves are O(1). Plot-only; metrics text file stays physical units.

using BSON
using CairoMakie
using Waves
using FileIO
using Statistics
using Printf

include("willis.jl")
include("plot.jl")

const MPC_FRAMES_PER_SECOND = 30

style_willis_time_axis!(ax, t_end::Float32) =
    (xlims!(ax, 0.0, Float64(t_end)); ax.xtickformat = vs -> [@sprintf("%.2f", Float64(v)) for v in vs])

const PLOT_SCALE_OVERRIDE = parse(Float32, get(ENV, "WAVES_PLOT_SCALE", "0"))

"""Match verify_forward.jl: plot-only scale so small focal values read as O(1) on the y-axis."""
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

# --- time / signal helpers ---------------------------------------------------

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

function focal_cumulative_series(all_times::AbstractVector{Float32}, left_sig, right_sig)
    n = length(all_times)
    @assert length(left_sig) == n && length(right_sig) == n
    n < 2 && return (zeros(Float32, n), zeros(Float32, n), zeros(Float32, n), zeros(Float32, n))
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

# --- plotting ----------------------------------------------------------------

function save_focal_static_plot(path::String, all_times, left_sig, right_sig)
    maxabs = max(maximum(abs.(left_sig)), maximum(abs.(right_sig)))
    s, _ = plot_scale_from_maxabs(Float32(maxabs))
    fig = Figure(size = (1100, 450), fontsize = 16)
    ax = Axis(fig[1, 1], title = "MPC focal scattered energy", xlabel = "Time (s)", ylabel = "Focal signal")
    style_willis_time_axis!(ax, all_times[end])
    lines!(ax, all_times, left_sig .* s, label = "Left focal (x = 10 m)", color = :blue, linewidth = 2)
    lines!(ax, all_times, right_sig .* s, label = "Right focal (x = -10 m)", color = :red, linewidth = 2)
    axislegend(ax, position = :rt)
    save(path, fig)
end

function save_focal_cumulative_plot(path::String, all_times, left_sig, right_sig)
    cum_L, cum_R, cum_T, cum_asym = focal_cumulative_series(all_times, left_sig, right_sig)
    maxabs1 = max(
        maximum(abs.(cum_L)),
        maximum(abs.(cum_R)),
        maximum(abs.(cum_T)),
    )
    s1, _ = plot_scale_from_maxabs(Float32(maxabs1))
    maxabs2 = maximum(abs.(cum_asym))
    s2, _ = plot_scale_from_maxabs(Float32(maxabs2))
    fig = Figure(size = (1100, 780), fontsize = 15)
    ax1 = Axis(fig[1, 1], title = "MPC cumulative focal signal", xlabel = "Time (s)", ylabel = "Cumulative ∫ (focal signal) dt")
    style_willis_time_axis!(ax1, all_times[end])
    lines!(ax1, all_times, cum_L .* s1, label = "Left (cumulative)", linewidth = 2, color = :blue)
    lines!(ax1, all_times, cum_R .* s1, label = "Right (cumulative)", linewidth = 2, color = :red)
    lines!(ax1, all_times, cum_T .* s1, label = "Total (cumulative)", linewidth = 2, color = :green, linestyle = :dash)
    axislegend(ax1, position = :lt)

    ax2 = Axis(fig[2, 1], title = "MPC cumulative asymmetry ∫(L-R)dt", xlabel = "Time (s)", ylabel = "Asymmetry integral")
    style_willis_time_axis!(ax2, all_times[end])
    lines!(ax2, all_times, cum_asym .* s2, linewidth = 2, color = :purple, label = "∫(L-R)dt")
    hlines!(ax2, [0.0], color = (:black, 0.35), linestyle = :dot, linewidth = 1)
    axislegend(ax2, position = :lt)
    save(path, fig)
end

function save_asymmetry_plot(path::String, all_times, left_sig, right_sig)
    m = compute_symmetry_metrics(left_sig, right_sig)
    maxabs_asym = maximum(abs.(m.asym))
    s_asym, _ = plot_scale_from_maxabs(Float32(maxabs_asym))
    fig = Figure(size = (1100, 760), fontsize = 15)

    ax1 = Axis(fig[1, 1], title = "MPC asymmetry trace (left - right)", xlabel = "Time (s)", ylabel = "L - R focal signal")
    style_willis_time_axis!(ax1, all_times[end])
    lines!(ax1, all_times, m.asym .* s_asym, color = :purple, linewidth = 2, label = "L-R")
    hlines!(ax1, [0.0], color = (:black, 0.35), linestyle = :dot, linewidth = 1)
    axislegend(ax1, position = :lt)

    ratio_t = abs.(m.asym) ./ (0.5f0 .* (abs.(left_sig) .+ abs.(right_sig)) .+ 1.0f-8)
    ax2 = Axis(
        fig[2, 1],
        title = @sprintf(
            "MPC normalized asymmetry |L-R|/(0.5*(|L|+|R|))  [mean=%.4f, peak=%.4f]",
            Float64(m.asym_ratio_mean),
            Float64(m.asym_ratio_peak),
        ),
        xlabel = "Time (s)",
        ylabel = "Relative asymmetry",
    )
    style_willis_time_axis!(ax2, all_times[end])
    lines!(ax2, all_times, ratio_t, color = :orange, linewidth = 2, label = "relative asymmetry")
    axislegend(ax2, position = :rt)

    save(path, fig)
    return m
end

function save_metrics_report(path::String, m, abs_scale::Float32)
    open(path, "w") do io
        println(io, "MPC focal asymmetry diagnostics")
        println(io, "-----------------------------")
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
    end
end

# --- host arrays -------------------------------------------------------------

"""Dense host `Array{Float32}` — direct D2H without walking Flux functors."""
_host_array(x::Array{Float32}) = x
_host_array(x::AbstractArray{Float32}) = Array(x)

function design_to_host(d::Cylinders)
    return Cylinders(_host_array(d.pos), _host_array(d.r), _host_array(d.c))
end

function design_to_host(d::AdjustablePositionScatterers)
    return AdjustablePositionScatterers(design_to_host(d.cylinders))
end

function design_to_host(d::AdjustableRadiiScatterers)
    return AdjustableRadiiScatterers(design_to_host(d.cylinders))
end

design_to_host(::NoDesign) = NoDesign()

design_to_host(d::AbstractDesign) = d

function signal_to_host(sig::AbstractMatrix{Float32})
    return Matrix{Float32}(_host_array(sig))
end

function field_to_host(a::AbstractArray)
    return Array(a)
end

function _dim_to_host(dim::TwoDim)
    x = _host_array(dim.x)
    y = _host_array(dim.y)
    return TwoDim(x, y)
end

function _dim_to_host(dim::OneDim)
    return OneDim(_host_array(dim.x))
end

# --- CPU-only signal extraction ----------------------------------------------

function episode_signal_series(episode::WillisData)
    t_chunks = Vector{Float32}[]
    signal_chunks = Matrix{Float32}[]
    for i in eachindex(episode.tspans, episode.signals)
        push!(t_chunks, Vector{Float32}(episode.tspans[i]))
        push!(signal_chunks, signal_to_host(episode.signals[i]))
    end
    return flatten_times_and_signals(t_chunks, signal_chunks)
end

# --- main --------------------------------------------------------------------

function run_analysis!(
        episode::WillisData;
        output_dir::String,
        video_seconds::Float32,
        render_video::Bool,
    )
    focal_static_path = joinpath(output_dir, "willis_mpc_focal_static.png")
    focal_cumulative_path = joinpath(output_dir, "willis_mpc_focal_cumulative.png")
    asymmetry_path = joinpath(output_dir, "willis_mpc_asymmetry.png")
    report_path = joinpath(output_dir, "willis_mpc_metrics_report.txt")
    render_video && @warn "CPU-only analysis mode: video rendering is disabled. Set WAVES_WILLIS_RENDER_VIDEO=0."
    _ = video_seconds
    all_times, all_sig = episode_signal_series(episode)
    left_sig = vec(all_sig[1, :])
    right_sig = vec(all_sig[2, :])
    maxabs_focal = max(maximum(abs.(left_sig)), maximum(abs.(right_sig)))
    s_focal, _ = plot_scale_from_maxabs(Float32(maxabs_focal))
    save_focal_static_plot(focal_static_path, all_times, left_sig, right_sig)
    save_focal_cumulative_plot(focal_cumulative_path, all_times, left_sig, right_sig)
    m = save_asymmetry_plot(asymmetry_path, all_times, left_sig, right_sig)
    save_metrics_report(report_path, m, s_focal)
end

function main()
    storage_path = get(ENV, "WAVES_DATA_PATH", joinpath(@__DIR__, "..", "scratch", "data"))
    dataset_name = get(
        ENV,
        "WAVES_DATASET_NAME",
        "Positional_adjustment_radius=2.0_n=4_freq=243.66621_Ka=2.0_non_overlap=true",
    )
    main_path = joinpath(storage_path, dataset_name)
    episode_path = get(ENV, "WAVES_WILLIS_ANALYSIS_EPISODE", joinpath(main_path, "willis_mpc_episode.bson"))
    output_dir = mkpath(get(ENV, "WAVES_WILLIS_ANALYSIS_OUTDIR", joinpath(main_path, "willis_mpc_analysis")))

    isfile(episode_path) || error("Episode file not found: $episode_path")

    println("Willis MPC analysis: CPU-only replay/plots.")

    episode = WillisData(path = episode_path)

    video_seconds = parse(Float32, get(ENV, "WAVES_WILLIS_VIDEO_SECONDS", "8.0"))
    render_video = lowercase(get(ENV, "WAVES_WILLIS_RENDER_VIDEO", "1")) in ("1", "true", "yes", "y", "on")

    run_analysis!(episode; output_dir, video_seconds, render_video)

    println("Saved MPC-only analysis to: $output_dir")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
