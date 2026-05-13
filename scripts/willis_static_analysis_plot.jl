using BSON
using CairoMakie
using Waves
using FileIO
using Statistics
using Printf

include("willis.jl")
include("plot.jl")

style_willis_time_axis!(ax, t_end::Float32) =
    (xlims!(ax, 0.0, Float64(t_end)); ax.xtickformat = vs -> [@sprintf("%.2f", Float64(v)) for v in vs])

struct ZeroDesignActionPolicy <: AbstractPolicy end
(::ZeroDesignActionPolicy)(env::AbstractEnv) = zero(rand(action_space(env)))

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

function save_focal_static_plot(path::String, all_times, left_sig, right_sig)
    fig = Figure(size = (1100, 450), fontsize = 16)
    ax = Axis(fig[1, 1], title = "Static baseline focal scattered energy (zero-action)", xlabel = "Time (s)", ylabel = "Focal signal")
    style_willis_time_axis!(ax, all_times[end])
    lines!(ax, all_times, left_sig, label = "Left focal (x = 10 m)", color = :blue, linewidth = 2, linestyle = :solid)
    lines!(ax, all_times, right_sig, label = "Right focal (x = -10 m)", color = :red, linewidth = 2, linestyle = :dash)
    axislegend(ax, position = :rt)
    save(path, fig)
end

function save_focal_cumulative_plot(path::String, all_times, left_sig, right_sig)
    cum_L, cum_R, cum_T, cum_asym = focal_cumulative_series(all_times, left_sig, right_sig)
    fig = Figure(size = (1100, 780), fontsize = 15)
    ax1 = Axis(fig[1, 1], title = "Static baseline cumulative focal signal", xlabel = "Time (s)", ylabel = "Cumulative ∫ (focal signal) dt")
    style_willis_time_axis!(ax1, all_times[end])
    lines!(ax1, all_times, cum_L, label = "Left (cumulative)", linewidth = 2, color = :blue)
    lines!(ax1, all_times, cum_R, label = "Right (cumulative)", linewidth = 2, color = :red)
    lines!(ax1, all_times, cum_T, label = "Total (cumulative)", linewidth = 2, color = :green, linestyle = :dash)
    axislegend(ax1, position = :lt)

    ax2 = Axis(fig[2, 1], title = "Static baseline cumulative asymmetry ∫(L-R)dt", xlabel = "Time (s)", ylabel = "Asymmetry integral")
    style_willis_time_axis!(ax2, all_times[end])
    lines!(ax2, all_times, cum_asym, linewidth = 2, color = :purple, label = "∫(L-R)dt")
    hlines!(ax2, [0.0], color = (:black, 0.35), linestyle = :dot, linewidth = 1)
    axislegend(ax2, position = :lt)
    save(path, fig)
end

function save_asymmetry_plot(path::String, all_times, left_sig, right_sig)
    m = compute_symmetry_metrics(left_sig, right_sig)
    fig = Figure(size = (1100, 760), fontsize = 15)

    ax1 = Axis(fig[1, 1], title = "Static baseline asymmetry trace (left - right)", xlabel = "Time (s)", ylabel = "L - R focal signal")
    style_willis_time_axis!(ax1, all_times[end])
    lines!(ax1, all_times, m.asym, color = :purple, linewidth = 2, label = "L-R")
    hlines!(ax1, [0.0], color = (:black, 0.35), linestyle = :dot, linewidth = 1)
    axislegend(ax1, position = :lt)

    ratio_t = abs.(m.asym) ./ (0.5f0 .* (abs.(left_sig) .+ abs.(right_sig)) .+ 1.0f-8)
    ax2 = Axis(
        fig[2, 1],
        title = @sprintf(
            "Static normalized asymmetry |L-R|/(0.5*(|L|+|R|))  [mean=%.4f, peak=%.4f]",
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

function save_metrics_report(path::String, m)
    open(path, "w") do io
        println(io, "Static focal asymmetry diagnostics")
        println(io, "--------------------------------")
        println(io, @sprintf("mean(|L-R|)                  = %.8e", Float64(m.mean_abs_asym)))
        println(io, @sprintf("peak(|L-R|)                  = %.8e", Float64(m.peak_abs_asym)))
        println(io, @sprintf("mean amplitude               = %.8e", Float64(m.mean_amp)))
        println(io, @sprintf("peak amplitude               = %.8e", Float64(m.peak_amp)))
        println(io, @sprintf("mean asymmetry ratio         = %.8e", Float64(m.asym_ratio_mean)))
        println(io, @sprintf("peak asymmetry ratio         = %.8e", Float64(m.asym_ratio_peak)))
    end
end

function set_initial_design!(env::WillisEnv, design::AbstractDesign)
    env.dynamics = Waves.update_design(env.dynamics, DesignInterpolator(cpu(design)))
    env.signal .*= 0.0f0
    return nothing
end

function collect_static_episode(env::WillisEnv, policy::AbstractPolicy)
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

function episode_signal_series(episode::WillisData)
    t_chunks = Vector{Float32}[]
    signal_chunks = Matrix{Float32}[]
    for i in eachindex(episode.tspans, episode.signals)
        push!(t_chunks, Vector{Float32}(episode.tspans[i]))
        push!(signal_chunks, Matrix{Float32}(episode.signals[i]))
    end
    return flatten_times_and_signals(t_chunks, signal_chunks)
end

function run_analysis!(episode::WillisData; output_dir::String)
    focal_static_path = joinpath(output_dir, "willis_static_focal_static.png")
    focal_cumulative_path = joinpath(output_dir, "willis_static_focal_cumulative.png")
    asymmetry_path = joinpath(output_dir, "willis_static_asymmetry.png")
    report_path = joinpath(output_dir, "willis_static_metrics_report.txt")
    all_times, all_sig = episode_signal_series(episode)
    left_sig = vec(all_sig[1, :])
    right_sig = vec(all_sig[2, :])
    save_focal_static_plot(focal_static_path, all_times, left_sig, right_sig)
    save_focal_cumulative_plot(focal_cumulative_path, all_times, left_sig, right_sig)
    m = save_asymmetry_plot(asymmetry_path, all_times, left_sig, right_sig)
    save_metrics_report(report_path, m)
end

function main()
    storage_path = get(ENV, "WAVES_DATA_PATH", joinpath(@__DIR__, "..", "scratch", "data"))
    dataset_name = get(
        ENV,
        "WAVES_DATASET_NAME",
        "Positional_adjustment_radius=2.0_n=4_freq=243.66621_Ka=2.0_non_overlap=true",
    )
    main_path = joinpath(storage_path, dataset_name)
    env_path = joinpath(main_path, "episodes", "env.bson")
    mpc_episode_path = get(ENV, "WAVES_STATIC_REFERENCE_EPISODE", joinpath(main_path, "willis_mpc_episode.bson"))
    output_dir = mkpath(get(ENV, "WAVES_STATIC_ANALYSIS_OUTDIR", joinpath(main_path, "willis_static_analysis")))
    out_episode_path = joinpath(main_path, "willis_static_episode.bson")

    isfile(env_path) || error("Env file not found: $env_path")
    env = cpu(BSON.load(env_path)[:env])
    reset!(env)

    if isfile(mpc_episode_path)
        mpc_episode = WillisData(path = mpc_episode_path)
        if !isempty(mpc_episode.states)
            set_initial_design!(env, mpc_episode.states[1].design)
            println("Initialized static run from MPC initial design: $mpc_episode_path")
        end
    else
        @warn "Reference MPC episode not found; using env reset design." mpc_episode_path
    end

    zero_policy = ZeroDesignActionPolicy()
    static_episode = collect_static_episode(env, zero_policy)
    save(static_episode, out_episode_path)
    run_analysis!(static_episode; output_dir = output_dir)

    println("Saved static episode: $out_episode_path")
    println("Saved static analysis to: $output_dir")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
