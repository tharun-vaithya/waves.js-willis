# Homogeneous Willis baseline (NoDesign): focal scattered metric ~ 0; report amplitude via
#   (A) peak |U_tot| at grid nodes nearest (±10, 0) m, and
#   (B) Gaussian-weighted RMS sqrt(∫ u^2 w dA / ∫ w dA) on each focal patch.
# Also reports ∫∫ u^2 w dA (energy) as in WillisEnv.
#
# Run from repo root:
#   WAVES_CPU_ONLY=1 julia --project=. scripts/willis_no_scatterers_focal_baseline.jl [out_dir]
#
using Flux
using Printf
using Waves
using ReinforcementLearning

include(joinpath(@__DIR__, "improved_model.jl"))
include(joinpath(@__DIR__, "willis.jl"))

"""Peak |U_tot| on the grid cell nearest focal centers (10,0) and (−10,0); max over sub-steps in this chunk."""
function peak_total_amplitude_at_focals(u, dim::TwoDim)
    x = cpu(dim.x)
    y = cpu(dim.y)
    ix10 = argmin(abs.(x .- 10.0f0))
    ixm10 = argmin(abs.(x .- (-10.0f0)))
    iy0 = argmin(abs.(y .- 0.0f0))
    ucpu = cpu(u)
    # channels 7 and 19 = total-field U for source 1 and 2
    peak_L = maximum(abs.(ucpu[ix10, iy0, 7, :]))
    peak_R = maximum(abs.(ucpu[ixm10, iy0, 19, :]))
    return Float32(peak_L), Float32(peak_R)
end

"""Mirror `WillisEnv` step and return focal integrals for scattered, total, and incident (per channel)."""
function willis_step_focal_integrals!(env::WillisEnv, action::AbstractDesign)
    ti = time(env)
    tspan = Waves.build_tspan(env)
    design = env.dynamics.design(ti)
    design_cpu = _design_to_cpu_safe(design)
    action_cpu = _design_to_cpu_safe(action)
    next_design_cpu = env.design_space(design_cpu, action_cpu)
    next_design = env.wave[end] isa Array ? next_design_cpu : transfer_design_to_gpu(next_design_cpu)
    interp = DesignInterpolator(design, next_design, ti, tspan[end])
    env.dynamics = update_design(env.dynamics, interp)
    iter = Integrator(runge_kutta, env.dynamics, ti, env.dt, env.integration_steps)
    u = iter(env.wave[end])
    push!(env.wave, u[:, :, :, end])

    u_inc = u[:, :, [1, 13], :]
    u_tot = u[:, :, [7, 19], :]
    u_sc = (u_tot .- u_inc) .^ 2

    dim = cpu(env.dim)
    dx = Flux.mean(diff(dim.x))
    dy = Flux.mean(diff(dim.y))
    w = env.focal  # (H, W, 2); broadcasts with (H, W, 2, T)

    int_sc = dropdims(sum(u_sc .* w, dims = (1, 2)), dims = (1, 2)) * dx * dy
    int_tot = dropdims(sum(u_tot .^ 2 .* w, dims = (1, 2)), dims = (1, 2)) * dx * dy
    int_inc = dropdims(sum(u_inc .^ 2 .* w, dims = (1, 2)), dims = (1, 2)) * dx * dy

    env.signal = int_sc
    env.time_step += env.integration_steps
    peak_L, peak_R = peak_total_amplitude_at_focals(u, cpu(env.dim))
    return tspan, int_sc, int_tot, int_inc, peak_L, peak_R
end

function flatten_times_and_signals(t_chunks, signal_chunks)
    @assert length(t_chunks) == length(signal_chunks)
    if length(t_chunks) == 1
        return t_chunks[1], signal_chunks[1]
    end
    all_times = vec(flatten_repeated_last_dim(hcat(t_chunks...)))
    all_sig = signal_chunks[1]
    for i in 2:length(signal_chunks)
        all_sig = hcat(all_sig, signal_chunks[i][:, 2:end])
    end
    n_t = length(all_times)
    n_s = size(all_sig, 2)
    n_t == n_s || error("time/signal length mismatch: $n_t vs $n_s")
    return all_times, all_sig
end

function main()
    out = length(ARGS) ≥ 1 ? ARGS[1] : joinpath(@__DIR__, "..", "scratch", "willis_no_scatterers_baseline")
    mkpath(out)
    report_path = joinpath(out, "willis_no_scatterers_focal_report.txt")

    force_cpu = parse(Bool, get(ENV, "WAVES_CPU_ONLY", "1"))
    device = force_cpu ? cpu : gpu

    grid_size = 20.0f0
    elements = 1024
    dt = 1.0f-5
    action_speed = 500.0f0
    pml_width = 5.0f0
    pml_scale = 10000.0f0
    integration_steps = 100
    image_resolution = (512, 512)
    target_sim_time_s = 0.10f0
    n_actions = max(1, ceil(Int, target_sim_time_s / (Float32(integration_steps) * dt)))

    scatterer_radius = 2.0f0
    ka = 0.5f0
    c_sound = 1531.0f0
    k = ka / scatterer_radius
    freq = Float32((k * c_sound) / (2π))

    dim = TwoDim(grid_size, elements)
    idxL = argmin(abs.(dim.x .- (-14.0f0)))
    idxR = argmin(abs.(dim.x .- 14.0f0))
    plane_wave_left = zeros(Float32, size(dim))
    plane_wave_left[idxL, :] .= 1.0f0
    plane_wave_right = zeros(Float32, size(dim))
    plane_wave_right[idxR, :] .= 1.0f0
    source¹ = Source(plane_wave_left, freq = freq)
    source² = Source(plane_wave_right, freq = freq)

    design_space = DesignSpace(NoDesign(), NoDesign())
    dynamics = WillisDynamics(
        dim,
        ambient_speed = WATER,
        pml_width = pml_width,
        pml_scale = pml_scale,
        design = NoDesign(),  # constructor wraps with DesignInterpolator internally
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
    zero_action = zero(rand(action_space(env)))

    t_chunks = Vector{Float32}[]
    sc_chunks = Matrix{Float32}[]
    tot_chunks = Matrix{Float32}[]
    inc_chunks = Matrix{Float32}[]
    peak_L_chunks = Float32[]
    peak_R_chunks = Float32[]

    reset!(env)
    while !is_terminated(env)
        tspan, int_sc, int_tot, int_inc, pkL, pkR = willis_step_focal_integrals!(env, zero_action)
        push!(t_chunks, Vector{Float32}(cpu(tspan)))
        push!(sc_chunks, Matrix{Float32}(cpu(int_sc)))
        push!(tot_chunks, Matrix{Float32}(cpu(int_tot)))
        push!(inc_chunks, Matrix{Float32}(cpu(int_inc)))
        push!(peak_L_chunks, pkL)
        push!(peak_R_chunks, pkR)
    end

    all_t, sc_sig = flatten_times_and_signals(t_chunks, sc_chunks)
    _, tot_sig = flatten_times_and_signals(t_chunks, tot_chunks)
    _, inc_sig = flatten_times_and_signals(t_chunks, inc_chunks)

    scL, scR = vec(sc_sig[1, :]), vec(sc_sig[2, :])
    totL, totR = vec(tot_sig[1, :]), vec(tot_sig[2, :])
    incL, incR = vec(inc_sig[1, :]), vec(inc_sig[2, :])

    # Gaussian-weighted RMS amplitude: sqrt( ∫ u^2 w dA / ∫ w dA )  (same w as focal mask)
    dim_cpu = cpu(env.dim)
    dx = Flux.mean(diff(dim_cpu.x))
    dy = Flux.mean(diff(dim_cpu.y))
    w = cpu(env.focal)
    mass_L = sum(w[:, :, 1]) * dx * dy
    mass_R = sum(w[:, :, 2]) * dx * dy
    rms_L = sqrt.(totL ./ (mass_L .+ 1.0f-20))
    rms_R = sqrt.(totR ./ (mass_R .+ 1.0f-20))
    rms_inc_L = sqrt.(incL ./ (mass_L .+ 1.0f-20))
    rms_inc_R = sqrt.(incR ./ (mass_R .+ 1.0f-20))

    open(report_path, "w") do io
        println(io, "Willis homogeneous baseline (NoDesign / no scatterers)")
        println(io, "------------------------------------------------------")
        println(io, @sprintf("Frequency f = %.6f Hz  (ka=%.3f, scatterer_radius=%.3f m, c=%.1f m/s)", Float64(freq), Float64(ka), Float64(scatterer_radius), Float64(c_sound)))
        println(io, "Same focal weighting as WillisEnv: Gaussian at (10,0) and (-10,0);")
        println(io, "Energy integrals use u^2 dx dy (model units). Source strip amplitude = 1.0f0.")
        println(io, "")
        println(io, "Amplitude A — peak |U_tot| at grid node nearest (x,y) = (10,0) [left] and (-10,0) [right]:")
        println(io, @sprintf("  left  global max over run = %.8e", Float64(maximum(peak_L_chunks))))
        println(io, @sprintf("  right global max over run = %.8e", Float64(maximum(peak_R_chunks))))
        println(io, "")
        println(io, "Amplitude B — Gaussian-weighted RMS of U_tot on focal patch: sqrt(∫ u^2 w dA / ∫ w dA):")
        println(io, @sprintf("  left  mean=%.8e peak=%.8e", Float64(mean(rms_L)), Float64(maximum(rms_L))))
        println(io, @sprintf("  right mean=%.8e peak=%.8e", Float64(mean(rms_R)), Float64(maximum(rms_R))))
        println(io, "")
        println(io, "Same RMS for incident field (should match B in homogeneous medium):")
        println(io, @sprintf("  left  mean=%.8e peak=%.8e", Float64(mean(rms_inc_L)), Float64(maximum(rms_inc_L))))
        println(io, @sprintf("  right mean=%.8e peak=%.8e", Float64(mean(rms_inc_R)), Float64(maximum(rms_inc_R))))
        println(io, "")
        println(io, "Focal scattered energy ∫∫(p_tot - p_inc)^2 dA (should be ~0):")
        println(io, @sprintf("  left  mean=%.8e peak=%.8e", Float64(mean(scL)), Float64(maximum(scL))))
        println(io, @sprintf("  right mean=%.8e peak=%.8e", Float64(mean(scR)), Float64(maximum(scR))))
        println(io, "")
        println(io, "Focal total-field energy ∫∫ p_tot^2 dA (reference 'amplitude' scale):")
        println(io, @sprintf("  left  mean=%.8e peak=%.8e", Float64(mean(totL)), Float64(maximum(totL))))
        println(io, @sprintf("  right mean=%.8e peak=%.8e", Float64(mean(totR)), Float64(maximum(totR))))
        println(io, "")
        println(io, "Focal incident-field energy ∫∫ p_inc^2 dA (should match total here):")
        println(io, @sprintf("  left  mean=%.8e peak=%.8e", Float64(mean(incL)), Float64(maximum(incL))))
        println(io, @sprintf("  right mean=%.8e peak=%.8e", Float64(mean(incR)), Float64(maximum(incR))))
    end

    println("Wrote: ", report_path)
end

main()
