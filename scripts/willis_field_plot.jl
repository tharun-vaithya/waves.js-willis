using BSON
using CairoMakie
using Waves
using FileIO

include("willis.jl")

"""
    julia --project=. scripts/willis_field_plot.jl <episode_file_path>

Load a Willis episode and save static field plots similar to the MATLAB
`TotalField_pressure_*.m` scripts:

- Real part of total field with jet colormap and symmetric color limits
- Magnitude of total field with jet colormap and [0, max] color limits
"""
function main()
    if length(ARGS) < 1
        error("Usage: julia scripts/willis_field_plot.jl <episode_file_path>")
    end

    episode_path = ARGS[1]
    if !isabspath(episode_path)
        episode_path = abspath(episode_path)
    end

    # Infer env.bson location from episode path (same logic style as render_episode.jl)
    episode_dir = dirname(episode_path)         # .../episode1
    episodes_dir = dirname(episode_dir)         # .../episodes
    dataset_root = dirname(episodes_dir)        # .../willis_actions=...

    possible_env_paths = [
        joinpath(episodes_dir, "env.bson"),
        joinpath(episode_dir, "env.bson"),
        joinpath(dataset_root, "env.bson"),
    ]

    env_path = nothing
    for p in possible_env_paths
        if isfile(p)
            env_path = p
            break
        end
    end
    env_path === nothing && error("env.bson not found. Tried:\n" * join(["  - $p\n" for p in possible_env_paths]))

    println("Loading env from: $env_path")
    env_data = BSON.load(env_path)
    env = cpu(env_data[:env])
    dim = env.dim

    # Force entire env to CPU so replay never triggers CUDA (design + action must both be CPU).
    # 1) Wave buffer: ensure env.wave[end] isa Array so env() uses CPU action.
    wave_size = (length(dim.x), length(dim.y), 24)
    empty!(env.wave)
    fill!(env.wave, zeros(Float32, wave_size))

    # 2) Design space bounds to CPU so clamp(design+action, low, high) stays on CPU.
    ds = env.design_space
    if ds isa DesignSpace{AdjustablePositionScatterers}
        lo, hi = ds.low, ds.high
        env.design_space = DesignSpace(
            AdjustablePositionScatterers(Cylinders(cpu(lo.cylinders.pos), cpu(lo.cylinders.r), cpu(lo.cylinders.c))),
            AdjustablePositionScatterers(Cylinders(cpu(hi.cylinders.pos), cpu(hi.cylinders.r), cpu(hi.cylinders.c)))
        )
    end

    println("Loading Willis episode from: $episode_path")
    episode = WillisData(; path = episode_path)

    actions_cpu = map(episode.actions) do a
        if a isa AdjustablePositionScatterers
            cyl = a.cylinders
            cyl_cpu = Cylinders(cpu(cyl.pos), cpu(cyl.r), cpu(cyl.c))
            return AdjustablePositionScatterers(cyl_cpu)
        else
            return cpu(a)
        end
    end

    # Re-simulate episode to recover full wave fields (incident + total).
    println("Replaying episode to reconstruct fields...")
    RLBase.reset!(env)
    # 3) Force initial design to CPU (rand(design_space) can return GPU when CUDA.functional()).
    design0 = env.dynamics.design(0.0f0)
    if design0 isa AdjustablePositionScatterers
        design0_cpu = AdjustablePositionScatterers(Cylinders(cpu(design0.cylinders.pos), cpu(design0.cylinders.r), cpu(design0.cylinders.c)))
    else
        design0_cpu = cpu(design0)
    end
    env.dynamics = Waves.update_design(env.dynamics, DesignInterpolator(design0_cpu))

    for a in actions_cpu
        env(a)
    end

    # env.wave[end] has shape (Nx, Ny, 24): [inc1(1:6), tot1(7:12), inc2(13:18), tot2(19:24)]
    u_full = cpu(env.wave[end])

    u_inc1 = u_full[:, :, 1]
    u_tot1 = u_full[:, :, 7]
    u_inc2 = u_full[:, :, 13]
    u_tot2 = u_full[:, :, 19]

    # Total and scattered fields (sum over the two sources)
    p_inc = u_inc1 .+ u_inc2
    p_total = u_tot1 .+ u_tot2
    p_scattered = p_total .- p_inc

    abs_p = abs.(p_total)
    abs_p_sc = abs.(p_scattered)

    z_extreme = maximum(abs.(p_total))
    z_extreme = z_extreme == 0 ? one(Float32) : z_extreme
    z_sc_extreme = maximum(abs.(p_scattered))
    z_sc_extreme = z_sc_extreme == 0 ? one(Float32) : z_sc_extreme

    # Current scatterer design (for overlay) from final state
    s_final = episode.states[end]
    design = cpu(s_final.design)

    # Output directory and filenames
    out_dir = episode_dir
    real_png = joinpath(out_dir, "field_real.png")
    abs_png = joinpath(out_dir, "field_abs.png")
    sc_real_png = joinpath(out_dir, "field_scattered_real.png")
    sc_abs_png = joinpath(out_dir, "field_scattered_abs.png")

    # Real(p_total) ~ MATLAB figure(12)
    fig1 = Figure(resolution = (1200, 1000))
    ax1 = Axis(fig1[1, 1],
        title = "Re(p_{total})",
        xlabel = "x (m)",
        ylabel = "y (m)")
    hm1 = heatmap!(ax1, dim.x, dim.y, real(p_total),
        colormap = :jet,
        colorrange = (-z_extreme, z_extreme))
    mesh!(ax1, design)
    Colorbar(fig1[1, 2], hm1, label = "Re(p)")
    save(real_png, fig1)
    println("Saved real field plot to: $real_png")

    # |p_total| ~ MATLAB figure(14)
    fig2 = Figure(resolution = (1200, 1000))
    ax2 = Axis(fig2[1, 1],
        title = "|p_{total}|",
        xlabel = "x (m)",
        ylabel = "y (m)")
    hm2 = heatmap!(ax2, dim.x, dim.y, abs_p,
        colormap = :jet,
        colorrange = (0.0, z_extreme))
    mesh!(ax2, design)
    Colorbar(fig2[1, 2], hm2, label = "|p|")
    save(abs_png, fig2)
    println("Saved magnitude field plot to: $abs_png")

    # Real(scattered) field
    fig3 = Figure(resolution = (1200, 1000))
    ax3 = Axis(fig3[1, 1],
        title = "Re(p_{scattered})",
        xlabel = "x (m)",
        ylabel = "y (m)")
    hm3 = heatmap!(ax3, dim.x, dim.y, real(p_scattered),
        colormap = :jet,
        colorrange = (-z_sc_extreme, z_sc_extreme))
    mesh!(ax3, design)
    Colorbar(fig3[1, 2], hm3, label = "Re(p_sc)")
    save(sc_real_png, fig3)
    println("Saved scattered real field plot to: $sc_real_png")

    # |p_scattered|
    fig4 = Figure(resolution = (1200, 1000))
    ax4 = Axis(fig4[1, 1],
        title = "|p_{scattered}|",
        xlabel = "x (m)",
        ylabel = "y (m)")
    hm4 = heatmap!(ax4, dim.x, dim.y, abs_p_sc,
        colormap = :jet,
        colorrange = (0.0, z_sc_extreme))
    mesh!(ax4, design)
    Colorbar(fig4[1, 2], hm4, label = "|p_sc|")
    save(sc_abs_png, fig4)
    println("Saved scattered magnitude field plot to: $sc_abs_png")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end

