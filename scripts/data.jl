

using ReinforcementLearning
using Flux
using CUDA
using BSON
using FileIO
using Waves

include("willis.jl")

# ---------------------------------------------------------------------------
# Paths & device
# ---------------------------------------------------------------------------

const STORAGE_PATH = get(ENV, "WAVES_DATA_PATH", joinpath(@__DIR__, "..", "scratch", "data"))
const DATA_GPU_DEVICE = parse(Int, get(ENV, "WAVES_DATA_DEVICE", "0"))

Flux.device!(DATA_GPU_DEVICE)

# ---------------------------------------------------------------------------
# Physical / numerical defaults (override via ENV above)
# ---------------------------------------------------------------------------

function read_config()
    # Domain: TwoDim(grid_size, elements) → x,y ∈ [-grid_size, grid_size] (see Waves.TwoDim)
    # Defaults match fully-adjustable n=4 MPC/training layout (see scripts/data_fully_adjustable_n4.sh).
    grid_size = parse(Float32, get(ENV, "WAVES_GRID_SIZE", "20.0"))
    elements = parse(Int, get(ENV, "WAVES_ELEMENTS", "1024"))
    dt = parse(Float64, get(ENV, "WAVES_DT", "1e-5"))
    action_speed = parse(Float32, get(ENV, "WAVES_ACTION_SPEED", "500.0"))
    pml_width = parse(Float32, get(ENV, "WAVES_PML_WIDTH", "5.0"))
    pml_scale = parse(Float32, get(ENV, "WAVES_PML_SCALE", "10000.0"))
    actions = parse(Int, get(ENV, "WAVES_DATA_ACTIONS", "60"))
    integration_steps = parse(Int, get(ENV, "WAVES_DATA_INTEGRATION_STEPS", "100"))
    num_scatterers = parse(Int, get(ENV, "WAVES_NUM_SCATTERERS", "6"))
    c = parse(Float64, get(ENV, "WAVES_SOUND_SPEED", "1531.0"))
    # k = Ka / uniform_radius; freq = k*c/(2π) — uniform_radius is also the fixed radius in position-only mode
    uniform_radius = parse(Float32, get(ENV, "WAVES_UNIFORM_RADIUS", "2.0"))
    ka = parse(Float32, get(ENV, "WAVES_KA", "2.0"))
    circle_radius = parse(Float32, get(ENV, "WAVES_CIRCLE_RADIUS", "8.0"))
    radius_min = parse(Float32, get(ENV, "WAVES_RADIUS_MIN", "0.25"))
    radius_max = parse(Float32, get(ENV, "WAVES_RADIUS_MAX", "1.5"))
    source_x_left = parse(Float32, get(ENV, "WAVES_SOURCE_X_LEFT", "-14.0"))
    source_x_right = parse(Float32, get(ENV, "WAVES_SOURCE_X_RIGHT", "14.0"))
    image_res = parse(Int, get(ENV, "WAVES_IMAGE_RES", "512"))
    # Target episode count (data.jl resumes from max existing + 1). Training (main.jl) defaults need
    # ≥ WAVES_NUM_TRAIN_EPISODES + WAVES_NUM_VAL_EPISODES on disk (e.g. 360+52=412).
    episodes = parse(Int, get(ENV, "WAVES_NUM_EPISODES", "500"))
    # `fully_adjustable` → dataset folder prefix `fully_adjustable_rmin=...` (MPC / main.jl default).
    mode_str = lowercase(strip(get(ENV, "WAVES_SCATTERER_MODE", "fully_adjustable")))
    scatterer_adjustment_mode = if mode_str == "position"
        :position
    else
        :fully_adjustable
    end
    k = ka / uniform_radius
    freq = Float32((k * c) / (2π))
    image_resolution = (image_res, image_res)
    return (;
        grid_size,
        elements,
        dt,
        action_speed,
        pml_width,
        pml_scale,
        actions,
        integration_steps,
        num_scatterers,
        c,
        uniform_radius,
        ka,
        circle_radius,
        radius_min,
        radius_max,
        source_x_left,
        source_x_right,
        freq,
        image_resolution,
        episodes,
        scatterer_adjustment_mode,
    )
end

function dataset_folder_name(cfg)
    n = cfg.num_scatterers
    f = cfg.freq
    ka = cfg.ka
    if cfg.scatterer_adjustment_mode === :position
        return "Positional_adjustment_radius=$(cfg.uniform_radius)_n=$(n)_freq=$(f)_Ka=$(ka)_non_overlap=true"
    end
    return "fully_adjustable_rmin=$(cfg.radius_min)_rmax=$(cfg.radius_max)_n=$(n)_freq=$(f)_Ka=$(ka)_non_overlap=true"
end

# ---------------------------------------------------------------------------
# Design-space builders (episode generation; previously lived in scripts/willis.jl)
# ---------------------------------------------------------------------------

"""Rejection sampling: non-overlapping centers in a disk, for initial Willis layouts."""
function sample_non_overlapping_circular_positions(
    num_scatterers::Int,
    scatterer_radius::Float32,
    circle_radius::Float32,
    max_attempts::Int = 10000,
)
    positions = Matrix{Float32}(undef, num_scatterers, 2)
    min_distance = 2.0f0 * scatterer_radius
    for i in 1:num_scatterers
        attempts = 0
        valid = false
        while !valid && attempts < max_attempts
            attempts += 1
            r = circle_radius * sqrt(rand(Float32))
            θ = 2.0f0 * Float32(π) * rand(Float32)
            x = r * cos(θ)
            y = r * sin(θ)
            valid = true
            for j in 1:(i - 1)
                dx = x - positions[j, 1]
                dy = y - positions[j, 2]
                if sqrt(dx^2 + dy^2) < min_distance
                    valid = false
                    break
                end
            end
            if valid
                positions[i, 1] = x
                positions[i, 2] = y
            end
        end
        if !valid
            error(
                "Failed to place scatterer $i after $max_attempts attempts. " *
                "Try reducing WAVES_NUM_SCATTERERS or increasing WAVES_CIRCLE_RADIUS.",
            )
        end
    end
    return positions
end

function build_moving_scatterers_design_space(
    num_scatterers::Int,
    uniform_radius::Float32,
    circle_radius::Float32,
)
    DESIGN_SPEED = 3.0f0 * AIR
    pos_low = hcat(fill(-circle_radius, num_scatterers), fill(-circle_radius, num_scatterers))
    pos_high = hcat(fill(circle_radius, num_scatterers), fill(circle_radius, num_scatterers))
    r_uniform = fill(uniform_radius, num_scatterers)
    c = fill(DESIGN_SPEED, num_scatterers)
    design_low = AdjustablePositionScatterers(Cylinders(pos_low, r_uniform, c))
    design_high = AdjustablePositionScatterers(Cylinders(pos_high, r_uniform, c))
    return DesignSpace(design_low, design_high)
end

function build_fully_adjustable_scatterers_design_space(
    num_scatterers::Int,
    radius_min::Float32,
    radius_max::Float32,
    circle_radius::Float32,
)
    DESIGN_SPEED = 3.0f0 * AIR
    pos = sample_non_overlapping_circular_positions(num_scatterers, radius_max, circle_radius)
    r_low = fill(radius_min, num_scatterers)
    r_high = fill(radius_max, num_scatterers)
    c = fill(DESIGN_SPEED, num_scatterers)
    low = AdjustableRadiiScatterers(Cylinders(pos, r_low, c))
    high = AdjustableRadiiScatterers(Cylinders(pos, r_high, c))
    return DesignSpace(low, high)
end

function Base.rand(space::DesignSpace{AdjustablePositionScatterers})
    high_pos = cpu(space.high.cylinders.pos)
    high_r = cpu(space.high.cylinders.r)
    num_scatterers = size(high_pos, 1)
    circle_radius = abs(high_pos[1, 1])
    uniform_radius = high_r[1]
    DESIGN_SPEED = 3.0f0 * AIR
    pos = sample_non_overlapping_circular_positions(num_scatterers, uniform_radius, circle_radius)
    r_uniform = fill(uniform_radius, num_scatterers)
    c = fill(DESIGN_SPEED, num_scatterers)
    if CUDA.functional()
        pos = gpu(pos)
        r_uniform = gpu(r_uniform)
        c = gpu(c)
    end
    return AdjustablePositionScatterers(Cylinders(pos, r_uniform, c))
end

function (space::DesignSpace{AdjustablePositionScatterers})(
    design::AdjustablePositionScatterers,
    action::AdjustablePositionScatterers,
)
    clamped_design = clamp(design + action, space.low, space.high)
    high_pos = cpu(space.high.cylinders.pos)
    circle_radius = abs(high_pos[1, 1])
    pos = clamped_design.cylinders.pos
    is_gpu = pos isa CUDA.CuArray
    if is_gpu
        x_coords = pos[:, 1]
        y_coords = pos[:, 2]
        dists = sqrt.(x_coords .^ 2 .+ y_coords .^ 2)
        scales = ifelse.(dists .> circle_radius, circle_radius ./ dists, 1.0f0)
        pos = hcat(x_coords .* scales, y_coords .* scales)
    else
        pos_new = similar(pos)
        for i in 1:size(pos, 1)
            x, y = pos[i, 1], pos[i, 2]
            dist = sqrt(x^2 + y^2)
            if dist > circle_radius
                scale = circle_radius / dist
                pos_new[i, 1] = x * scale
                pos_new[i, 2] = y * scale
            else
                pos_new[i, 1] = x
                pos_new[i, 2] = y
            end
        end
        pos = pos_new
    end
    return AdjustablePositionScatterers(Cylinders(pos, clamped_design.cylinders.r, clamped_design.cylinders.c))
end

function build_design_space(cfg)
    if cfg.scatterer_adjustment_mode === :position
        return build_moving_scatterers_design_space(
            cfg.num_scatterers,
            cfg.uniform_radius,
            cfg.circle_radius,
        )
    end
    return build_fully_adjustable_scatterers_design_space(
        cfg.num_scatterers,
        cfg.radius_min,
        cfg.radius_max,
        cfg.circle_radius,
    )
end

"""Two plane-wave sources for Willis coupling (vertical strips at ±x)."""
function build_plane_wave_sources(dim::TwoDim, freq::Float32, source_x_left::Float32, source_x_right::Float32)
    idx_l = argmin(abs.(dim.x .- source_x_left))
    idx_r = argmin(abs.(dim.x .- source_x_right))
    L = zeros(Float32, size(dim))
    R = zeros(Float32, size(dim))
    L[idx_l, :] .= 1.0f0
    R[idx_r, :] .= 1.0f0
    return Source(L, freq = freq), Source(R, freq = freq)
end

function build_willis_env(cfg)
    dim = TwoDim(cfg.grid_size, cfg.elements)
    design_space = build_design_space(cfg)
    source¹, source² = build_plane_wave_sources(dim, cfg.freq, cfg.source_x_left, cfg.source_x_right)
    dynamics = WillisDynamics(
        dim,
        ambient_speed = WATER,
        pml_width = cfg.pml_width,
        pml_scale = cfg.pml_scale,
        design = rand(design_space),
        source¹ = source¹,
        source² = source²,
    )
    return WillisEnv(
        dim,
        design_space = design_space,
        action_speed = cfg.action_speed,
        dynamics = dynamics,
        actions = cfg.actions,
        integration_steps = cfg.integration_steps,
        dt = Float32(cfg.dt),
        image_resolution = cfg.image_resolution,
    ) |> gpu
end

"""Roll one episode: random policy, store states / actions / time / 2-channel focal signals."""
function generate_willis_episode_data(policy::AbstractPolicy, env::WillisEnv)
    states = WaveEnvState[]
    actions = AbstractDesign[]
    tspans = Vector{Float32}[]
    signals = Matrix{Float32}[]
    reset!(env)
    while !is_terminated(env)
        action = policy(env)
        tspan = build_tspan(time(env), env.dt, env.integration_steps)
        push!(states, cpu(state(env)))
        push!(actions, cpu(action))
        push!(tspans, tspan)
        env(action)
        push!(signals, cpu(env.signal))
    end
    return WillisData(states, actions, tspans, signals)
end

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

function main()
    cfg = read_config()
    name = get(ENV, "WAVES_DATASET_NAME", dataset_folder_name(cfg))
    # main.jl loads env from <STORAGE_PATH>/<name>/episodes/env.bson
    data_path = mkpath(joinpath(STORAGE_PATH, name, "episodes"))

    println("=== Willis data generation ===")
    println("  Dataset folder: ", joinpath(STORAGE_PATH, name))
    println("  Scatterer mode: ", cfg.scatterer_adjustment_mode)
    println("  n=$(cfg.num_scatterers), Ka=$(cfg.ka), freq=$(cfg.freq), actions=$(cfg.actions), steps=$(cfg.integration_steps)")
    println("  Episodes target: $(cfg.episodes)")
    println("  GPU device: ", DATA_GPU_DEVICE)

    println("Building WillisEnv...")
    env = build_willis_env(cfg)
    policy = RandomDesignPolicy(action_space(env))

    BSON.bson(joinpath(data_path, "env.bson"), env = cpu(env))
    println("Saved: ", joinpath(data_path, "env.bson"))

    existing_episodes = Int[]
    if isdir(data_path)
        for d in readdir(data_path)
            if startswith(d, "episode") && isdir(joinpath(data_path, d))
                ep_num = tryparse(Int, replace(d, "episode" => ""))
                if ep_num !== nothing
                    f = joinpath(data_path, d, "episode.bson")
                    if isfile(f)
                        push!(existing_episodes, ep_num)
                    end
                end
            end
        end
    end

    start_episode = if !isempty(existing_episodes)
        mx = maximum(existing_episodes)
        println("Resuming after existing episodes (max $mx)")
        mx + 1
    else
        1
    end

    println("Generating episodes $start_episode:$(cfg.episodes) ...")
    for i in start_episode:cfg.episodes
        ep_dir = mkpath(joinpath(data_path, "episode$i"))
        episode_file = joinpath(ep_dir, "episode.bson")
        if isfile(episode_file)
            println("Episode $i exists, skip")
            continue
        end
        @time ep = generate_willis_episode_data(policy, env)
        BSON.bson(
            episode_file,
            states = ep.states,
            actions = ep.actions,
            tspans = ep.tspans,
            signals = ep.signals,
        )
        println("Episode $i done: $(length(ep)) steps")
    end
    println("=== Finished ===")
end

main()
