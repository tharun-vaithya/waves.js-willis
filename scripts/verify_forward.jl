# Forward-model verification: PDE + episode BSON + surrogate (one window) + surrogate (many windows, mean).
#
# §1–2 when curves look flat: still valid *smoke tests* (no NaNs, shapes, integrator + BSON I/O).
#   Scattered focal energy is often ~0 right after reset / early steps — that does not mean the
#   PDE or dataset is wrong. For a more interesting §1 plot, raise WAVES_VERIFY_PHYSICS_STEPS.
#   §2’s episode plot uses the same sliding-window index as §3 (auto = asymmetry-rich).
#
# Checkpoint resolution (first match wins):
#   1) WAVES_VERIFY_MODEL — absolute or relative path to model.bson
#   2) WAVES_MODEL_RUN_DIR + WAVES_VERIFY_EPOCH (default epoch_158) → <run>/<epoch>/model.bson
#   3) Auto: under <dataset>/models/RERUN/<run>/ try WAVES_VERIFY_EPOCH, else newest run + highest epoch_*
#
# Usage:
#   julia --project=. scripts/verify_forward.jl
#   bash scripts/verify_forward.sh
#
# ENV (common with data.jl / main.jl):
#   WAVES_DATA_PATH, WAVES_DATASET_NAME
#   WAVES_VERIFY_DEVICE     — GPU id for Flux.device! (default 0)
#   WAVES_VERIFY_CPU_ONLY   — if 1, CPU only (no Flux.device! / no gpu(model))
#   WAVES_VERIFY_PHYSICS_STEPS — env rollout steps for §1 plot (default 24; more → leave cold start)
#   WAVES_VERIFY_EPISODE    — episode BSON index (default 81; early episodes often ~0 focal)
#   WAVES_HORIZON           — sliding window for surrogate check (default 20)
#   WAVES_VERIFY_WINDOW     — prepare_data window; 0 = auto (max asymmetry score, like main.jl)
#   WAVES_VERIFY_MODEL      — optional explicit model.bson
#   WAVES_MODEL_RUN_DIR     — optional training run directory (see main.jl MODEL_PATH)
#   WAVES_VERIFY_EPOCH      — default epoch_158
#   WAVES_VERIFY_AGG_WINDOWS — §4: how many windows to average (default 64)
#   WAVES_VERIFY_AGG_MODE   — "even" (spread along episode) or "random" (default even)
#   WAVES_VERIFY_AGG_SEED   — seed for random mode (default 42)
#
# Outputs (under scratch/verify_forward/<dataset>/):
#   verify_report.txt, physics_rollout.png, episode_sample.png, surrogate_compare.png,
#   surrogate_aggregate.png, surrogate_compare_mean.png & surrogate_compare_full.png (same episode-time mean curves; titles differ)

using BSON
using CairoMakie
using CUDA
using FileIO
using Flux
using Flux: cpu, gpu
using Random
using Statistics
using Waves: flatten_repeated_last_dim

include("willis.jl")

const STORAGE_PATH = get(ENV, "WAVES_DATA_PATH", joinpath(@__DIR__, "..", "scratch", "data"))
const DEFAULT_DATASET =
    "Positional_adjustment_radius=2.0_n=4_freq=243.66621_Ka=2.0_non_overlap=true"

const PLOT_SCALE_OVERRIDE = parse(Float32, get(ENV, "WAVES_PLOT_SCALE", "0"))

"""
Pick a plot scaling factor so small focal values become O(1) on the y-axis.
This is plot-only: it does not affect training-style losses or metrics.
"""
function plot_scale_from_maxabs(maxabs::Float32)::Tuple{Float32, Int}
    if PLOT_SCALE_OVERRIDE > 0
        return (PLOT_SCALE_OVERRIDE, 0)
    end
    if !(isfinite(maxabs)) || maxabs <= 0
        return (1.0f0, 0)
    end
    # maxabs ~ 10^p => choose scale ~ 10^-p so maxabs*scale ~ 1
    p = floor(Int, log10(Float64(maxabs)))
    pow10 = -p
    scale = 10.0f0 ^ pow10
    return (scale, pow10)
end

function verify_select_device!()
    if parse(Bool, get(ENV, "WAVES_VERIFY_CPU_ONLY", "0"))
        @info "WAVES_VERIFY_CPU_ONLY=1 — CPU verification."
        return false
    end
    if CUDA.functional()
        id = parse(Int, get(ENV, "WAVES_VERIFY_DEVICE", "0"))
        Flux.device!(id)
        @info "Using GPU via Flux.device!($id)."
        return true
    end
    @warn "CUDA not functional — CPU verification."
    return false
end

function logline!(lines::Vector{String}, msg::String)
    println(msg)
    push!(lines, msg)
end

function _epoch_num_from_dir(name::String)
    m = match(r"^epoch_(\d+)$", name)
    m === nothing && return nothing
    return parse(Int, m.captures[1])
end

"""Return a path to model.bson for section 3, or error with a short hint."""
function resolve_verify_model_path(main_path::String, report_lines::Vector{String})::String
    explicit = strip(get(ENV, "WAVES_VERIFY_MODEL", ""))
    if !isempty(explicit)
        p = isabspath(explicit) ? explicit : abspath(explicit)
        isfile(p) || error("WAVES_VERIFY_MODEL not found: $(p)")
        logline!(report_lines, "Checkpoint (WAVES_VERIFY_MODEL): $(p)")
        return p
    end

    epoch = strip(get(ENV, "WAVES_VERIFY_EPOCH", "epoch_158"))
    run_dir_env = strip(get(ENV, "WAVES_MODEL_RUN_DIR", ""))
    if !isempty(run_dir_env)
        cand = joinpath(run_dir_env, epoch, "model.bson")
        isfile(cand) ||
            error(
                "No model at $(cand). Check WAVES_MODEL_RUN_DIR and WAVES_VERIFY_EPOCH, or set WAVES_VERIFY_MODEL.",
            )
        logline!(report_lines, "Checkpoint (WAVES_MODEL_RUN_DIR): $(cand)")
        return cand
    end

    rerun_root = joinpath(main_path, "models", "RERUN")
    isdir(rerun_root) ||
        error(
            "No training run found under $(rerun_root). Run scripts/main.jl or set WAVES_VERIFY_MODEL / WAVES_MODEL_RUN_DIR.",
        )

    run_subs = sort(
        filter(isdir, [joinpath(rerun_root, d) for d in readdir(rerun_root)]),
        by = d -> stat(d).mtime,
        rev = true,
    )
    isempty(run_subs) && error("Empty RERUN directory: $(rerun_root)")

    for sd in run_subs
        cand = joinpath(sd, epoch, "model.bson")
        if isfile(cand)
            logline!(report_lines, "Checkpoint (auto, requested $(epoch)): $(cand)")
            return cand
        end
    end

    # Newest run: pick highest epoch_* that contains model.bson
    newest = run_subs[1]
    epoch_dirs =
        filter(isdir, [joinpath(newest, d) for d in readdir(newest)]) |>
        d -> filter(x -> isfile(joinpath(x, "model.bson")), d)
    isempty(epoch_dirs) &&
        error(
            "No epoch_*/model.bson under $(newest). Train or set WAVES_VERIFY_MODEL. " *
                "Tried epoch=$(epoch) in all RERUN subfolders.",
        )
    scores = [something(_epoch_num_from_dir(basename(d)), -1) for d in epoch_dirs]
    picked = epoch_dirs[argmax(scores)]
    cand = joinpath(picked, "model.bson")
    logline!(
        report_lines,
        "Checkpoint (auto, $(epoch) missing — using $(basename(picked))): $(cand)",
    )
    return cand
end

"""Same idea as select_informative_windows in main.jl — pick windows rich in L/R asymmetry."""
function verify_window_score(sig::AbstractMatrix{Float32})
    diff = sig[1, :] .- sig[2, :]
    ad = abs.(diff)
    amp = max.(abs.(sig[1, :]), abs.(sig[2, :]))
    sstd = length(ad) > 1 ? std(ad) : 0.0f0
    return 1.4f0 * maximum(ad) + 0.85f0 * mean(ad) + 0.25f0 * sstd + 0.18f0 * maximum(amp)
end

function resolve_verify_window(y::Vector{<:AbstractMatrix{Float32}}, report_lines::Vector{String})::Int
    n = length(y)
    n > 0 || error("prepare_data returned no windows (episode shorter than horizon?).")
    raw = parse(Int, get(ENV, "WAVES_VERIFY_WINDOW", "0"))
    if raw > 0
        raw <= n || error("WAVES_VERIFY_WINDOW=$raw invalid (1..$n).")
        logline!(report_lines, "  Using WAVES_VERIFY_WINDOW=$raw (from env).")
        return raw
    end
    scores = [verify_window_score(yt) for yt in y]
    w = argmax(scores)
    logline!(
        report_lines,
        "  Auto WAVES_VERIFY_WINDOW=$w / $n (max asymmetry-rich score=$(round(scores[w]; sigdigits=4)); early windows are often ~0 focal).",
    )
    return w
end

"""Single-window forward pass: same loss as training + unscaled RMS L/R (for diagnostics)."""
function surrogate_eval_window(model, use_gpu::Bool, s, a, t, y, win::Int)
    state = s[win]
    actions = a[win]
    tspan = t[win]
    target = y[win]
    state_g = use_gpu ? transfer_to_gpu(state) : state
    actions_g = use_gpu ? transfer_action_sequence_to_gpu(actions) : actions
    tspan_g = use_gpu ? CUDA.cu(tspan) : tspan
    pred_raw = cpu(Base.invokelatest(model, [state_g], [actions_g], [tspan_g]))
    if size(pred_raw, 2) != 2
        error("Expected 2-channel prediction, got size $(size(pred_raw)).")
    end
    y_scaled = willis_targets_scaled_batch([target], [tspan])
    y_scaled === nothing && error("willis_targets_scaled_batch returned nothing.")
    total, ch_mse, asym_mse, peak_mse = willis_focal_loss_components(pred_raw, y_scaled)
    t_flat = vec(cpu(flatten_repeated_last_dim(tspan)))
    pred_plot = pred_raw ./ WILLIS_ASYMMETRY_SCALE
    left_hat = vec(pred_plot[:, 1, 1])
    right_hat = vec(pred_plot[:, 2, 1])
    left_gt = vec(y_scaled[:, 1, 1]) ./ WILLIS_ASYMMETRY_SCALE
    right_gt = vec(y_scaled[:, 2, 1]) ./ WILLIS_ASYMMETRY_SCALE
    # Plot-only alignment: remove initial bias so prediction starts at Ground Truth t0.
    left_hat_aligned = left_hat .- left_hat[1] .+ left_gt[1]
    right_hat_aligned = right_hat .- right_hat[1] .+ right_gt[1]
    rm_L = sqrt(mean((left_hat .- left_gt) .^ 2))
    rm_R = sqrt(mean((right_hat .- right_gt) .^ 2))
    rm_L_aligned = sqrt(mean((left_hat_aligned .- left_gt) .^ 2))
    rm_R_aligned = sqrt(mean((right_hat_aligned .- right_gt) .^ 2))
    return (;
        total,
        ch_mse,
        asym_mse,
        peak_mse,
        rm_L,
        rm_R,
        rm_L_aligned,
        rm_R_aligned,
        t_flat,
        left_gt,
        left_hat,
        left_hat_aligned,
        right_gt,
        right_hat,
        right_hat_aligned,
    )
end

function pick_aggregate_window_indices(
    nw::Int,
    n_pick::Int,
    mode::AbstractString,
    seed::Int,
)::Vector{Int}
    nw >= 1 || return Int[]
    n = min(max(1, n_pick), nw)
    mode_s = lowercase(String(mode))
    if mode_s == "random"
        rng = MersenneTwister(seed)
        p = randperm(rng, nw)
        return sort!(p[1:n])
    end
    if n == 1
        return [1]
    end
    v = unique(round.(Int, range(1, nw; length = n)))
    return sort!(v)
end

function main()
    use_gpu = verify_select_device!()
    dataset = get(ENV, "WAVES_DATASET_NAME", DEFAULT_DATASET)
    main_path = joinpath(STORAGE_PATH, dataset)
    data_path = joinpath(main_path, "episodes")
    env_path = joinpath(data_path, "env.bson")
    out_root = mkpath(joinpath(@__DIR__, "..", "scratch", "verify_forward", dataset))

    report_lines = String[]
    logline!(report_lines, "Waves.jl verify_forward — $(dataset)")
    logline!(report_lines, "Output directory: $(out_root)")

    isfile(env_path) || error("Missing env.bson. Generate data first:\n  julia --project=. scripts/data.jl\nExpected: $(env_path)")

    # --- 1) PDE (WillisEnv) rollout ---
    logline!(report_lines, "")
    logline!(report_lines, "=== 1) PDE forward model (WillisEnv / WillisDynamics) ===")
    logline!(
        report_lines,
        "  (Smoke test: finite outputs + shape; flat early focal is common — increase WAVES_VERIFY_PHYSICS_STEPS if plot is a flatline.)",
    )
    Random.seed!(parse(Int, get(ENV, "WAVES_SEED", "42")))
    if use_gpu
        try
            CUDA.seed!(parse(Int, get(ENV, "WAVES_SEED", "42")))
        catch
        end
    end

    env_cpu = BSON.load(env_path)[:env]
    env = use_gpu ? gpu(env_cpu) : cpu(env_cpu)
    reset!(env)
    policy = RandomDesignPolicy(action_space(env))
    n_steps = parse(Int, get(ENV, "WAVES_VERIFY_PHYSICS_STEPS", "24"))

    t_chunks = Vector{Vector{Float32}}()
    sig_chunks = Vector{Matrix{Float32}}()
    for _ in 1:n_steps
        a = policy(env)
        tspan, _ = env(a)
        push!(t_chunks, Vector{Float32}(collect(tspan)))
        push!(sig_chunks, Matrix{Float32}(cpu(env.signal)))
    end

    t_all = Float32[]
    L_all = Float32[]
    R_all = Float32[]
    for (ts, S) in zip(t_chunks, sig_chunks)
        if size(S, 2) != length(ts)
            error("Signal width $(size(S,2)) != length(tspan) $(length(ts)) — env integration mismatch.")
        end
        append!(t_all, ts)
        append!(L_all, Vector{Float32}(S[1, :]))
        append!(R_all, Vector{Float32}(S[2, :]))
    end

    phys_ok = all(isfinite, t_all) && all(isfinite, L_all) && all(isfinite, R_all)
    logline!(
        report_lines,
        "Rollout: $(n_steps) actions, $(length(t_all)) time samples | finite signals: $(phys_ok)",
    )
    logline!(
        report_lines,
        "  focal L: min=$(minimum(L_all)) max=$(maximum(L_all)) mean=$(mean(L_all))",
    )
    logline!(
        report_lines,
        "  focal R: min=$(minimum(R_all)) max=$(maximum(R_all)) mean=$(mean(R_all))",
    )
    phys_ok || error("PDE rollout produced non-finite focal signals — check dt / grid / sources.")
    if all(iszero, L_all) && all(iszero, R_all)
        logline!(
            report_lines,
            "  Note: focal L/R are all 0 over this short rollout — common right after reset (incident≈total in focal masks until scatter builds up).",
        )
    end

    scale_pde, _ = plot_scale_from_maxabs(max(maximum(abs.(L_all)), maximum(abs.(R_all))))

    fig_p = Figure(; size = (900, 520), figure_padding = 10)
    ax1 = Axis(fig_p[1, 1]; xlabel = "Time (s)", ylabel = "Focal (scaled)", title = "PDE: left focal scattered energy")
    lines!(ax1, t_all, L_all .* scale_pde; color = :steelblue, linewidth = 2)
    ax2 = Axis(fig_p[2, 1]; xlabel = "Time (s)", ylabel = "Focal (scaled)", title = "PDE: right focal scattered energy")
    lines!(ax2, t_all, R_all .* scale_pde; color = :firebrick, linewidth = 2)
    physics_png = joinpath(out_root, "physics_rollout.png")
    save(physics_png, fig_p)
    logline!(report_lines, "Saved: $(physics_png)")

    # --- 2) Saved episode BSON + choose sliding window (before plots so §2/§3 match) ---
    logline!(report_lines, "")
    logline!(report_lines, "=== 2) Dataset episode (same signals as training targets) ===")
    logline!(
        report_lines,
        "  (Sanity: BSON loads, 2×T signals finite; plot matches §3 window — not necessarily non-zero.)",
    )
    ep_idx = parse(Int, get(ENV, "WAVES_VERIFY_EPISODE", "81"))
    ep_path = joinpath(data_path, "episode$(ep_idx)", "episode.bson")
    isfile(ep_path) || error("Missing episode BSON: $(ep_path)")
    ep = WillisData(path = ep_path)
    n_ep = length(ep)
    logline!(report_lines, "Episode $(ep_idx): length=$(n_ep) steps")
    n_ep > 0 || error("Empty episode.")

    horizon = parse(Int, get(ENV, "WAVES_HORIZON", "20"))
    s, a, t, y = prepare_data(ep, horizon)
    win = resolve_verify_window(y, report_lines)

    sig1 = ep.signals[1]
    if size(sig1, 1) != 2
        error("Expected signals[1] with 2 rows (L/R), got size $(size(sig1)).")
    end
    for (i, σ) in enumerate(ep.signals)
        if any(.!isfinite.(σ))
            error("Non-finite values in signals[$i].")
        end
    end
    sig_w = ep.signals[win]
    tw = ep.tspans[win]
    scale_ep, _ = plot_scale_from_maxabs(max(maximum(abs.(sig_w[1, :])), maximum(abs.(sig_w[2, :]))))
    logline!(
        report_lines,
        "  Single-window sample (step $win, same start as §3): size $(size(sig_w)) | L∈[$(minimum(sig_w[1,:])), $(maximum(sig_w[1,:]))] R∈[$(minimum(sig_w[2,:])), $(maximum(sig_w[2,:]))]",
    )

    fig_e = Figure(; size = (720, 360))
    ax_e = Axis(
        fig_e[1, 1];
        xlabel = "Time (s)",
        ylabel = "Focal",
        title = "Episode $(ep_idx), Action Window $win (Ground Truth, Matches Section 3)",
    )
    lines!(ax_e, tw, Vector(sig_w[1, :]) .* scale_ep; label = "Ground Truth Left", color = :steelblue)
    lines!(ax_e, tw, Vector(sig_w[2, :]) .* scale_ep; label = "Ground Truth Right", color = :firebrick)
    axislegend(ax_e; position = :rt)
    ep_png = joinpath(out_root, "episode_sample.png")
    save(ep_png, fig_e)
    logline!(report_lines, "Saved: $(ep_png)")

    # --- 3) Learned surrogate vs BSON ---
    logline!(report_lines, "")
    logline!(report_lines, "=== 3) Learned forward model vs episode (one window) ===")
    model_path = resolve_verify_model_path(main_path, report_lines)

    model = load_scattered_energy_model(model_path)
    model = use_gpu ? gpu(model) : cpu(model)
    Flux.testmode!(model)

    r3 = surrogate_eval_window(model, use_gpu, s, a, t, y, win)
    logline!(
        report_lines,
        "  willis_focal_loss (training-style) = $(round(r3.total; sigdigits=6))  (ch=$(round(r3.ch_mse;sigdigits=4)) asym=$(round(r3.asym_mse;sigdigits=4)) peak=$(round(r3.peak_mse;sigdigits=4)))",
    )
    logline!(
        report_lines,
        "  unscaled RMS: left=$(round(r3.rm_L;sigdigits=4))  right=$(round(r3.rm_R;sigdigits=4))",
    )
    logline!(
        report_lines,
        "  unscaled RMS (t0-aligned plot view): left=$(round(r3.rm_L_aligned;sigdigits=4))  right=$(round(r3.rm_R_aligned;sigdigits=4))",
    )

    scale_s, _ = plot_scale_from_maxabs(max(maximum(abs.(r3.left_gt)), maximum(abs.(r3.right_gt))))

    fig_m = Figure(; size = (720, 640))
    axm1 = Axis(
        fig_m[1, 1];
        xlabel = "Time (s)",
        ylabel = "Left focal",
        title = "Prediction vs Ground Truth (Unscaled) — Episode $(ep_idx), Window $(win)/$(length(s))",
    )
    lines!(axm1, r3.t_flat, r3.left_gt .* scale_s; label = "Ground Truth Left", color = :black, linewidth = 2)
    lines!(
        axm1,
        r3.t_flat,
        r3.left_hat_aligned .* scale_s;
        label = "Prediction Left (t0-aligned)",
        color = :cyan,
        linewidth = 2,
        linestyle = :dash,
    )
    axislegend(axm1; position = :lt)
    axm2 = Axis(fig_m[2, 1]; xlabel = "Time (s)", ylabel = "Right focal")
    lines!(axm2, r3.t_flat, r3.right_gt .* scale_s; label = "Ground Truth Right", color = :black, linewidth = 2)
    lines!(
        axm2,
        r3.t_flat,
        r3.right_hat_aligned .* scale_s;
        label = "Prediction Right (t0-aligned)",
        color = :orange,
        linewidth = 2,
        linestyle = :dash,
    )
    axislegend(axm2; position = :lt)
    sur_png = joinpath(out_root, "surrogate_compare.png")
    save(sur_png, fig_m)
    logline!(report_lines, "Saved: $(sur_png)")

    # --- 4) Surrogate vs data — many windows, mean ± std (closer to “typical” match) ---
    logline!(report_lines, "")
    logline!(report_lines, "=== 4) Learned model — aggregate over multiple windows (mean curves + per-window loss) ===")
    n_agg = parse(Int, get(ENV, "WAVES_VERIFY_AGG_WINDOWS", "64"))
    agg_mode = strip(lowercase(get(ENV, "WAVES_VERIFY_AGG_MODE", "even")))
    agg_mode in ("even", "random") ||
        error("WAVES_VERIFY_AGG_MODE must be 'even' or 'random', got $(repr(agg_mode)).")
    agg_seed = parse(Int, get(ENV, "WAVES_VERIFY_AGG_SEED", "42"))
    wins_agg = pick_aggregate_window_indices(length(s), n_agg, agg_mode, agg_seed)
    logline!(
        report_lines,
        "  Episode $(ep_idx): $(length(wins_agg)) windows ($(agg_mode)), indices=$(wins_agg)",
    )

    n_w = length(wins_agg)
    samples_per_action = size(ep.signals[1], 2)
    totals = Float32[]
    chs = Float32[]
    asyms = Float32[]
    peaks = Float32[]
    rms_L = Float32[]
    rms_R = Float32[]
    t_rel = nothing
    Tlen = 0
    stack_Lg = Matrix{Float32}(undef, 0, 0)
    stack_Lh = Matrix{Float32}(undef, 0, 0)
    stack_Rg = Matrix{Float32}(undef, 0, 0)
    stack_Rh = Matrix{Float32}(undef, 0, 0)
    max_global = (maximum(wins_agg) - 1) * (samples_per_action - 1) + 1
    sum_full_Lg = zeros(Float32, max_global)
    sum_full_Lh = zeros(Float32, max_global)
    sum_full_Rg = zeros(Float32, max_global)
    sum_full_Rh = zeros(Float32, max_global)
    cnt_full = zeros(Int, max_global)
    for (ji, w) in enumerate(wins_agg)
        rw = surrogate_eval_window(model, use_gpu, s, a, t, y, w)
        push!(totals, rw.total)
        push!(chs, rw.ch_mse)
        push!(asyms, rw.asym_mse)
        push!(peaks, rw.peak_mse)
        push!(rms_L, rw.rm_L)
        push!(rms_R, rw.rm_R)
        if ji == 1
            Tlen = length(rw.t_flat)
            t_rel = Vector{Float32}(rw.t_flat .- rw.t_flat[1])
            stack_Lg = zeros(Float32, Tlen, n_w)
            stack_Lh = zeros(Float32, Tlen, n_w)
            stack_Rg = zeros(Float32, Tlen, n_w)
            stack_Rh = zeros(Float32, Tlen, n_w)
        end
        length(rw.t_flat) == Tlen || error("§4 time length mismatch: window $w has $(length(rw.t_flat)) vs $Tlen")
        tr = rw.t_flat .- rw.t_flat[1]
        maximum(abs.(tr .- t_rel)) < 1.0f-3 ||
            @warn "§4 relative time axis differs slightly across windows (max |Δ|=$(maximum(abs.(tr .- t_rel)))) — averaging by index only."
        stack_Lg[:, ji] = rw.left_gt
        stack_Lh[:, ji] = rw.left_hat_aligned
        stack_Rg[:, ji] = rw.right_gt
        stack_Rh[:, ji] = rw.right_hat_aligned

        # Full-span aggregation: place each horizon at its absolute episode offset.
        base = (w - 1) * (samples_per_action - 1)
        needed = base + length(rw.left_gt)
        if needed > length(sum_full_Lg)
            grow = needed - length(sum_full_Lg)
            append!(sum_full_Lg, zeros(Float32, grow))
            append!(sum_full_Lh, zeros(Float32, grow))
            append!(sum_full_Rg, zeros(Float32, grow))
            append!(sum_full_Rh, zeros(Float32, grow))
            append!(cnt_full, zeros(Int, grow))
        end
        for k in 1:length(rw.left_gt)
            gi = base + k
            sum_full_Lg[gi] += rw.left_gt[k]
            sum_full_Lh[gi] += rw.left_hat_aligned[k]
            sum_full_Rg[gi] += rw.right_gt[k]
            sum_full_Rh[gi] += rw.right_hat_aligned[k]
            cnt_full[gi] += 1
        end
    end
    n_s = length(totals)
    m_t, s_t = mean(totals), n_s > 1 ? std(totals) : 0.0f0
    m_c, s_c = mean(chs), n_s > 1 ? std(chs) : 0.0f0
    m_a, s_a = mean(asyms), n_s > 1 ? std(asyms) : 0.0f0
    m_p, s_p = mean(peaks), n_s > 1 ? std(peaks) : 0.0f0
    m_rl, s_rl = mean(rms_L), n_s > 1 ? std(rms_L) : 0.0f0
    m_rr, s_rr = mean(rms_R), n_s > 1 ? std(rms_R) : 0.0f0
    logline!(
        report_lines,
        "  willis_focal_loss: mean=$(round(m_t;sigdigits=5)) ± $(round(s_t;sigdigits=4))  (raw ch=$(round(m_c;sigdigits=4))±$(round(s_c;sigdigits=4))  asym=$(round(m_a;sigdigits=4))±$(round(s_a;sigdigits=4))  peak=$(round(m_p;sigdigits=4))±$(round(s_p;sigdigits=4)))",
    )
    logline!(
        report_lines,
        "  unscaled RMS (mean ± std): left=$(round(m_rl;sigdigits=4))±$(round(s_rl;sigdigits=4))  right=$(round(m_rr;sigdigits=4))±$(round(s_rr;sigdigits=4))",
    )

    μ_Lg = vec(mean(stack_Lg; dims = 2))
    μ_Lh = vec(mean(stack_Lh; dims = 2))
    μ_Rg = vec(mean(stack_Rg; dims = 2))
    μ_Rh = vec(mean(stack_Rh; dims = 2))
    rms_mean_L = sqrt(mean((μ_Lh .- μ_Lg) .^ 2))
    rms_mean_R = sqrt(mean((μ_Rh .- μ_Rg) .^ 2))
    logline!(
        report_lines,
        "  Horizon-aligned stack RMSE (diagnostic, fixed window length): left=$(round(rms_mean_L;sigdigits=4))  right=$(round(rms_mean_R;sigdigits=4))",
    )

    # Full-span (episode time): mean GT / pred at each absolute sample where windows overlap.
    valid = findall(>(0), cnt_full)
    full_Lg = sum_full_Lg[valid] ./ cnt_full[valid]
    full_Lh = sum_full_Lh[valid] ./ cnt_full[valid]
    full_Rg = sum_full_Rg[valid] ./ cnt_full[valid]
    full_Rh = sum_full_Rh[valid] ./ cnt_full[valid]
    dt_full = length(ep.tspans[1]) > 1 ? Float32(ep.tspans[1][2] - ep.tspans[1][1]) : Float32(1)
    t_full = Float32.((valid .- 1) .* dt_full)
    rms_full_L = sqrt(mean((full_Lh .- full_Lg) .^ 2))
    rms_full_R = sqrt(mean((full_Rh .- full_Rg) .^ 2))
    logline!(
        report_lines,
        "  Episode-time mean RMSE ($(n_w) windows): left=$(round(rms_full_L;sigdigits=4))  right=$(round(rms_full_R;sigdigits=4)) (surrogate_compare_mean.png & surrogate_compare_full.png)",
    )

    scale_full, _ = plot_scale_from_maxabs(max(maximum(abs.(full_Lg)), maximum(abs.(full_Rg))))

    # Same curves and axis as full plot (long episode timeline, not short horizon-relative t).
    fig_mean = Figure(; size = (900, 640), figure_padding = 10)
    ax_ml = Axis(
        fig_mean[1, 1];
        xlabel = "Episode Time (s)",
        ylabel = "Left focal",
        title = "Mean over $(n_w) windows — Episode $(ep_idx), mode=$(agg_mode)",
    )
    lines!(ax_ml, t_full, full_Lg .* scale_full; color = :black, linewidth = 2.2, label = "Ground Truth Mean (Left)")
    lines!(
        ax_ml,
        t_full,
        full_Lh .* scale_full;
        color = :cyan,
        linewidth = 2.2,
        linestyle = :dash,
        label = "Prediction Mean (Left)",
    )
    axislegend(ax_ml; position = :lt)
    ax_mr = Axis(fig_mean[2, 1]; xlabel = "Episode Time (s)", ylabel = "Right focal")
    lines!(ax_mr, t_full, full_Rg .* scale_full; color = :black, linewidth = 2.2, label = "Ground Truth Mean (Right)")
    lines!(
        ax_mr,
        t_full,
        full_Rh .* scale_full;
        color = :orange,
        linewidth = 2.2,
        linestyle = :dash,
        label = "Prediction Mean (Right)",
    )
    axislegend(ax_mr; position = :lt)
    mean_png = joinpath(out_root, "surrogate_compare_mean.png")
    save(mean_png, fig_mean)
    logline!(report_lines, "Saved: $(mean_png)")

    fig_full = Figure(; size = (900, 640), figure_padding = 10)
    ax_fl = Axis(
        fig_full[1, 1];
        xlabel = "Episode Time (s)",
        ylabel = "Left focal",
        title = "Full-span Mean Curves over Selected Windows — Episode $(ep_idx)",
    )
    lines!(ax_fl, t_full, full_Lg .* scale_full; color = :black, linewidth = 2.2, label = "Ground Truth Mean (Left)")
    lines!(ax_fl, t_full, full_Lh .* scale_full; color = :cyan, linewidth = 2.2, linestyle = :dash, label = "Prediction Mean (Left)")
    axislegend(ax_fl; position = :lt)
    ax_fr = Axis(fig_full[2, 1]; xlabel = "Episode Time (s)", ylabel = "Right focal")
    lines!(ax_fr, t_full, full_Rg .* scale_full; color = :black, linewidth = 2.2, label = "Ground Truth Mean (Right)")
    lines!(ax_fr, t_full, full_Rh .* scale_full; color = :orange, linewidth = 2.2, linestyle = :dash, label = "Prediction Mean (Right)")
    axislegend(ax_fr; position = :lt)
    full_png = joinpath(out_root, "surrogate_compare_full.png")
    save(full_png, fig_full)
    logline!(report_lines, "Saved: $(full_png)")

    fig_a = Figure(; size = (900, 380), figure_padding = 10)
    ax_a = Axis(
        fig_a[1, 1];
        xlabel = "Sliding-window index (episode $(ep_idx))",
        ylabel = "willis_focal_loss (total)",
        title = "Section 4 Per-window Training-style Loss ($(length(wins_agg)) samples, mode=$(agg_mode))",
    )
    lines!(ax_a, wins_agg, totals; color = :royalblue, linewidth = 2)
    scatter!(ax_a, wins_agg, totals; color = :royalblue, markersize = 10)
    hlines!(ax_a, [m_t]; color = :red, linestyle = :dash, linewidth = 1.5, label = "Mean Loss")
    axislegend(ax_a; position = :rt)
    agg_png = joinpath(out_root, "surrogate_aggregate.png")
    save(agg_png, fig_a)
    logline!(report_lines, "Saved: $(agg_png)")

    report_path = joinpath(out_root, "verify_report.txt")
    write(report_path, join(report_lines, "\n") * "\n")
    println("\nWrote report: ", report_path)
    return nothing
end

main()
