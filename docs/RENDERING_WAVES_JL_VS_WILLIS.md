# Simulation Rendering: Waves.jl (outside) vs Waves.jl-willis

Comparison of how simulation rendering works in the **sibling Waves.jl project** (`/home/018192122/Waves.jl`) vs **this repo** (Waves.jl-willis).

---

## 1. Where rendering lives (Waves.jl, outside)

- **`Waves.jl/src/plot.jl`** — defines `render!` for `WaveEnv` and `FDTDWaveEnv`.
- **`Waves.jl/scripts/project_run_willis_fluid2d.jl`** — Willis-related script that calls `render!(NoOpPolicy(), env; path = vidpath)` (same `render!` as generic WaveEnv).

There is no separate “willis.jl folder” outside; Willis in that project is a script that uses the same env and plot API.

---

## 2. How rendering works in Waves.jl (outside)

**Flow**

1. **Reset** env (if `reset=true`).
2. **Run policy** until `is_terminated(env)`. Each step: `tspan, interp, u_tot, u_inc = cpu(env(policy(env)))`.
3. **Collect** all `tspans`, design interpolators `interps`, and chosen field (`u_tot`, `u_inc`, or `u_tot - u_inc`).
4. **Flatten time**: `tspan = flatten_repeated_last_dim(hcat(tspans...))`.
5. **Flatten field**: `x = flatten_repeated_last_dim(cat(x..., dims=4))`, then **`x = linear_interpolation(tspan, Flux.unbatch(x))`** so `x(t)` is the field at time `t`.
6. **Video timeline**: `tspan = range(tspan[1], tspan[end], frames)` — the **video uses simulation time**; one frame per time step in that range, so video length = simulation length (scaled by frame count).
7. **Record**: `record(fig, path, tspan, framerate=24)`; for each frame time `t`:
   - `heatmap!(ax1, dim.x, dim.y, x(t), colormap = :ice, colorrange = (-bound, bound))`
   - `mesh!(ax1, multi_design_interpolation(interps, t))`

**Design in time**

- **`multi_design_interpolation(interps, t)`** (`Waves.jl/src/designs.jl`): given a list of `DesignInterpolator`s and time `t`, finds which segment contains `t` and evaluates that interpolator at `t`. So the design (scatterers) is **smoothly interpolated** over the full simulation time.

**Visibility**

- **Single panel**: one heatmap + mesh.
- **Color**: `bound` (default `1.0f0`), symmetric **`colorrange = (-bound, bound)`** for displacement; **`(0, bound)`** for energy. **No clamping** of the field before plotting.
- **Field choice**: `field::Symbol = :tot` → `:tot`, `:inc`, or `:sc` (scattered).

---

## 3. How rendering works in Waves.jl-willis (this repo)

**Flow** (in `scripts/willis.jl`, `render!` for `WillisEnv`)

1. **Reset** env, run policy until terminated; each step returns `t_i, u_i` (time and multi-channel field).
2. **Collect** `t`, `u`, `tau` (action times), `design` (design at each action time).
3. **Flatten** `t` and `u`, build **`u = linear_interpolation(t, ...)`** and **`design = linear_interpolation(tau, design, extrapolation_bc = Flat())`**.
4. **Video timeline**: **not** simulation time. A **video duration** `seconds` is chosen (e.g. 2–3 s), and `video_time_range = range(0, seconds, frames)`. Then **map** video time → sim time:  
   `sim_time = t_min + (video_time / seconds) * sim_time_span`.  
   So a short simulation (e.g. 0.04 s) is **stretched** over the full video; the wave moves slowly on screen.
5. **Record**: for each `video_time`, compute `sim_time`, then:
   - `u_i = cpu(u(sim_time))`, clamp to `(minimum_value, maximum_value)`
   - Two heatmaps: `u_plot1` (channel 1), `u_plot2` (channel 2) + mesh for design.

**Design in time**

- Design is interpolated **linearly** over `tau` (action times) with **`Flat()`** extrapolation, so design is constant between actions and at the ends.

**Visibility**

- **Two panels**: source 1 and source 2 (left/right).
- **Color**: `minimum_value`, `maximum_value` (defaults **-1, 1**); field is **clamped** to this range before heatmap so hotspots don’t wash out the wave (MATLAB-style).
- No `:inc`/`:sc` option; always the total field per channel.

---

## 4. Main differences

| Aspect | Waves.jl (outside) | Waves.jl-willis |
|--------|--------------------|-----------------|
| **Video time** | Video time = simulation time (`tspan = range(tspan[1], tspan[end], frames)`). | Video time is fixed (e.g. 2 s); sim time is **mapped** into it. Short sim → wave appears to move slowly. |
| **Panels** | One heatmap (+ design). | Two heatmaps (two sources) + design. |
| **Field** | Choose `:tot`, `:inc`, or `:sc`. | Always total field per channel. |
| **Color** | `bound`, symmetric; no clamp. | `minimum_value`, `maximum_value`; **clamp** field before plot. |
| **Design in time** | `multi_design_interpolation(interps, t)` over full sim time. | Linear interpolation of design over action times `tau`, Flat extrapolation. |

---

## 5. Takeaways for Willis

- **Outside Waves.jl**: Rendering is “real time” — 1 s of sim = 1 s of video (for the same number of frames), so the wave oscillation is visible if the sim is long enough. Design is interpolated per step via `multi_design_interpolation`.
- **Waves.jl-willis**: Rendering is “wall-clock fixed” — video length is chosen for watchability; sim time is compressed/stretched into it. So for very short sims (e.g. Ka=0.05), the wave barely moves in the video unless you **lengthen the simulation** (e.g. more `integration_steps`). Clamping + symmetric colorrange ([-1,1]) improve visibility of the wave itself.

If you want “sim time = video time” in Willis (like outside Waves.jl), you’d change the render so the video timeline is `range(t_min, t_max, frames)` and each frame uses that time directly, instead of mapping a fixed video duration onto sim time.
