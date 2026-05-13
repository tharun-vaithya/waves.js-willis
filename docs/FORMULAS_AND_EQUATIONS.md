# Formulas and equations (Waves.jl Willis / MPC)

Companion to [`ACADEMIC_REPORT_WILLIS_MPC.md`](ACADEMIC_REPORT_WILLIS_MPC.md). All expressions below follow the **implemented** discretization unless noted as **continuous analogy**.

**Parameters (tables of all major knobs):** [§19](#19-parameters-used).

**Notation**

- \(U\): primary wave field component (first component of each 6-field block).
- \(V_x, V_y\): auxiliary fields coupled to spatial gradients.
- \(\Psi_x, \Psi_y, \Omega\): PML split fields.
- \(b = c^2\): squared sound speed (or \(b_0 = c_0^2\) for uniform background).
- \(\sigma_x, \sigma_y\): PML absorption parameters on the grid.
- \(f\): source forcing; superscript \((k)\) indexes left/right source when needed.

---

## 1. Heterogeneous sound-speed field (scatterers)

For cylindrical inclusions with centers \(\mathbf{r}_i\), radii \(r_i\), and speeds \(c_i\), the code builds a piecewise field (see `speed` for `Cylinders` in `src/designs.jl`). Conceptually,

\[
c(\mathbf{x}) =
\begin{cases}
c_i, & \|\mathbf{x} - \mathbf{r}_i\| < r_i \quad \text{(inner inclusion)} \\
c_0, & \text{otherwise (ambient)}
\end{cases}
\]

Overlapping masks are combined by summation of masked contributions; ambient fills where no cylinder applies.

---

## 2. Harmonic line sources

Each `Source` applies (`src/sources.jl`)

\[
f^{(k)}(\mathbf{x}, t) = S^{(k)}(\mathbf{x}) \,\sin\bigl(2\pi f t\bigr),
\]

where \(S^{(k)}\) is a fixed spatial pattern (e.g. vertical line at fixed \(x\)) and \(f\) is the source frequency.

---

## 3. Frequency from Ka (data generation scripts)

With reference wavenumber \(k\), size scale \(a\), and sound speed \(c\) used for the dispersion relation,

\[
k = \frac{\mathrm{Ka}}{a}, \qquad
f = \frac{k\,c}{2\pi}.
\]

(As in `scripts/data.jl`: `k = ka / uniform_radius`, `freq = (k * c) / (2π)`.)

---

## 4. Split-field PML wave system (2D high-fidelity)

For one 6-component sub-wave, let \(\nabla = (\partial_x, \partial_y)\) implemented via sparse differences. With \(b\) either scalar \(b_0\) or spatially varying \(b(\mathbf{x},t)\), the semidiscrete **right-hand side** used in `pml_wave_dynamics` (`scripts/willis.jl`) is:

\[
\begin{aligned}
\dot{U} &= b\,( \partial_x V_x + \partial_y V_y ) + \Psi_x + \Psi_y - (\sigma_x + \sigma_y)\,U - \Omega, \\
\dot{V}_x &= \partial_x (U + f) - \sigma_x V_x, \\
\dot{V}_y &= \partial_y (U + f) - \sigma_y V_y, \\
\dot{\Psi}_x &= b\,\sigma_x\,\partial_y V_y, \\
\dot{\Psi}_y &= b\,\sigma_y\,\partial_x V_x, \\
\dot{\Omega} &= \sigma_x \sigma_y\, U.
\end{aligned}
\]

Boundary masking: \(\dot{U}\) is multiplied by a **Dirichlet-style** grid `bc` (outer layer zeroed) before assembly (`bc .* dU`).

**Willis coupling:** Four such blocks are stacked (incident/total × source 1/2). For **incident** fields, \(b = b_0 = c_0^2\). For **total** fields, \(b(\mathbf{x},t) = c(\mathbf{x},t)^2\) from the design.

---

## 5. Relation to scalar wave equation (continuous analogy)

If PML terms are dropped and one identifies \(\dot{U} \approx \partial_t p\) with suitable first-order reduction, the principal part is consistent with a **variable-coefficient scalar wave equation** \(\partial_{tt} p \approx \nabla \cdot (c^2 \nabla p) + \cdots\). The implementation is **first-order in auxiliary variables** with PML splits as written above.

---

## 6. PML absorption profile (2D)

Let \(w\) be the normalized distance into the PML layer of width \(W\) along \(|x|\) (`src/pml.jl`). The code builds

\[
\sigma_x(x,y) = \bigl[ \mathrm{clamp}(w,0,1) \bigr]^3 \cdot s_{\mathrm{pml}},
\]

and uses \(\sigma_y = \sigma_x^{\mathsf T}\) (transpose on the grid). For 1D latent PML, \(\sigma\) is built analogously on `dim.x`.

---

## 7. Spatial gradients (finite differences)

On a 1D grid \(x_i\) with spacing \(\Delta = (x_N - x_1)/(N-1)\), the sparse gradient uses:

- **Interior:** central difference \(\partial_x u|_i \approx \frac{u_{i+1} - u_{i-1}}{2\Delta}\).
- **Left boundary:** forward stencil with coefficients \((-3, 4, -1)/(2\Delta)\) on nodes \((1,2,3)\).
- **Right boundary:** backward stencil \((1, -4, 3)/(2\Delta)\) on \((N-2,N-1,N)\).

2D: \(\partial_x u\) uses \(\nabla\) on rows; \(\partial_y u\) uses \((\nabla u^{\mathsf T})^{\mathsf T}\) (`src/operators.jl`).

---

## 8. Time integration (RK4)

One step of length \(\Delta t\) (`runge_kutta` in `src/dynamics.jl`):

\[
\begin{aligned}
k_1 &= f(u,t), \\
k_2 &= f\bigl(u + \tfrac{\Delta t}{2} k_1,\, t + \tfrac{\Delta t}{2}\bigr), \\
k_3 &= f\bigl(u + \tfrac{\Delta t}{2} k_2,\, t + \tfrac{\Delta t}{2}\bigr), \\
k_4 &= f\bigl(u + \Delta t\, k_3,\, t + \Delta t\bigr), \\
u &\leftarrow u + \frac{\Delta t}{6}\bigl(k_1 + 2k_2 + 2k_3 + k_4\bigr).
\end{aligned}
\]

---

## 9. Gaussian focal masks

For focal weight at center \((\mu_x, \mu_y)\) and standard deviations \((\sigma_x, \sigma_y)\) (`normal` in `scripts/willis.jl`):

\[
w(\mathbf{x}) = \frac{1}{2\pi\,\sigma_x \sigma_y}
\exp\!\left(
-\frac{(x-\mu_x)^2}{2\sigma_x^2}
-\frac{(y-\mu_y)^2}{2\sigma_y^2}
\right).
\]

Two masks are used (e.g. \((\mu_x,\mu_y) = (10,0)\) and \((-10,0)\) with \(\sigma_x=\sigma_y=1\) in meters in the default setup).

---

## 10. Scattered “energy” proxy and focal signals

Let \(U^{(k)}_{\mathrm{inc}}\) and \(U^{(k)}_{\mathrm{tot}}\) be the **displacement** fields for source \(k \in \{1,2\}\) (incident vs total). The code forms per-source squared scattered proxies

\[
E_{\mathrm{sc}}^{(k)}(\mathbf{x},t) = \bigl(U^{(k)}_{\mathrm{tot}}(\mathbf{x},t) - U^{(k)}_{\mathrm{inc}}(\mathbf{x},t)\bigr)^2.
\]

Two Gaussian masks \(w^{(1)}(\mathbf{x})\), \(w^{(2)}(\mathbf{x})\) are stacked as `focal` (e.g. centers at \((+10,0)\) and \((-10,0)\) in the default `WillisEnv`). The **elementwise** product `u_sc .* focal` pairs **channel \(k\)** of \(E_{\mathrm{sc}}^{(k)}\) with **channel \(k\)** of the focal stack (same index in the third dimension). Then spatial integration yields two scalar time series:

\[
S_k(t) \approx \Delta x\,\Delta y \sum_{ij} E_{\mathrm{sc}}^{(k)}(\mathbf{x}_{ij},t)\, w^{(k)}(\mathbf{x}_{ij}), \quad k = 1,2.
\]

with \(\Delta x,\Delta y\) from grid spacing (`mean(diff(dim.x))`, `mean(diff(dim.y))`). The stored `signal` matrix has **two rows** \((S_1, S_2)\). **Asymmetry** used in training is built from **row differences** (e.g. \(S_1 - S_2\) after reshaping in `prepare_data` / `train_loop`), i.e. contrast between the two focal integrals as defined by this pairing.

---

## 11. Design interpolation (between control times)

For design parameters \(d\) (vector or structured), linear interpolation over \([t_i, t_f]\) (`DesignInterpolator` in `src/designs.jl`):

\[
d(t) = d_i + \frac{\mathrm{clamp}(t; t_i, t_f) - t_i}{t_f - t_i}\,(d_f - d_i), \quad t_f > t_i.
\]

If \(t_f = t_i\), the code uses a safe divisor of \(1\) to avoid division by zero.

---

## 12. Design normalization (surrogate input)

For bounds \((d_{\min}, d_{\max})\) in `DesignSpace`, normalized features use (`improved_model.jl`)

\[
\tilde{d} = 2\,\frac{d - d_{\min}}{d_{\max} - d_{\min} + \varepsilon} - 1,
\]

with small \(\varepsilon =\) `EPSILON` (\(10^{-3}\)) to avoid division by zero.

---

## 13. Latent 1D dynamics (surrogate interior)

For latent fields per spatial index (batch/time omitted), `LatentDynamics` (`scripts/improved_model.jl`) uses:

\[
\begin{aligned}
\dot{u}_{\mathrm{inc}} &= C_0^2\, \partial_x v_{\mathrm{inc}} - \sigma\, u_{\mathrm{inc}}, \\
\dot{u}_{\mathrm{tot}} &= C_0^2\, c(\xi)\, \partial_x v_{\mathrm{tot}} - \sigma\, u_{\mathrm{tot}}, \\
\dot{v}_{\mathrm{inc}} &= \partial_x (u_{\mathrm{inc}} + f) - \sigma\, v_{\mathrm{inc}}, \\
\dot{v}_{\mathrm{tot}} &= \partial_x (u_{\mathrm{tot}} + f) - \sigma\, v_{\mathrm{tot}},
\end{aligned}
\]

with harmonic forcing \(f \cdot \sin(2\pi f_{\mathrm{src}} t)\) on the latent force channel and heterogeneous \(c(\xi,t)\) from the design encoder. Fields \(f\) and \(\dot{c}\) channels are held with zero dynamics in the returned RHS where indicated in code. This is a **reduced 1D** model used **inside** the neural surrogate, not the full 2D PDE.

---

## 14. Wavespeed sequence in the surrogate

The design encoder produces a latent sequence \(c_{j,\tau}\). The code approximates a time derivative with a **fixed** step (see `build_wavespeed_fields`):

\[
\partial_\tau c \;\approx\; \frac{c_{j,\tau+1} - c_{j,\tau}}{\Delta_\tau},
\]

with \(\Delta_\tau = 10^{-3}\) in the current implementation (independent of simulation `dt`—document this if you change training).

---

## 15. Surrogate output: asymmetry

The decoder produces two scalar traces (left/right branches); the Willis head returns

\[
\hat{A}(t) = \hat{S}_{\mathrm{left}}(t) - \hat{S}_{\mathrm{right}}(t).
\]

---

## 16. Training loss

Mean squared error on **scaled** asymmetry targets:

\[
\mathcal{L} = \frac{1}{N} \sum_{n=1}^{N} \Bigl( \hat{A}_n - \alpha\, A^{\mathrm{true}}_n \Bigr)^2,
\]

with scale \(\alpha =\) `WILLIS_ASYMMETRY_SCALE` (e.g. \(10^4\)) applied to targets inside `train_loop` (`scripts/improved_model.jl`).

---

## 17. MPC cost (Willis `RandomShooting`)

Over a candidate action sequence \(a = (a_1,\ldots,a_H)\) with surrogate asymmetry \(\hat{A}_\tau\):

\[
J(a) = -\sum_{\tau} \hat{A}_\tau
+ \beta \,\phi(a)
+ \lambda_{\mathrm{overlap}}\, P_{\mathrm{overlap}}(d'_1),
\]

where:

- **Control penalty** (conceptually \(\ell_2\) per step, summed):

\[
\phi(a) = \sum_{h=1}^{H} \bigl\| \mathrm{vec}(a_h) \bigr\|_2.
\]

- **Overlap penalty** for disks \(i,j\):

\[
P_{\mathrm{overlap}} = \sum_{i<j} \max\bigl(0,\, r_i + r_j - \|\mathbf{r}_i - \mathbf{r}_j\|\bigr)^2
\]

(evaluated on the design after applying the **first** action in the sequence in the Willis implementation).

Default \(\lambda_{\mathrm{overlap}} = 10^3\) in `scripts/mpc.jl`. The chosen sequence minimizes \(J\); **only \(a_1\)** is applied (receding horizon).

---

## 18. Classical `WaveEnv` reward (non-Willis baseline)

For the single-source environment (`src/env.jl`), scattered energy proxy \(\sigma\) is accumulated from squared displacement of \(u_{\mathrm{sc}}\) with a fixed normalization factor (see code: `/ 64.0f0`), and **reward** \(= \sum \sigma\). This is **not** the Willis left–right asymmetry objective.

---

## 19. Parameters used

*Reference defaults from repository scripts.* Values below are **as written** in `scripts/data.jl`, `scripts/main.jl`, `scripts/mpc.jl`, `scripts/willis.jl`, and `scripts/improved_model.jl`. **Your paper must list the parameters from your actual `env.bson` and the scripts you ran**—paths like `main_path` differ between files if you do not sync them.

### 19.1 Physical / simulation constants (`src/designs.jl`)

| Symbol / name | Value (typical) | Unit | Notes |
|-----------------|-----------------|------|--------|
| `AIR` | 344 | m/s | Reference air sound speed |
| `WATER` | 1531 | m/s | Often used as `ambient_speed` in Willis dynamics |
| `ALUMINIUM` / `COPPER` / `BRASS` | 3100 / 2260 / 2120 | m/s | Available for other designs; Willis data often uses water + cylinder `c` from design space |

### 19.2 Data generation (`scripts/data.jl`)

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `STORAGE_PATH` | `ENV["WAVES_DATA_PATH"]` or `../scratch/data` | Output root |
| `Flux.device!` | `2` | GPU id for generation |
| `grid_size` | `20.0` | Half-width of square domain (m); `TwoDim(grid_size, elements)` |
| `elements` | `1024` | Grid points per axis |
| `dt` | `1e-5` | Substep (s) |
| `action_speed` | `500.0` | Scales action bounds via `build_action_space` |
| `pml_width` | `5.0` | PML thickness (m) — **stored in `env.bson`** |
| `pml_scale` | `10000.0` | PML strength multiplier |
| `actions` | `40` | Control steps per episode |
| `integration_steps` | `100` | RK4 substeps per control step |
| `num_scatterers` | `3` | Number of cylinders |
| `c` (for freq only) | `1531.0` | Used in \(f = kc/(2\pi)\) |
| `uniform_radius` | `2.0` | Radius scale \(a\) for Ka; fixed radius in position-only mode |
| `ka` | `1.0` | Nondimensional \(k a\) |
| `freq` | \((k c)/(2\pi)\) | Source frequency (Hz), computed |
| `circle_radius` | `9.0` | Scatterer placement / clamp region (m) |
| `radius_min`, `radius_max` | `0.2`, `0.8` | Fully-adjustable mode only |
| `scatterer_adjustment_mode` | `:position` | Or `:fully_adjustable` |
| `episodes` | `500` | Number of training episodes to generate |
| `source_x_left`, `source_x_right` | `-14`, `14` | Line source \(x\) (m) |
| `ambient_speed` in dynamics | `WATER` (`1531`) | Background \(c_0\) |
| `image_resolution` | `(512, 512)` | Downsample for `WaveEnvState.wave_total` |
| `DESIGN_SPEED` (in `willis.jl`) | `3 * AIR` | Default cylinder `c` in `build_moving_scatterers_design_space` |

**Focal Gaussians** (`WillisEnv` constructor in `willis.jl`): centers \((10, 0)\) and \((-10, 0)\) m; \(\sigma_x = \sigma_y = 1\) m.

### 19.3 Surrogate training (`scripts/main.jl`)

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `STORAGE_PATH` | same as data | Must align |
| `main_path` | folder name matching `data.jl` output | e.g. `Positional_adjustment_radius=2.0_n=3_freq=...` |
| `nfreq` | `200` | Spectral / sine embedding size |
| `h_size` | `256` | Hidden width |
| `activation` | `leakyrelu` | Nonlinearity |
| `latent_grid_size` | `30.0` | Latent 1D domain extent (m) |
| `latent_elements` | `700` | Latent grid resolution |
| `horizon` | `20` | Sliding window length / unroll depth |
| `batchsize` | `16` | Minibatch |
| `num_train_episodes` | `400` | Training episode indices `1:400` |
| `num_val_episodes` | `100` | Validation `401:500` |
| `train_steps` | `16` | Training batches per epoch |
| `val_steps` | `5` | Validation batches per epoch |
| `pml_width` | `10.0` | **Latent** `LatentDynamics` PML (can differ from §19.2) |
| `pml_scale` | `10000.0` | Latent PML scale |
| `lr` | `1e-4` | Adam learning rate |
| `decay_rate` | `1.0` | Per-epoch LR multiplier |
| `k_size` | `2` | 1D conv kernel in decoder |
| `epochs` | `500` | Total epochs |
| `checkpoint_every` | `10` | Save interval |
| `evaluation_samples` | `0` | Extra plots per epoch (off) |
| Optimizer | `ClipNorm` + `Adam(lr)` | Gradient clipping |

**Constants** (`improved_model.jl`): `EPSILON = 1e-3`; `WILLIS_ASYMMETRY_SCALE = 1e4` (target scaling in `train_loop`); CNN input `AddEpsilon` adds `1e-5`.

**Surrogate time derivative** (`build_wavespeed_fields`): denominator `1.0f-3` for \(\Delta c\) across sequence index.

### 19.4 MPC (`scripts/mpc.jl`)

| Parameter | Typical | Meaning |
|-----------|---------|---------|
| `Flux.device!` | `0` | GPU for MPC (may differ from training) |
| `horizon` | `20` | Must match training |
| `shots` | `256` | Random trajectory samples per MPC step |
| `beta` | `1.0` | Weight on \(\phi(a)\) |
| `λ_overlap` | `1000` (`1e3f0`) | Overlap penalty weight |
| Internal eval batch | `32` | Chunks surrogate eval to avoid CUDNN limits |
| `epoch_number` | `400` | Checkpoint to load (example) |
| `env.actions` (episode length) | `100` | Example MPC rollout length in script |

**Path rule:** `latent_grid_size`, `latent_elements`, `horizon`, `nfreq`, `pml_scale`, `lr`, `batchsize` in `mpc.jl` must match `main.jl` so `MODEL_PATH` resolves.

### 19.5 Derived quantities (useful for reports)

| Quantity | Formula / code |
|----------|------------------|
| Mesh spacing | \(\Delta x \approx 2\cdot\texttt{grid_size}/(\texttt{elements}-1)\) (see `TwoDim` constructor) |
| Time per control step | \(\texttt{integration\_steps} \times \texttt{dt}\) (e.g. \(100 \times 10^{-5} = 10^{-3}\,\mathrm{s}\)) |
| Action bound scale | \(\texttt{action\_speed} \times \texttt{dt} \times \texttt{integration\_steps}\) (see `RLBase.action_space` for `WillisEnv`) |
| Train window count per episode length \(L\) | `length(episode) - horizon + 1` (from `prepare_data`) |

---

## 20. Index of code locations

| Topic | File |
|-------|------|
| 2D PML split equations | `scripts/willis.jl` (`pml_wave_dynamics`), `src/dynamics.jl` |
| PML profile | `src/pml.jl` |
| RK4 | `src/dynamics.jl` |
| Gradient stencil | `src/operators.jl` |
| Sources | `src/sources.jl` |
| Design interpolation | `src/designs.jl` |
| Latent 1D dynamics | `scripts/improved_model.jl` |
| Gaussian focal | `scripts/willis.jl` (`normal`) |
| Focal signal | `WillisEnv` step in `scripts/willis.jl` |
| MPC cost / penalties | `scripts/mpc.jl` |
| Training MSE / scaling | `scripts/improved_model.jl` (`train_loop`) |

---

*This file is descriptive of the codebase; verify symbols against your saved `env.bson` and training scripts for publication.*
