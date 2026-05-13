# Data-Driven MPC for Directional Acoustic Scattering Asymmetry (Willis-Style Setup)

This document summarizes the **Waves.jl** Willis-branch project for use in an academic report: **physical meaning**, **equations**, **algorithmic logic**, **parameters**, and **how each part maps to code**. It is written to align with a narrative about **breaking reciprocity in scattering** via **time-varying scatterer geometry**, **surrogate modeling**, and **Model Predictive Control (MPC)**.

**Standalone equation sheet:** [`FORMULAS_AND_EQUATIONS.md`](FORMULAS_AND_EQUATIONS.md) (all formulas in one place with code references).

---

## 0. End-to-end project flow

### 0.1 What runs in what order?

```mermaid
flowchart LR
  subgraph data_gen["1. Data generation"]
    A[scripts/data.jl] --> B[Full 2D Willis PDE]
    B --> C[episodes/episode_i/episode.bson]
    B --> D[env.bson]
  end
  subgraph train["2. Surrogate training"]
    C --> E[scripts/main.jl]
    D --> E
    E --> F[prepare_data sliding windows]
    F --> G[ScatteredEnergyModel train_loop]
    G --> H[models/RERUN/.../epoch_k/model.bson]
  end
  subgraph control["3. MPC deployment"]
    D --> I[scripts/mpc.jl]
    H --> I
    I --> J[RandomShooting: sample shots x horizon]
    J --> K[Argmin cost on surrogate]
    K --> L[willis_mpc_episode.bson / video]
  end
```

### 0.2 Step-by-step (logic)

| Step | Script / artifact | What happens |
|------|-------------------|--------------|
| 1 | `scripts/data.jl` | Builds `WillisEnv` + `WillisDynamics`, saves `env.bson`. Runs many episodes with `RandomDesignPolicy` (random feasible actions). Each step: record `state` → `action` → integrate PDE → append focal `signal` matrix. |
| 2 | `episode*/episode.bson` | Stores `states`, `actions`, `tspans`, `signals` per episode (ground truth for supervised learning). |
| 3 | `scripts/main.jl` | Loads **the same** `env.bson` path as your dataset. Builds `ScatteredEnergyModel` with `LatentWillisDynamics`. Calls `prepare_data(episodes, horizon)` to form **sliding windows** of length `horizon`. Trains with MSE; saves checkpoints under `models/RERUN/...`. |
| 4 | `scripts/mpc.jl` | Loads `env.bson` + trained `model.bson`. At each control time: sample `shots` random action **sequences** of length `horizon`, evaluate surrogate in batches (e.g. 32), pick best first action, apply to env (or save trajectory). Optional: `render!` → video. |

### 0.3 Time scales inside one episode

- **Control step index** \(k = 1,\ldots,N_a\) with \(N_a =\) `env.actions`.
- Each control step integrates the PDE for **`integration_steps`** substeps with timestep **`dt`**.
- **Physical duration per control step** \(\approx \texttt{integration\_steps} \times \texttt{dt}\) (e.g. \(100 \times 10^{-5} = 10^{-3}\,\mathrm{s}\)).
- **Design motion** between step boundaries is **linear** (`DesignInterpolator` from current design to design after applying the action over that interval).
- **Max displacement per action** (order of magnitude) is bounded by the RL/action space: scale \(\texttt{action\_speed} \times \texttt{dt} \times \texttt{integration\_steps}\) (see `build_action_space` usage in `WillisEnv`).

### 0.4 Training windows (`prepare_data`)

For each episode with \(L\) stored steps, and integer **`horizon`** \(H\):

- The code uses \(n = H - 1\) and loops `i` from `1` to `L - n`.
- Each training sample uses: initial **`states[i]`**, **`actions[i:i+n]`** (sequence of \(H\) actions), stacked **`tspans`**, stacked **`signals`** for those segments (`scripts/willis.jl`).

So **`horizon`** is both the **length of the action sequence** fed to the surrogate and the **depth of the unrolled prediction** during training and MPC.

### 0.5 File map (where to look)

| File | Purpose |
|------|---------|
| `scripts/data.jl` | Generate dataset + `env.bson` |
| `scripts/willis.jl` | `WillisEnv`, `WillisDynamics`, `WillisData`, `prepare_data`, circular constraints, MPC-related helpers |
| `scripts/improved_model.jl` | `ScatteredEnergyModel`, encoders, `LatentDynamics`, `train_loop`, constants `WILLIS_ASYMMETRY_SCALE`, `EPSILON` |
| `scripts/main.jl` | Train surrogate from episodes |
| `scripts/mpc.jl` | Load model + run `RandomShooting` (or `FixedDesignMPC`) |
| `src/dynamics.jl` | `WaveDynamics`, RK4 `Integrator` |
| `src/pml.jl`, `src/operators.jl`, `src/designs.jl`, `src/sources.jl` | PML, gradients, cylinders, harmonic source |

---

## 1. Motivation and conceptual story

### 1.1 What problem are we solving?

In many acoustic settings, **reciprocity** implies that exchanging source and observer does not change the measured response. For **directional** applications—steering, one-sided shielding, or **asymmetric** scattering—one wants responses that differ when waves arrive from **opposite** directions. A common way to **quantify** that in experiments and simulations is to compare **scattered energy** (or intensity) in **two observation regions** that are mirror images with respect to the device.

This project **does not** implement a full three-dimensional fluid–fluid interface solver. Instead, it uses a **two-dimensional scalar wave model** with **heterogeneous sound speed** representing **cylindrical scatterers** in a **fluid-like host**. The **physics story** is: *same frequency content from left vs right*, but **different total fields** when scatterers move, hence **different focal scattered energy**—a practical **left–right contrast** metric.

### 1.2 What “Willis-type” means here (careful wording)

In the **continuum mechanics** literature, **Willis materials** are often defined through **coupled constitutive relations** between stress and velocity beyond classical elasticity. This codebase **does not** explicitly discretize Willis tensors in the PDE.

What **is** implemented is a **directional scattering asymmetry objective** motivated by that literature:

- Two **opposing** excitations (left and right).
- **Scattered** field extracted via **total − incident**.
- **Gaussian focal masks** at \(x = \pm 10\,\mathrm{m}\) weighting where we care about energy.
- The **scalar signal** is essentially **left focal energy minus right focal energy** (or equivalent asymmetry used in training and MPC).

For a thesis or paper, phrase this as **“Willis-inspired directional coupling”** or **“asymmetric scattering optimized toward Willis-relevant observables”** unless you extend the model to full bianisotropic constitutive laws.

---

## 2. Domain, grid, and material model

### 2.1 Spatial domain

- The simulation uses a **structured 2D grid** (`TwoDim` in `src/dims.jl`).
- Typical data generation (`scripts/data.jl`) uses:
  - **`grid_size`**: half-width of a square domain in meters (e.g. **20 m** → physical extent roughly **\([-20,20]\)** in \(x\) and \(y\) depending on constructor).
  - **`elements`**: number of points per axis (e.g. **1024**), giving mesh spacing \(\Delta x\), \(\Delta y\).

**Meaning:** Each grid point carries field values; scatterers appear as regions where the **sound speed** differs from the background.

### 2.2 Background medium and scatterers

- **Background sound speed** \(c_0\) is set by `ambient_speed` in `WillisDynamics` (e.g. **`WATER = 1531`** m/s in `src/designs.jl` for many Willis runs).
- **Scatterers** are **circular cylinders** with centers \(\mathbf{r}_i = (x_i, y_i)\), radii \(r_i\), and intra-inclusion sound speed \(c_i\). The field `Cylinders` stores `pos`, `r`, and `c`.

**Meaning:** The PDE sees a **piecewise-constant** sound speed map \(c(\mathbf{x},t)\). Moving scatterers means **\(c(\mathbf{x},t)\) changes in time**—that is the **control**.

**Report tip:** If your abstract says “air,” ensure your **actual** dataset used **`AIR` (344 m/s)** or update the text to **water** (or “fluid host”) to match `env.bson`.

---

## 3. Governing equations (high-fidelity wave solver)

### 3.1 Scalar acoustic model (conceptual)

The high-fidelity dynamics follow a **scalar wave equation** with **heterogeneous** squared slowness written as \(b(\mathbf{x},t) = c(\mathbf{x},t)^2\) in the code’s first-order split form. Conceptually, with pressure-like variable \(U\) and auxiliary fields for PML:

\[
\frac{\partial^2 U}{\partial t^2} \approx c(\mathbf{x},t)^2 \nabla^2 U + \text{(PML terms)} + \text{(forcing)}
\]

The **exact** discrete form is implemented in `WillisDynamics` / `pml_wave_dynamics` in `scripts/willis.jl` and the generic `WaveDynamics` in `src/dynamics.jl`: six fields per sub-wave \((U, V_x, V_y, \Psi_x, \Psi_y, \Omega)\).

### 3.2 Why six fields?

**Perfectly Matched Layers (PML)** absorb outgoing waves at artificial boundaries. The implementation uses a **split-field PML** formulation: extra auxiliary variables \(\Psi_x,\Psi_y,\Omega\) absorb energy in the sponge layers so reflections from the boundary are small.

**Meaning for the report:** You are not using naive Dirichlet “hard walls” for an open domain; you use **PML** with parameters **`pml_width`** and **`pml_scale`**.

### 3.3 Spatial discretization

- First derivatives use a **sparse gradient** operator built from **forward, backward, and central** finite differences (`src/operators.jl`).
- Boundaries use special stencils for the **edges** of the 1D lines that build 2D \(\partial_x\), \(\partial_y\).

### 3.4 Time integration

- Time stepping uses **fourth-order Runge–Kutta (RK4)** (`runge_kutta` in `src/dynamics.jl`).
- The simulator wraps RK4 in an `Integrator` that can unroll trajectories for machine learning.

---

## 4. Willis setup: two sources and four wave subsystems

### 4.1 Physical meaning

To measure **left vs right** behavior, the code runs **two scenarios in parallel** within one state vector:

1. **Source 1** (left line excitation):  
   - **Incident**: uniform \(c_0\) (no scatterers).  
   - **Total**: heterogeneous \(c(\mathbf{x},t)\) (with scatterers).

2. **Source 2** (right line excitation):  
   - Same split: **incident** vs **total**.

So the state has **24** scalar fields (4 × 6):  
`wave¹_inc`, `wave¹_tot`, `wave²_inc`, `wave²_tot`.

**Meaning:** “Incident” answers: *what would the field be with only the background medium?*  
“Total” answers: *what is the field with the actual scatterers?*  
Their difference isolates **scattering** from the **direct** propagating field.

### 4.2 Incident vs total in equations

In `WillisDynamics`, the same forcing \(f^{(k)}\) drives both incident and total, but:

- Incident uses \(b_0 = c_0^2\) everywhere.
- Total uses \(b(\mathbf{x},t) = c(\mathbf{x},t)^2\) including cylinders.

This matches the standard decomposition used in scattering simulations.

---

## 5. Sources: opposing line excitation

### 5.1 Implementation

Each source is a `Source` struct (`src/sources.jl`): a **fixed spatial pattern** `source` (matrix) multiplied by **harmonic time dependence**:

\[
f^{(k)}(\mathbf{x}, t) = S^{(k)}(\mathbf{x}) \,\sin(2\pi f t)
\]

In `scripts/data.jl`, two **vertical lines** are set at approximately:

- **Left:** \(x \approx -14\,\mathrm{m}\)  
- **Right:** \(x \approx +14\,\mathrm{m}\)

so waves predominantly propagate **toward the center** from opposite sides.

### 5.2 Meaning

This is a **2D line source** model of **directional launching**, not a full 3D transducer model. For the paper, describe it as **harmonic line sources** at fixed \(x\) spanning the cross-range direction.

---

## 6. Frequency, wavenumber, and “low frequency”

Typical data scripts relate:

- A **size parameter** \(a\) (e.g. scatterer radius scale `uniform_radius`).
- A **nondimensional** **`Ka`** (product of wavenumber and \(a\)).
- Wavenumber \(k = \mathrm{Ka}/a\).
- Frequency \(f = \dfrac{k c}{2\pi}\) using a reference sound speed \(c\) (often **water** in `data.jl`).

**Meaning:** **`Ka`** is the standard compactness parameter: it tells you whether the scatterer is **small** compared to the wavelength. **Low Ka** usually means **weak scattering** and smoother fields; your narrative about “low-frequency plane waves” should tie to **actual** \(f\) and **grid resolution** (points per wavelength).

---

## 7. Scatterer kinematics and control actions

### 7.1 Design variables

Common modes:

- **Position-only** (`AdjustablePositionScatterers`): radii and \(c_i\) fixed; **positions** move within bounds.
- **Fully adjustable** (optional): positions and radii within min/max (see `build_fully_adjustable_scatterers_design_space` in `scripts/willis.jl`).

### 7.2 How motion is applied in time

When an action is taken, the code builds a **`DesignInterpolator`**: the design **linearly interpolates** from the state at time \(t_i\) to a new design at \(t_f\) over the integration segment.

**Meaning:** Control is **piecewise-linear in time** between decision steps—useful to mention as a **slew rate** or **motion constraint** in the report.

### 7.3 Bounds and non-overlap

- Initial random layouts can use **rejection sampling** so cylinders do not overlap (`sample_non_overlapping_circular_positions`).
- After actions, some pipelines **clamp** positions to a **circle** and may apply **overlap resolution** (see `DesignSpace` overrides in `scripts/willis.jl`).

**Meaning:** The optimizer must respect **geometric feasibility**; MPC adds an explicit **overlap penalty** in `scripts/mpc.jl`.

---

## 8. Scattering metrics and asymmetry (what you optimize)

### 8.1 Scattered field energy density

Let \(U^{(k)}_{\mathrm{tot}}\) be the total displacement field for source \(k\), and \(U^{(k)}_{\mathrm{inc}}\) the incident field. The code forms:

\[
u_{\mathrm{sc}}^{(k)} = \bigl(U^{(k)}_{\mathrm{tot}} - U^{(k)}_{\mathrm{inc}}\bigr)^2
\]

(squared scattered “displacement” proxy—consistent with an **energy-like** measure.)

### 8.2 Focal weighting

Two Gaussian masks \(w_{\mathrm{L}}(\mathbf{x})\), \(w_{\mathrm{R}}(\mathbf{x})\) are built with `normal(grid, x, y, σx, σy)` in `scripts/willis.jl`: centers **\((+10,0)\)** and **\((-10,0)\)** m, **σx = σy = 1** m (plus the normalization constant in that helper). Integrated focal signals are approximately:

\[
S_{\mathrm{L}}(t) \approx \Delta x\,\Delta y \sum_{ij} u_{\mathrm{sc}}^{(\cdot)} \, w_{\mathrm{L}}(x_i,y_j), \quad
S_{\mathrm{R}}(t) \approx \Delta x\,\Delta y \sum_{ij} u_{\mathrm{sc}}^{(\cdot)} \, w_{\mathrm{R}}(x_i,y_j)
\]

The implementation stacks contributions from both sources into a **`signal` matrix of shape `(2, 1 + integration_steps * actions)`** (two focal channels × all substeps in the episode). The **asymmetry** used in learning is **`signal[1,:] - signal[2,:]`** (after reshaping within `prepare_data` / `train_loop`), consistent with maximizing **directional contrast**.

**Meaning:** You are not integrating total scattered power over the whole domain; you emphasize **where** the scattered energy appears—left vs right **observation windows**.

---

## 9. Surrogate model (learned predictor)

### 9.1 Why a surrogate?

MPC needs **many** forward evaluations of the objective under candidate action sequences. The full 2D PDE is too expensive for real-time **random shooting** at large batch sizes, so the project trains a **neural surrogate** `ScatteredEnergyModel` (`scripts/improved_model.jl`) to predict the **time series of asymmetry** (or related signal) from:

- A **downsampled wave image** state (`WillisEnv` resizes total fields for the state).
- A **sequence of control actions** (design changes).

### 9.2 Architecture (high level)

1. **Wave encoder (CNN + spectral embedding):** Encodes spatial wave information into a **1D latent spectral representation** along a learned latent spatial axis (`latent_dim` as `OneDim`).
2. **Design encoder (hypernetwork-like chain):** Maps **normalized design parameters** (using `normalize(design, design_space)` with `EPSILON` for numerical safety) and **unrolled action sequences** to latent **wavespeed features** and their **time differences** (`build_wavespeed_fields`). Note: `build_wavespeed_fields` uses a **fixed** \(\Delta\) in the denominator (`1.0f-3` in code) to approximate \(\partial c/\partial t\); **must stay consistent** with how you trained.
3. **Latent dynamics (`LatentWillisDynamics`):** Integrates a **reduced 1D wave equation** with PML-like structure in latent space (fast approximate physics inside the network). Uses `ambient_speed` from `env`, **`freq`** from `source¹.freq`, and **PML parameters `pml_width` / `pml_scale` set in `main.jl`** (these are **latent-model** PML settings, not necessarily identical to `data.jl`’s `pml_width`—see §11.4).
4. **Decoder (`build_scattered_wave_decoder`):** 1D convolutions over latent space; for Willis, **`decode_signal`** splits latent features into **left** and **right** branches and returns **left − right** asymmetry per time (`scripts/willis.jl`).

### 9.3 Training objective

Training minimizes **mean squared error (MSE)** between predicted asymmetry and ground truth. Ground-truth asymmetry is constructed from stored `signals` by taking **channel differences**; targets are **scaled** by **`WILLIS_ASYMMETRY_SCALE` (default `1e4` in `improved_model.jl`)** so gradients remain well behaved. Optimizer: **Adam** with **gradient clipping** (`Optimisers.ClipNorm()` in `main.jl`).

**Meaning:** The surrogate is **supervised** to match the **focal asymmetry functional** of the full solver, not to match full 2D fields pixel-by-pixel.

---

## 10. MPC: random shooting with constraints

### 10.1 Policy class

The MPC used in `scripts/mpc.jl` is **`RandomShooting`**:

- At each control step, sample **`shots`** candidate **action sequences** of length **`horizon`** using a base random policy.
- Evaluate the **surrogate** on all candidates in batch.
- Pick the sequence minimizing a **cost**, then apply **only the first action** (receding horizon).

### 10.2 Cost function (conceptual)

For Willis, the code minimizes:

\[
J = -\sum_{t} \hat{A}(t) \;+\; \beta \,\phi(a) \;+\; \lambda_{\mathrm{overlap}}\, P_{\mathrm{overlap}}
\]

where:

- \(\hat{A}(t)\) is **predicted asymmetry** (larger is better → subtract in cost).
- \(\phi(a)\) is **`compute_action_penalty`**: sum of **Euclidean norms of each action vector** along the sequence (penalizes large motion).
- \(P_{\mathrm{overlap}}\) is **`overlap_penalty`** for `AdjustablePositionScatterers`: sum of \((r_i+r_j - \mathrm{dist}_{ij})^2\) over pairs that are too close.
- **`λ_overlap = 1e3`** in `scripts/mpc.jl` (tunable).

**Implementation detail:** For large `shots`, the surrogate is evaluated in **chunks of 32** (`batch_size`) to reduce CUDNN memory pressure.

**Alternative policy:** `FixedDesignMPC` in `mpc.jl` searches over **random static designs** with **zero future actions** (different optimization problem).

**Meaning:** This is **sample-based MPC**: it trades compute (many shots) for not needing differentiable trajectory optimization.

---

## 11. Complete parameter reference (all major knobs)

**Rule:** Numbers below are **defaults from the repository scripts** as of this writing. Your **published** run must use **one** consistent `dataset folder` + `env.bson` + `main.jl` path + `mpc.jl` `MODEL_PATH`/`epoch_number`. If `mpc.jl` still points at a different `main_path` than `main.jl`, update paths or the paper will describe two different experiments.

### 11.1 Data generation (`scripts/data.jl`)

| Parameter | Meaning | Typical value |
|-----------|---------|----------------|
| `STORAGE_PATH` | Root data directory | `ENV["WAVES_DATA_PATH"]` or `../scratch/data` |
| `Flux.device!(id)` | GPU device index for data gen | e.g. `2` |
| `grid_size` | Half-width of square domain (m) | `20.0` |
| `elements` | Grid points per axis | `1024` |
| `dt` | Substep time (s) | `1e-5` |
| `action_speed` | Scales max action per step (m/s scale in `build_action_space`) | `500.0` |
| `pml_width` | PML layer thickness (m) | `5.0` |
| `pml_scale` | PML strength multiplier | `10000.0` |
| `actions` | Control steps per episode \(N_a\) | `40` |
| `integration_steps` | RK4 substeps per control step | `100` |
| `num_scatterers` | Number of cylinders | `3` |
| `c` | Speed used in \(f = kc/(2\pi)\) **only** for frequency (often `1531`) | `1531.0` |
| `uniform_radius` | Reference radius \(a\) for Ka / position-only radius | `2.0` |
| `ka` | Nondimensional \(k a\) | `1.0` |
| `freq` | `Float32((k*c)/(2π))` — source frequency (Hz) | computed |
| `circle_radius` | Scatterers sampled / clamped inside this disk (m) | `9.0` |
| `radius_min`, `radius_max` | For `:fully_adjustable` mode | `0.2`, `0.8` |
| `scatterer_adjustment_mode` | `:position` or `:fully_adjustable` | `:position` |
| `episodes` | How many `episode*.bson` to generate | `500` |
| `name` | Dataset folder name (encodes radius, \(n\), freq, Ka) | see script |
| `source_x_left`, `source_x_right` | Line source x positions (m) | `-14`, `14` |
| `ambient_speed` in dynamics | **`WATER` (1531 m/s)** in shown script | — |
| `image_resolution` | Downsample of total field in `WaveEnvState` | `(512, 512)` |
| Policy | `RandomDesignPolicy` | Uniform random actions in `action_space` |

**Scatterer design space (position mode):** `build_moving_scatterers_design_space(num_scatterers, uniform_radius, circle_radius)` uses **square bounds** \([-r_c,r_c]^2\) per coordinate then **circular clamping**; initial **non-overlap** sampling; cylinder `c` set to **`DESIGN_SPEED = 3 * AIR`** in `willis.jl` (see `src/designs.jl` for `AIR`).

### 11.2 Surrogate training (`scripts/main.jl`)

| Parameter | Meaning | Typical value |
|-----------|---------|----------------|
| `STORAGE_PATH` | Must align with data | same as data |
| `main_path` | **Must match** `data.jl` output folder name | e.g. `Positional_adjustment_radius=2.0_n=3_freq=...` |
| `num_train_episodes`, `num_val_episodes` | Episode index ranges for train/val | `400`, `100` |
| `nfreq` | Fourier/sine embedding size | `200` |
| `h_size` | Hidden width (CNN dense, hypernet) | `256` |
| `activation` | Nonlinearity | `leakyrelu` |
| `latent_grid_size` | Latent 1D domain extent (m) | `30.0` |
| `latent_elements` | Latent grid points | `700` |
| `horizon` | Sliding window length / unroll depth | `20` |
| `batchsize` | Minibatch size | `16` |
| `train_steps`, `val_steps` | Batches per epoch for train/val | `16`, `5` |
| `pml_width`, `pml_scale` | **Latent** `LatentDynamics` PML | `10.0`, `10000.0` |
| `lr` | Adam learning rate | `1e-4` |
| `decay_rate` | Per-epoch LR decay factor | `1.0` |
| `k_size` | 1D conv kernel size in decoder | `2` |
| `epochs` | Total training epochs | `500` |
| `checkpoint_every` | Save frequency | `10` |
| `evaluation_samples` | Optional latent visualizations per epoch | `0` (off) |
| `loss_func` | `Flux.mse` | — |
| `WILLIS_ASYMMETRY_SCALE` | Target scaling (in `train_loop`) | `1e4` in `improved_model.jl` |

### 11.3 MPC (`scripts/mpc.jl`)

| Parameter | Meaning | Typical value |
|-----------|---------|----------------|
| `Flux.device!(id)` | GPU for MPC | e.g. `0` |
| `STORAGE_PATH`, `main_path` | **Must** point to dataset + trained model | user-specific |
| `episodes` path | `joinpath(main_path, "episodes")` | — |
| `latent_grid_size`, `latent_elements`, `horizon`, `nfreq`, `pml_scale`, `lr`, `batchsize` | **Must match training** | same as `main.jl` |
| `epoch_number` | Which checkpoint to load | e.g. `400` |
| `horizon` | Same as training | `20` |
| `shots` | Random trajectory samples per MPC step | `256` |
| `beta` | Weight on `compute_action_penalty` | `1.0` |
| `λ_overlap` | Overlap penalty weight | `1000.0` (`1e3f0`) |
| `env.actions` | How many MPC steps in the recorded episode | e.g. `100` |
| `render!` `seconds` | Video length mapping | e.g. `env.actions * 0.08f0` |

### 11.4 Consistency warning: two PML settings

- The **high-fidelity** dataset uses `pml_width` / `pml_scale` from **`data.jl`** inside `WillisDynamics` stored in `env.bson`.
- The **surrogate** uses `pml_width` / `pml_scale` from **`main.jl`** inside `LatentWillisDynamics`.  
If these differ (e.g. `5` vs `10` m width), the **paper** should state both: **simulation PML** vs **learned latent PML**.

### 11.5 Constants and implementation details (`improved_model.jl`)

| Symbol | Value | Role |
|--------|-------|------|
| `EPSILON` | `1e-3` | Avoids division by zero in design normalization |
| `WILLIS_ASYMMETRY_SCALE` | `1e4` | Scales asymmetry targets for MSE |
| `AddEpsilon` | `1e-5` | Added to CNN inputs for numerical stability |

---

## 12. Reproducibility checklist for the paper

1. **`WAVES_DATA_PATH`** (or default `scratch/data`) and **exact dataset folder name** from `scripts/data.jl`.  
2. **`env.bson`**: `dim`, `dt`, `integration_steps`, `actions`, `dynamics.ambient_speed`, `dynamics.source¹.freq` / `source².freq`, `pml_width` / `pml_scale`, `image_resolution`, `design_space` bounds.  
3. **Training**: `main_path` in `main.jl` matches §11.1 folder; `num_train_episodes` + `num_val_episodes` episode indices; full `MODEL_PATH` string (includes `latent_gs`, `latent_elements`, `horizon`, `nfreq`, `pml_scale`, `lr`, `batchsize`).  
4. **Surrogate**: `LatentWillisDynamics` PML from `main.jl` (§11.4) documented separately from simulation PML.  
5. **MPC**: `epoch_number`, `shots`, `beta`, `λ_overlap`, `env.actions`, `main_path` consistent with training data.  
6. **Hardware / software**: Julia / CUDA / Flux versions if required by venue; GPU id (`device!`) for reruns.

---

## 13. Suggested outline for the academic manuscript

1. **Introduction:** reciprocity, asymmetric scattering, adaptive metamaterials.  
2. **Physical model:** 2D scalar acoustics, cylinders, PML, line sources.  
3. **Scattering decomposition:** incident vs total; focal metrics; asymmetry definition.  
4. **Control formulation:** discrete-time actions, interpolation, constraints, overlap.  
5. **Surrogate:** architecture summary, training data generation, loss.  
6. **MPC:** random shooting, cost, horizon, computational budget.  
7. **Results:** asymmetry vs time, trajectories, ablations (optional).  
8. **Discussion:** limitations (2D, surrogate error, no full Willis tensors), future work.

---

## 14. Key limitations (honest methods paragraph)

- **2D scalar model**, not full elasticity or fluid coupling at interfaces.  
- **Line sources** rather than physical transducer directivity patterns.  
- **Surrogate error** can mis-rank MPC candidates; report validation error and sensitivity.  
- **“Willis”** should be used in a **phenomenological** sense unless you extend constitutive models.

---

*Generated to reflect the Waves.jl Willis MPC codebase structure (`src/`, `scripts/willis.jl`, `scripts/improved_model.jl`, `scripts/data.jl`, `scripts/main.jl`, `scripts/mpc.jl`). Update numeric claims against your frozen `env.bson` and dataset folder.*
