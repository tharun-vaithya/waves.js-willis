# Positional adjustment **M = 4** — complete parameter & physics reference

Single self-contained specification for the dataset  
`Positional_adjustment_radius=2.0_n=4_freq=243.66621_Ka=2.0_non_overlap=true`:  
materials, PDE structure, numerics, surrogate, training, MPC, scripts, and recorded-run artifacts.  
Content is merged from `scripts/data.jl`, `scripts/main.jl`, `scripts/improved_model.jl`, `scripts/mpc.jl`, `scripts/verify_forward.jl`, `scripts/predictions.jl`, `scripts/evaluate_willis.jl`, `src/dynamics.jl`, `src/operators.jl`, `src/pml.jl`, `src/sources.jl`, `src/designs.jl`, `src/env.jl`, `MISC/scripts_v2/willis.jl` (Willis env / `WillisDynamics` / focal / design space when `scripts/willis.jl` is absent), and on-disk outputs under `scratch/data/...`.

---

## 1. Dataset identity and encoded physics

| Parameter | Value | Notes |
|-----------|-------|--------|
| Scatterer mode | `position` | Set `WAVES_SCATTERER_MODE=position` → `scatterer_adjustment_mode = :position` in `scripts/data.jl` |
| **M** | **4** | `WAVES_NUM_SCATTERERS`; folder `n=4` |
| Fixed cylinder radius **a** | **2.0** | `WAVES_UNIFORM_RADIUS`; folder `radius=2.0` |
| **Ka** | **2.0** | `WAVES_KA`; with \(a=2\), \(k=\mathrm{Ka}/a=1\) |
| Wavenumber **k** | **1.0** | `k = ka / uniform_radius` in `read_config()` |
| Sound speed **c** (frequency formula) | **1531.0** | `WAVES_SOUND_SPEED`; matches `WATER` |
| **Frequency** \(f\) | **243.66621** Hz | \(\texttt{freq} = (k\cdot c)/(2\pi)\) in `read_config()` |
| Non-overlap | **true** (name) | Initial sampling + geometry constraints |
| Ambient PDE speed \(c_0\) | **1531** m/s | `WillisDynamics(..., ambient_speed = WATER, ...)` |

---

## 2. End-to-end pipeline, time scales, and training windows

**Flow**

1. `scripts/data.jl` builds `WillisEnv` + `WillisDynamics`, saves `episodes/env.bson`, generates `episode*/episode.bson` with `RandomDesignPolicy`.
2. `scripts/main.jl` loads the same `env.bson`, builds `ScatteredEnergyModel` + `LatentWillisDynamics`, runs `prepare_data` sliding windows, trains with `willis_focal_loss`, writes `models/RERUN/.../epoch_*/model.bson`.
3. `scripts/mpc.jl` loads `env.bson` + checkpoint, runs `RandomShooting`, saves `willis_mpc_episode.bson`.

**Per episode**

- Control steps \(k = 1,\ldots,N_a\) with \(N_a =\) `env.actions`.
- Each step: `integration_steps` RK4 substeps at `dt` → physical duration \(\Delta T = \texttt{integration\_steps}\cdot\texttt{dt}\) (defaults: \(100\times10^{-5}=10^{-3}\,\mathrm{s}\)).
- Design moves piecewise-linearly in time via `DesignInterpolator` between step boundaries.

**Sliding windows (`prepare_data(WillisData, horizon)`)**

- Episode length \(L\) steps; horizon \(H\) (`WAVES_HORIZON`, default **20**).
- \(n = H - 1\); windows indexed \(i = 1,\ldots,L-n\).
- Each sample: `states[i]`, `actions[i:i+n]`, stacked `tspans`, stacked `signals` for that segment.

**Target scaling in training**

- Ground-truth focal signals are scaled by **`WILLIS_ASYMMETRY_SCALE`** (`WAVES_ASYMMETRY_SCALE`, default **1e4**) inside `train_loop` for stable gradients.

---

## 3. Notation

- \(U\): primary field (first component of each 6-field block).
- \(V_x,V_y\): auxiliary gradients.
- \(\Psi_x,\Psi_y,\Omega\): PML split fields.
- \(b = c^2\) or \(b_0=c_0^2\) for background-only blocks.
- \(\sigma_x,\sigma_y\): PML coefficients on the grid.
- \(f^{(k)}\): forcing for source \(k\in\{1,2\}\).

---

## 4. Physical model and equations

### 4.1 Material constants (`src/designs.jl`)

| Name | Value (m/s) | Use |
|------|---------------|-----|
| `WATER` | **1531.0** | `ambient_speed` / \(c_0\) in Willis data gen |
| `AIR` | **344.0** | Base for scatterer default speed |
| `DESIGN_SPEED` | **1032** (= \(3\times 344\)) | Default **inclusion** speed `c_i` for cylinders in positional design space |
| `ALUMINIUM` / `COPPER` / `BRASS` | 3100 / 2260 / 2120 | Available constants; not used for default positional cylinders |

**Piecewise heterogeneous field**

\[
c(\mathbf{x}) =
\begin{cases}
c_i, & \|\mathbf{x}-\mathbf{r}_i\| < r_i \\
c_0, & \text{else}
\end{cases}
\]

Implementation: per-cylinder masks; **overlapping** masks **sum** contributions; where the sum is zero, ambient \(c_0\) applies (`speed` for `Cylinders` in `src/designs.jl`).

**Positional M4 numeric contrast:** \(c_0=1531\), \(c_i=1032\) ⇒ \(c_i^2/c_0^2 \approx 0.452\).

### 4.2 Ka, frequency, and length scales (this dataset)

\[
k = \frac{\mathrm{Ka}}{a}, \qquad f = \frac{k\,c}{2\pi}.
\]

| Quantity | Value |
|----------|--------|
| Ka | **2.0** |
| \(a\) | **2.0** m |
| \(k\) | **1.0** m\(^{-1}\) |
| \(f\) | **≈243.66621** Hz |
| \(\omega=2\pi f\) | **≈1531** rad/s |
| \(\lambda=2\pi/k\) | **≈6.283** m |
| \(T=1/f\) | **≈4.10×10⁻³** s |
| Scatterer diameter \(2a\) | **4.0** m ≈ **0.64** \(\lambda\) |

### 4.3 Relation to scalar wave equation (continuous analogy)

Dropping PML, the first-order split is consistent with a **variable-coefficient** acoustic wave picture with \(b(\mathbf{x},t)=c(\mathbf{x},t)^2\); the implemented RHS is the split-field form below, not a direct \(\partial_{tt}-c^2\nabla^2\) stencil.

### 4.4 Willis state: 24 fields (`WillisDynamics` in `MISC/scripts_v2/willis.jl`)

Four 6-component sub-waves: (source 1 incident), (source 1 total), (source 2 incident), (source 2 total). **Incident** blocks use uniform \(b_0=c_0^2\). **Total** blocks use \(b(\mathbf{x},t)=c(\mathbf{x},t)^2\) from the moving design.

**Split-field semidiscrete RHS (one 6-field block)** — same structure as `pml_wave_dynamics` / `WaveDynamics` in `src/dynamics.jl`:

\[
\begin{aligned}
\dot{U} &= b\,(\partial_x V_x + \partial_y V_y) + \Psi_x + \Psi_y - (\sigma_x+\sigma_y)\,U - \Omega, \\
\dot{V}_x &= \partial_x(U + f) - \sigma_x V_x, \quad
\dot{V}_y = \partial_y(U + f) - \sigma_y V_y, \\
\dot{\Psi}_x &= b\,\sigma_x\,\partial_y V_y, \quad
\dot{\Psi}_y = b\,\sigma_y\,\partial_x V_x, \quad
\dot{\Omega} = \sigma_x \sigma_y\, U.
\end{aligned}
\]

\(\dot{U}\) is multiplied by **`bc`** (Dirichlet-style boundary mask on the outer grid ring) before packing.

### 4.5 Harmonic sources (`scripts/data.jl`, `src/sources.jl`)

`build_plane_wave_sources`: nearest grid column to `source_x_left` / `source_x_right` gets amplitude **1** on the full vertical line; zeros elsewhere.

\[
f^{(k)}(\mathbf{x},t) = S^{(k)}(\mathbf{x})\,\sin(2\pi f t), \quad f=\texttt{freq}.
\]

Defaults: strips near **\(x=-14\)** and **\(x=+14\)**.

### 4.6 PML profile (`src/pml.jl`)

\(w\): normalized distance into layer of width \(W=\texttt{pml\_width}\). Then

\[
\sigma_x(x,y) = \bigl[\mathrm{clamp}(w,0,1)\bigr]^3 \cdot s_{\mathrm{pml}}, \quad \sigma_y = \sigma_x^{\mathsf T}, \quad s_{\mathrm{pml}}=\texttt{pml\_scale}.
\]

This setup: **\(W=5.0\)**, **\(s_{\mathrm{pml}}=10000\)**.

### 4.7 Spatial gradients (`src/operators.jl`)

Spacing \(\Delta=(x_N-x_1)/(N-1)\). First derivative matrix:

- Interior: \(\partial_x u|_i \approx (u_{i+1}-u_{i-1})/(2\Delta)\).
- Left edge: stencil **\((-3,4,-1)/(2\Delta)\)** on nodes \((1,2,3)\).
- Right edge: **\((1,-4,3)/(2\Delta)\)** on \((N-2,N-1,N)\).

2D: \(\partial_x u = \nabla u\) (rows); \(\partial_y u = (\nabla u^{\mathsf T})^{\mathsf T}\).

**Laplacian** (defined for other operators): interior \(\,[1,-2,1]/\Delta^2\); specialized boundary rows for `laplacian()`.

### 4.8 RK4 (`src/dynamics.jl`)

\[
\begin{aligned}
k_1 &= f(u,t), \\
k_2 &= f(u+\tfrac{\Delta t}{2}k_1,\, t+\tfrac{\Delta t}{2}), \\
k_3 &= f(u+\tfrac{\Delta t}{2}k_2,\, t+\tfrac{\Delta t}{2}), \\
k_4 &= f(u+\Delta t\,k_3,\, t+\Delta t), \\
u &\leftarrow u + \frac{\Delta t}{6}(k_1+2k_2+2k_3+k_4).
\end{aligned}
\]

### 4.9 Gaussian focal masks and focal signals (`normal`, `WillisEnv` step)

\[
w(\mathbf{x}) = \frac{1}{2\pi\sigma_x\sigma_y}
\exp\!\left(
-\frac{(x-\mu_x)^2}{2\sigma_x^2}
-\frac{(y-\mu_y)^2}{2\sigma_y^2}
\right).
\]

Defaults: **\((\mu_x,\mu_y)=(10,0)\)** and **\((-10,0)\)**; **\(\sigma_x=\sigma_y=1\)**.

Squared scattered proxy per source \(k\):

\[
E_{\mathrm{sc}}^{(k)}(\mathbf{x},t) = \bigl(U^{(k)}_{\mathrm{tot}}-U^{(k)}_{\mathrm{inc}}\bigr)^2.
\]

Focal channels (pair \(k\)-th \(E_{\mathrm{sc}}\) with \(k\)-th mask):

\[
S_k(t) \approx \Delta x\,\Delta y \sum_{ij} E_{\mathrm{sc}}^{(k)}(\mathbf{x}_{ij},t)\, w^{(k)}(\mathbf{x}_{ij}), \quad k=1,2.
\]

\(\Delta x,\Delta y\) from `mean(diff(dim.x))`, `mean(diff(dim.y))`. Stored **`signal`**: **2 × (1 + integration_steps × actions)** substeps; training asymmetry uses **\(S_1-S_2\)** after windowing.

### 4.10 Design interpolation (`src/designs.jl`)

For \(t_f>t_i\),

\[
d(t) = d_i + \frac{\mathrm{clamp}(t;t_i,t_f)-t_i}{t_f-t_i}(d_f-d_i).
\]

If \(t_f=t_i\), code uses divisor **1** to avoid NaNs.

### 4.11 Positional design actions

`DesignSpace(design, action)` → **`clamp(design + action, low, high)`**; positional override projects centers back into **\(r\le\texttt{circle\_radius}\)** after adding `AdjustablePositionScatterers` deltas (`MISC/scripts_v2/willis.jl`).

**RandomDesignPolicy** action bound scale: **`action_speed × dt × integration_steps`** → default **\(500\times10^{-5}\times100 = 0.5\)** per position coordinate channel.

### 4.12 Surrogate interior (`scripts/improved_model.jl`)

**Design normalization** for encoder inputs:

\[
\tilde{d} = 2\,\frac{d-d_{\min}}{d_{\max}-d_{\min}+\varepsilon}-1, \quad \varepsilon=\texttt{EPSILON}=10^{-3}.
\]

**CNN input:** `AddEpsilon()` adds **\(10^{-5}\)** to activations.

**Latent 1D `LatentDynamics`** (each latent \(x\) index; forcing on latent channels):

\[
\begin{aligned}
\dot{u}_{\mathrm{inc}} &= C_0^2\,\partial_x v_{\mathrm{inc}} - \sigma\, u_{\mathrm{inc}}, \\
\dot{u}_{\mathrm{tot}} &= C_0^2\, c(\xi)\,\partial_x v_{\mathrm{tot}} - \sigma\, u_{\mathrm{tot}}, \\
\dot{v}_{\mathrm{inc}} &= \partial_x(u_{\mathrm{inc}}+f) - \sigma\, v_{\mathrm{inc}}, \\
\dot{v}_{\mathrm{tot}} &= \partial_x(u_{\mathrm{tot}}+f) - \sigma\, v_{\mathrm{tot}},
\end{aligned}
\]

with harmonic forcing assembled from latent channels and **`freq`** from `env.dynamics.source¹.freq`. **`LatentWillisDynamics`** stacks two such latent pipelines (left/right latent halves). This is a **reduced 1D** surrogate, not the full 2D grid.

**Wavespeed sequence derivative** (`build_wavespeed_fields`):

\[
\partial_\tau c \approx \frac{c_{j,\tau+1}-c_{j,\tau}}{\Delta_\tau}, \quad \Delta_\tau=\texttt{WAVES\_DESIGN\_DT}=10^{-3}
\]

(match \(\Delta T\) when \(\texttt{integration\_steps}\cdot\texttt{dt}=10^{-3}\)).

**Predicted asymmetry:** decoder yields \(\hat{S}_{\mathrm{L}},\hat{S}_{\mathrm{R}}\); asymmetry trace \(\hat{A}=\hat{S}_{\mathrm{L}}-\hat{S}_{\mathrm{R}}\) (implementation splits latent branches).

### 4.13 Training loss `willis_focal_loss` (`scripts/improved_model.jl`)

Let \(\hat{\mathbf{y}}\) be predicted **2-channel** focal signals and \(\mathbf{y}\) ground truth (aligned). Define channel MSE, \(\hat{A}=\hat{y}_1-\hat{y}_2\), \(A=y_1-y_2\), amplitude weights \(w\) from **`WILLIS_LOSS_WEIGHT_FLOOR`** + **`WILLIS_LOSS_WEIGHT_GAIN`** × normalized \(\max(|y_L|,|y_R|)\), peak-weighted MSE, and collapse penalty from asymmetry ratio vs **`WILLIS_LOSS_MIN_ASYM_RATIO`**.

\[
\mathcal{L} =
w_{\mathrm{ch}}\mathrm{MSE}_{\mathrm{ch}} +
w_{\mathrm{asym}}\mathrm{MSE}(\hat{A},A) +
w_{\mathrm{peak}}\mathrm{MSE}_{\mathrm{weighted}} +
w_{\mathrm{collapse}}\cdot(\cdots)^2.
\]

Defaults: \(w_{\mathrm{ch}}=0.5\), \(w_{\mathrm{asym}}=3.2\), \(w_{\mathrm{peak}}=3.6\), \(w_{\mathrm{collapse}}=6.0\) via ENV keys `WAVES_WILLIS_*` (see §7.5 table).

### 4.14 Classical `WaveEnv` (`src/env.jl`) — not Willis training target

Single-source env accumulates \(\sigma\) from scattered displacement energy with factor **/ 64**; reward \(\sum\sigma\). **Different** from Willis focal asymmetry supervision.

---

## 5. Simulation domain and grid

| Parameter | Value | ENV |
|-----------|-------|-----|
| **grid_size** | **20.0** | `WAVES_GRID_SIZE` → domain **\([-20,20]^2\)** |
| **elements** | **1024** | `WAVES_ELEMENTS` |
| \(\Delta x\) | **≈40/1023 ≈ 0.0391** | `TwoDim(grid_size, elements)` |
| **dt** | **1e-5** | `WAVES_DT` |
| **integration_steps** | **100** | `WAVES_DATA_INTEGRATION_STEPS` |
| \(\Delta T\) per control step | **0.001** s | product above |
| **actions** / episode | **60** default in `data.jl` | `WAVES_DATA_ACTIONS` — verify_forward reported **200**-step episodes ⇒ likely **`WAVES_DATA_ACTIONS=200`** for that data |
| **action_speed** | **500** | `WAVES_ACTION_SPEED` |
| **pml_width** / **pml_scale** | **5.0** / **10000** | `WAVES_PML_*` |
| **image_resolution** | **512×512** | `WAVES_IMAGE_RES` |
| Source \(x\) | **−14**, **+14** | `WAVES_SOURCE_X_LEFT`, `WAVES_SOURCE_X_RIGHT` |

---

## 6. Design space (positional / non-overlap)

| Item | Value |
|------|--------|
| Type | `AdjustablePositionScatterers` |
| Radius per cylinder | **\(a=2\)** (fixed) |
| Box bounds | **\([-8,8]^2\)** per coordinate (`circle_radius=8`) |
| Feasible set | disk **\(r\le 8\)** after projection |
| Initial sampling | rejection in disk; **min center distance \(2a=4\)** |
| Inclusion speed \(c_i\) | **1032** m/s (\(3\times\) AIR) |
| Episodes | target **500** (`WAVES_NUM_EPISODES`); on-disk sample had **episode479** max |

---

## 7. Data generation runtime

| ENV | Role |
|-----|------|
| `WAVES_DATA_PATH` | Default `<repo>/scratch/data` |
| `WAVES_DATASET_NAME` | Override folder name if needed |
| `WAVES_DATA_DEVICE` | GPU index (default **0**) |

---

## 8. Training (`scripts/main.jl`)

### 8.1 Paths and split

| Item | Default / positional run |
|------|---------------------------|
| `WAVES_DATASET_NAME` | Must be positional folder (main.jl’s built-in default is fully-adjustable — override) |
| `WAVES_HORIZON` | **20** |
| `WAVES_DATA_EPISODE_COUNT` | **412** declared; corrupt tail BSON excluded automatically |
| Train / val episodes | **360 / 52** when using full 412 quality split |

### 8.2 Informative window subsampling (`select_informative_windows`)

Score each step \(i\) using focal **`signals[i]`**: diff \(=\) row1−row2, \(\mathrm{ad}=|\mathrm{diff}|\), \(\mathrm{amp}=\max(|L|,|R|)\), \(\mathrm{sstd}=\mathrm{std}(\mathrm{ad})\);  
**score** \(= 1.4\max(\mathrm{ad}) + 0.85\,\mathrm{mean}(\mathrm{ad}) + 0.25\,\mathrm{sstd} + 0.18\max(\mathrm{amp})\).  
Keep top **`WAVES_MAX_WINDOWS_PER_TRAIN_EPISODE`** / **`_VAL_`** (defaults **56** quality / **20** fast).

### 8.3 Architecture — quality vs **saved positional run** (from checkpoint path + verify_forward)

| Parameter | Quality default | Saved run |
|-----------|-----------------|-----------|
| `WAVES_FAST_DEADLINE_MODE` | 0 | inferred **1** (fast-style) |
| `WAVES_NFREQ` | 200 / **128** fast | **128** |
| `WAVES_H_SIZE` | 256 / **192** fast | **192** |
| `WAVES_LATENT_GRID_SIZE` | 20 | **15.0** |
| `WAVES_LATENT_ELEMENTS` | 512 / **384** fast | **384** |
| `k_size` | 2 | fixed |
| Activation | `leakyrelu` | |
| Latent PML | `WAVES_PML_WIDTH` **5**, `WAVES_PML_SCALE` **10000** | matches folder tag `pml=10000.0` |

Checkpoint directory:

`models/RERUN/latent_gs=15.0_latent_elements=384_h=192_horizon=20_nfreq=128_pml=10000.0_lr=0.00012_batchsize=12/`

### 8.4 Optimization

| Parameter | Quality | Fast / saved |
|-----------|---------|--------------|
| `WAVES_BATCHSIZE` | 8 | **12** |
| `WAVES_LEARNING_RATE` | 8e-5 | **1.2e-4** / **0.00012** |
| `WAVES_LR_DECAY` | 0.9993 | 0.9990 fast |
| `WAVES_CLIP_NORM` | 1.0 | |
| `WAVES_EPOCHS` | 720 | 220 fast |
| `WAVES_TRAIN_STEPS` / `VAL_STEPS` | 32 / 12 | 20 / 6 fast |
| `WAVES_CHECKPOINT_EVERY` | 4 | 2 fast |
| `WAVES_SEED` | 42 | |

### 8.5 Loss ENV defaults (`improved_model.jl`)

| ENV | Default |
|-----|---------|
| `WAVES_ASYMMETRY_SCALE` | **1e4** |
| `WAVES_WILLIS_ASYM_WEIGHT` | **3.2** |
| `WAVES_WILLIS_PEAK_WEIGHT` | **3.6** |
| `WAVES_WILLIS_WEIGHT_FLOOR` | **0.15** |
| `WAVES_WILLIS_WEIGHT_GAIN` | **3.0** |
| `WAVES_WILLIS_CHANNEL_WEIGHT` | **0.5** |
| `WAVES_WILLIS_COLLAPSE_WEIGHT` | **6.0** |
| `WAVES_WILLIS_MIN_ASYM_RATIO` | **0.42** |
| `WAVES_DESIGN_DT` | **1e-3** |
| `EPSILON` | **1e-3** |
| `AddEpsilon` | **1e-5** |

### 8.6 Sanity checks

`WAVES_EXPECT_NUM_SCATTERERS=4`, `WAVES_EXPECT_KA=2`, `WAVES_EXPECT_UNIFORM_RADIUS=2`, `WAVES_EXPECT_SOUND_SPEED≈1531`.

### 8.7 Two PML widths (consistency)

- **High-fidelity** PML: from **`data.jl`** → stored in **`env.bson`** (**5.0**, **10000** for this run).
- **Latent** PML in **`main.jl`**: same ENV keys **`WAVES_PML_WIDTH`**, **`WAVES_PML_SCALE`** when training — for this run **also 5** and **10000** (checkpoint path). If you train with different latent PML than simulation, document both.

---

## 9. Prediction, evaluation, verification

### `scripts/predictions.jl`

Default dataset **positional M4**; `WAVES_MODEL_EPOCH` **epoch_158**; `WAVES_PRED_EPISODE` **81**; `WAVES_HORIZON` **20**.

### `scripts/evaluate_willis.jl`

Defaults include **`WAVES_MODEL_EPOCH=epoch_80`** — use **`epoch_158`** to match the saved run; `WAVES_VAL_EPISODE_RANGE` **101:110**; `WAVES_HORIZON` **20**.

### `scripts/verify_forward.jl`

`WAVES_VERIFY_EPISODE` **81**; `WAVES_VERIFY_WINDOW` **0** (auto max-score window); `WAVES_VERIFY_PHYSICS_STEPS` **24**; `WAVES_VERIFY_EPOCH` **epoch_158**; `WAVES_VERIFY_AGG_WINDOWS` **64**; `WAVES_VERIFY_AGG_MODE` **even**; seed **42**; device **0**.

**Example resolved checkpoint** (from stored `verify_report.txt`):

`<scratch>/data/Positional_adjustment_radius=2.0_n=4_freq=243.66621_Ka=2.0_non_overlap=true/models/RERUN/latent_gs=15.0_latent_elements=384_h=192_horizon=20_nfreq=128_pml=10000.0_lr=0.00012_batchsize=12/epoch_158/model.bson`

---

## 10. MPC (`scripts/mpc.jl`)

| Parameter | Default |
|-----------|---------|
| Device | `WAVES_MPC_DEVICE` or **`WAVES_TRAIN_DEVICE`** → **0** |
| Dataset | Set **`WAVES_DATASET_NAME`** to positional folder |
| Model | `models/RERUN/<newest subdir>` unless **`WAVES_MPC_MODEL_RUN_DIR`** |
| Epoch | **`WAVES_MPC_EPOCH`** **158** |
| **`env.actions`** for rollout | **60** via **`WAVES_MPC_ACTIONS`** |
| Horizon | **36** (`WAVES_MPC_HORIZON`) |
| Shots | **192** (`WAVES_MPC_SHOTS`); min **4** |
| \(\beta\) | **0.06** (`WAVES_MPC_BETA`) |
| Batch GPU eval | **16** (`WAVES_MPC_BATCH_SIZE`) |
| Overlap \(\lambda\) | **1000** (`WAVES_MPC_OVERLAP_LAMBDA`) |
| Asymmetry mode | **report** (`WAVES_MPC_ASYM_MODE`) |

**Conceptual cost** (minimize):

\[
J = -\texttt{asym\_gain}\cdot \texttt{asym\_score} + \beta\,\phi(a) + \lambda_{\mathrm{overlap}}\,P_{\mathrm{overlap}},
\]

\[
\phi(a) = \sum_{h=1}^{H} \|\mathrm{vec}(a_h)\|_2 \quad (\text{implementation uses concatenated seq}),
\]

\[
P_{\mathrm{overlap}} = \sum_{i<j}\bigl[\max(0,\, r_i+r_j-\|\mathbf{r}_i-\mathbf{r}_j\|)\bigr]^2
\]

evaluated on design after **first** action of each candidate sequence. **Only \(a_1\)** is executed (receding horizon).

Default **`report`** mode builds a weighted combination of mean/peak \(|L-R|\), mean/peak amplitudes, and asymmetry ratios on **predicted** traces (`WAVES_MPC_REPORT_SCALE`, `WAVES_MPC_W_*` weights — see script).

---

## 11. Derived quantities

| Quantity | Formula |
|----------|---------|
| \(\Delta x\) | \(\approx 2\cdot\texttt{grid\_size}/(\texttt{elements}-1)\) |
| \(\Delta T\) | \(\texttt{integration\_steps}\cdot\texttt{dt}\) |
| Action scale | \(\texttt{action\_speed}\cdot\texttt{dt}\cdot\texttt{integration\_steps}\) |
| Windows per episode | \(L - \texttt{horizon} + 1\) |

---

## 12. Recorded artifact examples (this dataset on disk)

### `willis_mpc_analysis/willis_mpc_metrics_report.txt`

```
MPC focal asymmetry diagnostics
-----------------------------
Absolute focal quantities use the same display scale as focal plots (WAVES_PLOT_SCALE or auto, as in verify_forward.jl). Ratios are unchanged.

mean(|L-R|)                  = 6.97784245e-01
peak(|L-R|)                  = 3.53920221e+00
mean amplitude               = 2.24226308e+00
peak amplitude               = 6.23891687e+00
mean asymmetry ratio         = 3.11057687e-01
peak asymmetry ratio         = 5.67187428e-01
```

---

## 13. Slurm scripts (`scripts/*.sh`)

| Script | Default env |
|--------|-------------|
| `data.sh` | **`WAVES_SCATTERER_MODE=fully_adjustable`** — set **`position`** for this dataset |
| `train.sh` | **`WAVES_DATASET_NAME`** fully-adjustable — **override** for positional |
| `mpc.sh` | Runs `mpc.jl`; export positional **`WAVES_DATASET_NAME`** first |

---

## 14. Repository note

`include("willis.jl")` is required by `data.jl`, `main.jl`, `evaluate_willis.jl`, `predictions.jl`. If **`scripts/willis.jl`** is missing, use **`MISC/scripts_v2/willis.jl`** (copy or symlink) — it defines **`WillisEnv`**, **`WillisDynamics`**, **`WillisData`**, **`prepare_data`**, **`build_moving_scatterers_design_space`**, focal **`normal`**, circle projection, non-overlap sampling.

---

## 15. Reproducibility checklist

1. **`WAVES_DATA_PATH`** and exact folder name **`Positional_adjustment_radius=2.0_n=4_freq=243.66621_Ka=2.0_non_overlap=true`**.
2. **`env.bson`**: `dim`, `dt`, `integration_steps`, `actions`, `dynamics.ambient_speed`, `source¹.freq` / `source².freq`, PML, `image_resolution`, `design_space`.
3. Training: **`MODEL_PATH`** string must encode **`latent_gs`**, **`latent_elements`**, **`horizon`**, **`nfreq`**, **`pml_scale`**, **`lr`**, **`batchsize`** consistently with **`mpc.jl`** resolution.
4. Document **simulation PML** (`env.bson`) vs **latent PML** (`main.jl`) if they ever differ.
5. MPC: **`WAVES_MPC_EPOCH`**, **`shots`**, **`beta`**, **`λ_overlap`**, **`WAVES_MPC_ACTIONS`**.

---

## 16. Scope and limitations

- **2D** scalar acoustic-style model with heterogeneous \(c(\mathbf{x})\); not full elasticity or bianisotropic Willis tensors.
- **Line sources** at fixed \(x\), not full transducer models.
- Surrogate error affects MPC ranking.
- “Willis” here means **dual-source directional scattering asymmetry** observables, not a full Willis continuum formulation.

---

## 17. Command-line replay (positional M4)

```bash
export WAVES_SCATTERER_MODE=position
export WAVES_NUM_SCATTERERS=4
export WAVES_UNIFORM_RADIUS=2.0
export WAVES_KA=2.0
export WAVES_CIRCLE_RADIUS=8.0
# export WAVES_DATA_ACTIONS=200   # if matching long episodes

julia --project=. scripts/data.jl

export WAVES_DATASET_NAME='Positional_adjustment_radius=2.0_n=4_freq=243.66621_Ka=2.0_non_overlap=true'
julia --project=. scripts/main.jl

export WAVES_MPC_EPOCH=158
julia --project=. scripts/mpc.jl
```

---

*Compiled as one file: repository sources + scratch artifacts. Date **2026-05-07**.*
