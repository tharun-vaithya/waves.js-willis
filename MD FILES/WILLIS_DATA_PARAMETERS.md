# Willis Data Parameters - Complete Reference

This document lists all parameters, measurements, and configuration settings related to Willis coupling data files.

---

## 📐 Spatial & Temporal Discretization

| Parameter | Value | Unit | Description | Location |
|-----------|-------|------|-------------|----------|
| **grid_size** | `20.0` | m | Physical domain size (20m × 20m) | `data.jl:181` |
| **elements** | `1024` | - | Number of grid elements per dimension | `data.jl:182` |
| **dt** | `1e-5` | s | Time step size | `data.jl:183` |
| **integration_steps** | `100` | - | Number of time steps per action | `data.jl:190` |
| **image_resolution** | `(512, 512)` | pixels | Resolution for state storage (wave images) | `data.jl:242` |

**Grid Details:**
- Domain: `[-10.0, 10.0]` m in both x and y directions
- Grid spacing: `dx = dy ≈ 20.0 / 1024 ≈ 0.0195` m
- Total grid points: `1024 × 1024 = 1,048,576` points

---

## ⚙️ Environment Parameters

| Parameter | Value | Unit | Description | Location |
|-----------|-------|------|-------------|----------|
| **actions** | `100` (or `20`) | - | Number of actions per episode | `data.jl:189` |
| **action_speed** | `500.0` | m/s | Speed at which actions are applied | `data.jl:185` |
| **episodes** | `500` | - | Total number of episodes to generate | `data.jl:196` |
| **pml_width** | `5.0` | m | Perfectly Matched Layer width | `data.jl:187` |
| **pml_scale** | `10000.0` | - | PML absorption strength | `data.jl:188` |

**Episode Structure:**
- Each episode: `actions × integration_steps = 100 × 100 = 10,000` time steps
- Total episode duration: `10,000 × dt = 10,000 × 1e-5 = 0.1` seconds
- Action duration: `integration_steps × dt = 100 × 1e-5 = 0.001` seconds per action

---

## 🎯 Scatterer Parameters

| Parameter | Value | Unit | Description | Location |
|-----------|-------|------|-------------|----------|
| **num_scatterers** | `45` | - | Number of scatterers | `data.jl:192` |
| **uniform_radius** | `0.5` | m | Radius of each scatterer (all uniform) | `data.jl:193` |
| **circle_radius** | `8.0` | m | Radius of circular region for scatterer placement | `data.jl:194` |
| **scatterer_speed** | `3 × AIR = 1032.0` | m/s | Sound speed inside scatterers | `data.jl:80, 99` |
| **min_distance** | `2 × uniform_radius = 1.0` | m | Minimum distance between scatterer centers | `data.jl:24` |

**Scatterer Constraints:**
- **Position bounds**: `[-8.0, 8.0]` m in both x and y (circular region)
- **Non-overlap constraint**: Scatterers cannot overlap (minimum distance = 1.0 m)
- **Circular constraint**: Scatterers must remain within circle of radius 8.0 m
- **Design type**: `AdjustablePositionScatterers` (positions adjustable, radius fixed)

**Scatterer Properties:**
- All scatterers have **uniform radius** = 0.5 m
- All scatterers have **uniform speed** = 1032.0 m/s (3 × AIR)
- Positions are sampled using rejection sampling with collision detection

---

## 📡 Source Parameters

| Parameter | Value | Unit | Description | Location |
|-----------|-------|------|-------------|----------|
| **freq** | `500.0` | Hz | Frequency of both sources | `data.jl:186` |
| **source_x_left** | `-14.0` | m | X position of left source | `data.jl:210` |
| **source_x_right** | `14.0` | m | X position of right source | `data.jl:211` |
| **source_type** | Plane wave | - | Vertical line sources | `data.jl:216-220` |

**Source Configuration:**
- **Source 1 (Left)**: 
  - Position: `x = -14.0 m` (vertical line at fixed x)
  - Direction: Propagating **rightward** (→)
  - Amplitude: `1.0` (normalized)
  
- **Source 2 (Right)**:
  - Position: `x = +14.0 m` (vertical line at fixed x)
  - Direction: Propagating **leftward** (←)
  - Amplitude: `1.0` (normalized)

**Wave Fields:**
- Each source generates **4 wave fields**:
  1. `wave¹_inc` (channels 1-6): Incident wave from source 1 (without scatterers)
  2. `wave¹_tot` (channels 7-12): Total wave from source 1 (with scatterers)
  3. `wave²_inc` (channels 13-18): Incident wave from source 2 (without scatterers)
  4. `wave²_tot` (channels 19-24): Total wave from source 2 (with scatterers)

**Total wave state**: `24 channels` (6 channels × 4 wave fields)

---

## 🎯 Focal Region Parameters

| Parameter | Value | Unit | Description | Location |
|-----------|-------|------|-------------|----------|
| **focal_x_left** | `10.0` | m | X position of left focal region center | `willis.jl:270` |
| **focal_x_right** | `-10.0` | m | X position of right focal region center | `willis.jl:271` |
| **focal_y** | `0.0` | m | Y position of both focal regions | `willis.jl:270-271` |
| **focal_σx** | `1.0` | m | Standard deviation in x direction | `willis.jl:270-271` |
| **focal_σy** | `1.0` | m | Standard deviation in y direction | `willis.jl:270-271` |
| **focal_type** | Gaussian mask | - | 2D Gaussian distribution | `willis.jl:270-271` |

**Focal Region Details:**
- **Left focal region**: Gaussian centered at `(10.0, 0.0)` m
- **Right focal region**: Gaussian centered at `(-10.0, 0.0)` m
- Both are **2D Gaussian masks** with σ = 1.0 m
- Used to measure scattered energy in target regions

---

## 📊 Signal/Measurement Parameters

### Willis Signal Computation

The Willis coupling signal measures **scattered energy** in the focal regions:

```julia
# From willis.jl:351-359
u_inc = u[:, :, [1, 13], :]  # Incident fields (channels 1 and 13)
u_tot = u[:, :, [7, 19], :]  # Total fields (channels 7 and 19)
u_sc = (u_tot .- u_inc) .^ 2  # Scattered energy (squared difference)

# Integrate over focal regions
signal = sum(u_sc .* focal_masks, dims=(1,2)) * dx * dy
```

| Parameter | Value | Unit | Description | Location |
|-----------|-------|------|-------------|----------|
| **signal_shape** | `(2, time_steps)` | - | Signal array dimensions | `willis.jl:274` |
| **signal[1, :]** | - | J/m² | Scattered energy in **left focal region** (x=10m) | `willis.jl:359` |
| **signal[2, :]** | - | J/m² | Scattered energy in **right focal region** (x=-10m) | `willis.jl:359` |
| **signal_total** | `sum(signal, dims=1)` | J/m² | Total scattered energy (both regions) | MPC uses this |

**Signal Storage:**
- Signal array size: `(2, 1 + integration_steps × actions) = (2, 10,001)`
- First dimension: Left and right focal regions
- Second dimension: Time steps (one per integration step)
- Units: Energy density (J/m²) integrated over focal regions

**What the Signal Represents:**
- **Higher signal** = More scattered energy in focal regions = **Stronger Willis coupling**
- **Lower signal** = Less scattered energy = Weaker coupling
- **MPC maximizes** this signal by optimizing scatterer positions

---

## 💾 Data File Structure

### Episode File (`episode.bson`)

Each episode file contains:

| Field | Type | Shape | Description | Location |
|-------|------|-------|-------------|----------|
| **states** | `Vector{WaveEnvState}` | `(actions,)` | Wave states at each action | `data.jl:333` |
| **actions** | `Vector{AbstractDesign}` | `(actions,)` | Actions applied at each step | `data.jl:334` |
| **tspans** | `Vector{Vector{Float32}}` | `(actions, integration_steps)` | Time spans for each action | `data.jl:335` |
| **signals** | `Vector{Matrix{Float32}}` | `(actions, 2, integration_steps)` | Willis signals at each step | `data.jl:336` |

**WaveEnvState Structure:**
```julia
struct WaveEnvState
    dim::TwoDim                    # Grid dimensions
    tspan::Vector{Float32}         # Time span for this state
    wave_total::Array{Float32, 3}  # Wave image: (512, 512, 2)
    design::AbstractDesign         # Scatterer design at this state
end
```

**Wave Image Details:**
- Shape: `(512, 512, 2)` (downsampled from 1024×1024)
- Channels: `[wave¹_tot, wave²_tot]` (total fields from both sources)
- Resolution: `image_resolution = (512, 512)` pixels

**Action Structure:**
- Type: `AdjustablePositionScatterers`
- Contains: Scatterer position changes (delta positions)
- Bounds: Constrained by `action_speed × dt × integration_steps`

**Time Spans:**
- Each action has `integration_steps` time points
- Time span: `[t_start, t_start + dt, ..., t_start + (integration_steps-1)×dt]`
- Duration: `(integration_steps - 1) × dt = 99 × 1e-5 = 0.00099` seconds per action

### Environment File (`env.bson`)

Contains the `WillisEnv` object with all configuration:

```julia
env = WillisEnv(
    dim,                    # TwoDim(20.0, 1024)
    design_space,           # DesignSpace with scatterer bounds
    action_speed,           # 500.0 m/s
    dynamics,               # WillisDynamics with sources
    actions,                # 100 (or 20)
    integration_steps,     # 100
    dt,                     # 1e-5 s
    image_resolution        # (512, 512)
)
```

---

## 🔬 Physical Constants

| Constant | Value | Unit | Description | Location |
|----------|-------|------|-------------|----------|
| **AIR** | `344.0` | m/s | Speed of sound in air | `src/designs.jl:12` |
| **WATER** | `1531.0` | m/s | Speed of sound in water | `src/designs.jl:13` |
| **ALUMINIUM** | `3100.0` | m/s | Speed of sound in aluminium | `src/designs.jl:8` |
| **COPPER** | `2260.0` | m/s | Speed of sound in copper | `src/designs.jl:9` |
| **BRASS** | `2120.0` | m/s | Speed of sound in brass | `src/designs.jl:10` |

**Willis Configuration Uses:**
- **Ambient medium**: `WATER` (1531.0 m/s) - `data.jl:232`
- **Scatterer speed**: `3 × AIR = 1032.0` m/s - `data.jl:80`

---

## 📁 Dataset Naming Convention

Dataset name format:
```
willis_actions=<actions>_moving_scatterers_radius=<radius>_n=<num_scatterers>_freq=<freq>
```

**Example:**
```
willis_actions=20_moving_scatterers_radius=0.5_n=45_freq=500.0
```

**Components:**
- `actions=20`: Number of actions per episode
- `moving_scatterers`: Scatterers can move (position adjustable)
- `radius=0.5`: Scatterer radius in meters
- `n=45`: Number of scatterers
- `freq=500.0`: Source frequency in Hz

**File Structure:**
```
scratch/data/
└── willis_actions=20_moving_scatterers_radius=0.5_n=45_freq=500.0/
    └── episodes/
        ├── env.bson                    # Environment configuration
        ├── episode1/
        │   └── episode.bson            # Episode 1 data
        ├── episode2/
        │   └── episode.bson            # Episode 2 data
        └── ...
```

---

## 📈 Summary Statistics

### Per Episode:
- **Duration**: `0.1` seconds (100 actions × 0.001 s per action)
- **Time steps**: `10,000` total steps
- **States**: `100` states (one per action)
- **Actions**: `100` actions
- **Signal measurements**: `10,001` time points (one per integration step)

### Per Action:
- **Duration**: `0.001` seconds (100 integration steps × 1e-5 s)
- **Time steps**: `100` integration steps
- **Signal shape**: `(2, 100)` - 2 focal regions × 100 time steps

### Dataset:
- **Total episodes**: `500` episodes
- **Total actions**: `500 × 100 = 50,000` actions
- **Total time steps**: `500 × 10,000 = 5,000,000` time steps

---

## 🔍 Key Measurements Explained

### 1. **Willis Signal** (`env.signal`)
- **What**: Scattered energy integrated over focal regions
- **Shape**: `(2, time_steps)` - Left and right focal regions
- **Computation**: `∫∫ (scattered_wave² × focal_mask) dx dy`
- **Purpose**: Measure coupling strength between sources via scatterers

### 2. **Wave State** (`state(env)`)
- **What**: Snapshot of wave fields at current time
- **Contains**: 
  - Wave images: `(512, 512, 2)` - Total fields from both sources
  - Design: Current scatterer positions
  - Time span: Forward-looking time range
- **Purpose**: Input to neural network model

### 3. **Scattered Energy** (`u_sc`)
- **What**: Squared difference between total and incident waves
- **Formula**: `(u_tot - u_inc)²`
- **Purpose**: Quantifies energy scattered by scatterers

### 4. **Focal Masks** (`env.focal`)
- **What**: 2D Gaussian masks at target locations
- **Shape**: `(1024, 1024, 2)` - Full grid × 2 focal regions
- **Purpose**: Weight scattered energy by location (focus on target regions)

---

## 🎯 MPC Optimization Target

**What MPC Maximizes:**
- **Willis coupling signal** = Total scattered energy in focal regions
- **Formula**: `signal_total = sum(signal, dims=1)` (sum over both focal regions)
- **Goal**: Arrange scatterers to maximize coupling between sources

**MPC Cost Function:**
```julia
cost = -signal_total + beta × action_penalty
```
- Minimizing cost maximizes signal (negative signal = cost)
- `beta` balances signal maximization vs. action smoothness

---

## 📝 Notes

1. **Image Resolution**: Wave states are stored at `(512, 512)` resolution (downsampled from `1024×1024`) to save memory/disk space.

2. **Circular Constraint**: Scatterers are constrained to a circular region of radius 8.0 m, enforced after each action.

3. **Non-overlap**: Scatterers cannot overlap (minimum distance = 1.0 m between centers).

4. **Signal Units**: The signal represents energy density integrated over focal regions. The exact units depend on the normalization of wave fields.

5. **Time Stepping**: Uses Runge-Kutta integration with `dt = 1e-5` seconds per step.

6. **PML**: Perfectly Matched Layer (PML) absorbs waves at domain boundaries to prevent reflections.

---

## 🔗 Related Files

- **Data Generation**: `scripts/data.jl`
- **Willis Environment**: `scripts/willis.jl`
- **MPC Implementation**: `scripts/mpc.jl`
- **Model Training**: `scripts/main.jl`
- **Visualization**: `scripts/render_episode.jl`

---

*Last updated: Based on current codebase structure*

