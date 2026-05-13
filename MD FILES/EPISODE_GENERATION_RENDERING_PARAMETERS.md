# Complete Parameter Reference: Episode Generation & Rendering

**For Presentation Use** - All parameters involved in Willis coupling episode generation and video rendering.

---

## 📐 **1. SPATIAL & TEMPORAL DISCRETIZATION**

| Parameter | Value | Unit | Description | Location |
|-----------|-------|------|-------------|----------|
| **grid_size** | `20.0` | m | Physical domain half-size (domain: `[-20, +20]` m) | `data.jl:19` |
| **elements** | `1024` | - | Number of grid points per dimension | `data.jl:20` |
| **dt** | `1e-5` | s | Time step size | `data.jl:21` |
| **integration_steps** | `100` | - | Number of time steps per action | `data.jl:28` |
| **image_resolution** | `(512, 512)` | pixels | Resolution for state storage (wave field images) | `data.jl:80` |

**Derived Quantities:**
- **Domain extent**: `[-20.0, +20.0]` m × `[-20.0, +20.0]` m (total: 40 m × 40 m)
- **Grid spacing**: `dx = dy = 40.0 / 1024 ≈ 0.0391` m
- **Total grid points**: `1024 × 1024 = 1,048,576` points
- **Time per action**: `integration_steps × dt = 100 × 1e-5 = 0.001` s

---

## ⚙️ **2. ENVIRONMENT PARAMETERS**

| Parameter | Value | Unit | Description | Location |
|-----------|-------|------|-------------|----------|
| **actions** | `20` | - | Number of actions per episode | `data.jl:27` |
| **action_speed** | `500.0` | m/s | Speed at which scatterer positions change | `data.jl:23` |
| **episodes** | `500` | - | Total number of episodes to generate | `data.jl:34` |
| **pml_width** | `5.0` | m | Perfectly Matched Layer width (outer boundary) | `data.jl:25` |
| **pml_scale** | `10000.0` | s⁻¹ | PML absorption strength (damping coefficient scale) | `data.jl:26` |

**Episode Structure:**
- **Total time steps per episode**: `actions × integration_steps = 20 × 100 = 2,000` steps
- **Episode duration**: `2,000 × dt = 2,000 × 1e-5 = 0.02` seconds
- **Action duration**: `integration_steps × dt = 100 × 1e-5 = 0.001` seconds per action

---

## 🎯 **3. SCATTERER PARAMETERS**

| Parameter | Value | Unit | Description | Location |
|-----------|-------|------|-------------|----------|
| **num_scatterers** | `60` (or `45`) | - | Number of scatterers | `data.jl:30` |
| **uniform_radius** | `0.5` | m | Radius of each scatterer (all uniform) | `data.jl:31` |
| **circle_radius** | `8.0` | m | Radius of circular region for scatterer placement | `data.jl:32` |

**Scatterer Constraints:**
- **Placement region**: Circular region centered at origin, radius = `8.0` m
- **Scatterer type**: Moving scatterers (positions adjustable via actions)
- **Scatterer shape**: Circular cylinders with uniform radius
- **Non-overlapping**: Scatterers cannot overlap (minimum distance = `2 × uniform_radius = 1.0` m)

---

## 🌊 **4. SOURCE PARAMETERS**

| Parameter | Value | Unit | Description | Location |
|-----------|-------|------|-------------|----------|
| **freq** | `500.0` | Hz | Frequency of both plane wave sources | `data.jl:24` |
| **source_x_left** | `-14.0` | m | X position of left source (propagates rightward) | `data.jl:48` |
| **source_x_right** | `14.0` | m | X position of right source (propagates leftward) | `data.jl:49` |
| **source_type** | Plane wave | - | Vertical line sources (full y-extent) | `data.jl:54-58` |

**Source Details:**
- **Left source**: Vertical line at `x = -14.0` m, propagates rightward (`+x` direction)
- **Right source**: Vertical line at `x = +14.0` m, propagates leftward (`-x` direction)
- **Wavelength**: `λ = c / f = 1531.0 / 500.0 ≈ 3.062` m
- **Wave period**: `T = 1 / f = 1 / 500.0 = 0.002` s

---

## 📍 **5. FOCAL REGION PARAMETERS**

| Parameter | Value | Unit | Description | Location |
|-----------|-------|------|-------------|----------|
| **focal_x_left** | `10.0` | m | X position of left focal region center | `willis.jl:270` |
| **focal_x_right** | `-10.0` | m | X position of right focal region center | `willis.jl:271` |
| **focal_y** | `0.0` | m | Y position of both focal regions | `willis.jl:270-271` |
| **focal_σx** | `1.0` | m | Standard deviation in x direction (Gaussian width) | `willis.jl:270-271` |
| **focal_σy** | `1.0` | m | Standard deviation in y direction (Gaussian width) | `willis.jl:270-271` |

**Focal Region Details:**
- **Left focal**: Gaussian mask centered at `(x=+10.0, y=0.0)` m
- **Right focal**: Gaussian mask centered at `(x=-10.0, y=0.0)` m
- **Gaussian shape**: `exp(-((x-μx)²/(2σx²) + (y-μy)²/(2σy²)))`
- **Effective extent**: `±3σ` ≈ `±3.0` m (99.7% of energy within `±3σ`)
- **Purpose**: Measure scattered energy (Willis coupling signal) at these locations

---

## 💧 **6. MEDIUM PARAMETERS**

| Parameter | Value | Unit | Description | Location |
|-----------|-------|------|-------------|----------|
| **ambient_speed** | `WATER` = `1531.0` | m/s | Speed of sound in water (ambient medium) | `data.jl:70` |
| **scatterer_speed** | Variable | m/s | Speed of sound inside scatterers (design-dependent) | `designs.jl` |

**Medium Details:**
- **Ambient medium**: Water (`c = 1531.0` m/s)
- **Scatterer material**: Design-dependent (can vary per scatterer)
- **Wave speed ratio**: `c_scatterer / c_water` determines scattering strength

---

## 📊 **7. PML (PERFECTLY MATCHED LAYER) PARAMETERS**

| Parameter | Value | Unit | Description | Location |
|-----------|-------|------|-------------|----------|
| **pml_width** | `5.0` | m | Width of PML layer on each side | `data.jl:25` |
| **pml_scale** | `10000.0` | s⁻¹ | Maximum PML damping coefficient | `data.jl:26` |
| **pml_profile** | Cubic | - | Damping profile: `σ(x) = ((x-x_start)/width)³ × scale` | `pml.jl` |

**PML Details:**
- **PML region**: `|x| > 15.0` m (outer 5.0 m on each side)
- **PML start**: `|x| = 15.0` m (domain boundary - PML width)
- **PML end**: `|x| = 20.0` m (domain boundary)
- **Damping at boundary**: `σ_max = 10000.0` s⁻¹
- **Purpose**: Absorb outgoing waves to prevent reflections

---

## 💾 **8. DATA STORAGE PARAMETERS**

| Parameter | Value | Description | Location |
|-----------|-------|-------------|----------|
| **STORAGE_PATH** | `scratch/data/` | Base directory for all datasets | `data.jl:11` |
| **dataset_name** | `willis_actions=20_moving_scatterers_radius=0.5_n=60_freq=500.0` | Dataset folder name (auto-generated) | `data.jl:39` |
| **episode_format** | `episode{N}/episode.bson` | Episode file structure | `data.jl:160-161` |
| **env_file** | `episodes/env.bson` | Environment configuration file | `data.jl:98` |

**File Structure:**
```
scratch/data/
└── willis_actions=20_moving_scatterers_radius=0.5_n=60_freq=500.0/
    └── episodes/
        ├── env.bson                    # Environment config
        ├── episode1/
        │   └── episode.bson            # Episode 1 data
        ├── episode2/
        │   └── episode.bson            # Episode 2 data
        └── ...
```

**Episode Data Contents:**
- **states**: `WaveEnvState[]` - Wave field snapshots (one per action)
- **actions**: `AbstractDesign[]` - Scatterer position changes (one per action)
- **tspans**: `Vector{Float32}[]` - Time spans for each action
- **signals**: `Matrix{Float32}[]` - Willis coupling signals `(2, time_steps)` per action

---

## 🎬 **9. RENDERING PARAMETERS**

### **9.1 Video Output Parameters**

| Parameter | Value | Unit | Description | Location |
|-----------|-------|------|-------------|----------|
| **FRAMES_PER_SECOND** | `24` | fps | Video frame rate | `plot.jl:5` |
| **minimum_value** | `-0.5` | - | Minimum color scale value (wave amplitude) | `render_episode.jl:371` |
| **maximum_value** | `0.5` | - | Maximum color scale value (wave amplitude) | `render_episode.jl:372` |
| **colormap** | `:ice` | - | Color scheme for wave visualization | `plot.jl:47` |
| **time_per_action** | `0.08` | s | Minimum time per action in video | `render_episode.jl:345` |
| **speedup_factor** | `0.1` | - | Time compression factor for long simulations | `render_episode.jl:352` |
| **min_video_duration** | `2.0` | s | Minimum video duration | `render_episode.jl:360` |

### **9.2 Rendering Calculation**

**Video Duration Calculation:**
```julia
total_time = sum([tspan[end] - tspan[1] for tspan in episode.tspans])
num_actions = length(episode)
min_video_duration = num_actions * time_per_action  # 20 × 0.08 = 1.6 s

if total_time > 1.0
    video_seconds = max(total_time * speedup_factor, min_video_duration)
else
    video_seconds = min_video_duration
end

video_seconds = max(video_seconds, 2.0)  # Ensure minimum 2 seconds
```

**Example:**
- **Episode duration**: `0.02` s (simulation time)
- **Number of actions**: `20`
- **Min duration**: `20 × 0.08 = 1.6` s
- **Speedup**: `0.02 × 0.1 = 0.002` s (too short)
- **Final duration**: `max(1.6, 2.0) = 2.0` s
- **Frames**: `2.0 × 24 = 48` frames
- **Frames per action**: `48 / 20 = 2.4` frames per action

### **9.3 Rendering Input Parameters**

| Parameter | Description | Usage |
|-----------|-------------|-------|
| **episode_file_path** | Path to episode `.bson` file | `render_episode.jl:ARGS[1]` |
| **output_path** | Path for output video (optional) | `render_episode.jl:ARGS[2]` |
| **dataset_name** | Dataset folder name (legacy mode) | `render_episode.jl:ARGS[1]` |
| **episode_number** | Episode number (legacy mode) | `render_episode.jl:ARGS[2]` |

**Usage Examples:**
```bash
# Direct file path mode
julia render_episode.jl scratch/data/willis_.../episodes/episode1/episode.bson

# Legacy mode
julia render_episode.jl willis_actions=20_... 1

# Custom output path
julia render_episode.jl episode.bson custom_output.mp4
```

---

## 📈 **10. SIGNAL MEASUREMENT PARAMETERS**

| Parameter | Shape | Description | Location |
|-----------|-------|-------------|----------|
| **env.signal** | `(2, time_steps)` | Willis coupling signal | `willis.jl:274` |
| **signal[1, :]** | `(time_steps,)` | Left focal region signal (x=+10m) | `willis.jl:359` |
| **signal[2, :]** | `(time_steps,)` | Right focal region signal (x=-10m) | `willis.jl:359` |

**Signal Calculation:**
```julia
# Scattered energy: (total_wave - incident_wave)²
u_sc = (wave_total - wave_incident) .^ 2

# Integrate over focal regions
signal = sum(u_sc .* focal_masks, dims=(1,2)) * dx * dy
```

**Signal Units:**
- **Physical meaning**: Scattered energy density (J/m²)
- **Higher signal** = More scattered energy = **Stronger Willis coupling**

---

## 🔧 **11. POLICY PARAMETERS**

| Parameter | Value | Description | Location |
|-----------|-------|-------------|----------|
| **policy_type** | `RandomDesignPolicy` | Policy for episode generation | `data.jl:93` |
| **action_space** | `DesignSpace` | Space of possible scatterer configurations | `data.jl:36-38` |

**Policy Details:**
- **RandomDesignPolicy**: Randomly samples scatterer positions from `design_space`
- **Action space**: `AdjustablePositionScatterers` with circular constraint
- **Action format**: Change in scatterer positions (can be zero for fixed design)

---

## 📋 **12. SUMMARY: KEY NUMBERS FOR PRESENTATION**

### **Domain & Grid:**
- **Domain**: `40 m × 40 m` (`[-20, +20]` m)
- **Grid**: `1024 × 1024` points (`0.0391` m spacing)
- **Time step**: `1e-5` s

### **Episode:**
- **Actions per episode**: `20`
- **Time steps per action**: `100`
- **Total time steps**: `2,000`
- **Episode duration**: `0.02` s (simulation time)

### **Sources:**
- **Frequency**: `500` Hz
- **Wavelength**: `3.062` m
- **Positions**: `x = ±14` m (plane waves)

### **Focal Regions:**
- **Positions**: `x = ±10` m
- **Gaussian width**: `σ = 1.0` m
- **Distance from PML**: `5.0` m (safe from damping)

### **Scatterers:**
- **Number**: `60` (or `45`)
- **Radius**: `0.5` m
- **Placement region**: Circle, radius `8.0` m

### **PML:**
- **Width**: `5.0` m (outer boundary)
- **Region**: `|x| > 15.0` m
- **Damping scale**: `10,000` s⁻¹

### **Rendering:**
- **Frame rate**: `24` fps
- **Video duration**: `≥ 2.0` s
- **Color range**: `[-0.5, +0.5]`
- **Colormap**: `:ice`

---

## 🎯 **13. WILLIS COUPLING MEASUREMENT**

**What is Measured:**
- **Scattered energy** in two focal regions (left and right)
- **Asymmetric metric**: `left_signal - right_signal`
- **Signal ratio**: `left_signal / right_signal`
- **Cumulative signal**: Time-integrated energy

**Why:**
- **Higher scattered energy** = Stronger coupling between sources via scatterers
- **Asymmetric signal** = Directional preference (Willis coupling effect)
- **Cumulative signal** = Total energy accumulated over time

---

## 📝 **14. DATASET NAMING CONVENTION**

**Format:** `willis_actions={actions}_moving_scatterers_radius={radius}_n={num_scatterers}_freq={freq}`

**Example:** `willis_actions=20_moving_scatterers_radius=0.5_n=60_freq=500.0`

**Components:**
- `actions=20`: Number of actions per episode
- `moving_scatterers`: Scatterers can move (position adjustable)
- `radius=0.5`: Scatterer radius in meters
- `n=60`: Number of scatterers
- `freq=500.0`: Source frequency in Hz

---

## 🔍 **15. FILE LOCATIONS**

| File | Purpose | Location |
|------|---------|----------|
| `scripts/data.jl` | Episode generation script | Main parameters |
| `scripts/render_episode.jl` | Video rendering script | Rendering parameters |
| `scripts/willis.jl` | WillisEnv definition | Focal regions, signal calculation |
| `scripts/plot.jl` | Rendering functions | Video output settings |
| `src/pml.jl` | PML implementation | PML parameters |
| `src/dims.jl` | Domain definition | Grid parameters |
| `src/designs.jl` | Scatterer materials | Medium speeds |

---

**End of Parameter Reference**
