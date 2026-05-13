# Complete MPC Parameters & Plots Reference

**Comprehensive documentation of all Model Predictive Control (MPC) parameters, algorithms, cost functions, and analysis plots for Willis coupling optimization.**

---

## 🎯 **1. MPC OVERVIEW**

### **1.1 What is MPC?**

**Model Predictive Control (MPC)** is an optimization technique that:
- **Predicts future outcomes** using a trained neural network model
- **Evaluates multiple action sequences** (called "shots")
- **Selects the best action** based on predicted cost/reward
- **Repeats** at each time step (receding horizon control)

**For Willis Coupling:**
- **Objective**: Maximize scattered energy in focal regions (Willis coupling signal)
- **Method**: Find optimal scatterer positions that enhance wave coupling
- **Output**: Episode with optimized scatterer trajectories

---

## ⚙️ **2. MPC PARAMETERS**

### **2.1 Core MPC Parameters**

| Parameter | Value | Unit | Description | Location |
|-----------|-------|------|-------------|----------|
| **horizon** | `20` | steps | Prediction horizon (how many steps ahead to predict) | `mpc.jl:484` |
| **shots** | `256` | - | Number of random action sequences to evaluate | `mpc.jl:485` |
| **beta** | `1.0` (RandomShooting) | - | Action penalty weight (not used in FixedDesignMPC) | `mpc.jl:446` |
| **batch_size** | `32` | - | Batch size for GPU processing (avoids CUDNN errors) | `mpc.jl:91,198` |
| **env.actions** | `100` | - | Number of MPC actions to execute | `mpc.jl:492` |

**Parameter Explanations:**

**`horizon` (Prediction Horizon):**
- **What**: How many future steps the model predicts
- **Effect**: Longer horizon = better long-term planning, but slower computation
- **Trade-off**: `horizon = 20` balances prediction quality vs. speed
- **Physical meaning**: Predicts `20 × integration_steps = 20 × 100 = 2000` time steps ahead

**`shots` (Number of Evaluations):**
- **What**: Number of random action sequences to evaluate
- **Effect**: More shots = better optimization, but slower
- **FixedDesignMPC**: Evaluates `256` random designs
- **RandomShooting**: Evaluates `256` random action sequences
- **Trade-off**: `256` shots balances exploration vs. computation time

**`beta` (Action Penalty Weight):**
- **What**: Weight for action smoothness penalty (only in RandomShooting)
- **Effect**: Higher `beta` = smoother actions, lower `beta` = more aggressive optimization
- **Formula**: `cost = -signal + beta × action_penalty`
- **FixedDesignMPC**: Not used (designs are fixed, no penalty needed)

**`batch_size` (GPU Batch Size):**
- **What**: Number of shots processed simultaneously on GPU
- **Why**: CUDNN errors occur with very large batches (>32)
- **Solution**: Process `256` shots in batches of `32`
- **Batches**: `256 / 32 = 8` batches + `0` remaining

**`env.actions` (Episode Length):**
- **What**: Number of MPC actions to execute
- **Effect**: Longer episodes = more optimization time
- **Typical values**: `20`, `50`, `100` actions
- **Duration**: `100 × integration_steps × dt = 100 × 100 × 1e-5 = 0.01` seconds

---

### **2.2 Model Hyperparameters (Must Match Training!)**

| Parameter | Value | Unit | Description | Location |
|-----------|-------|------|-------------|----------|
| **latent_grid_size** | `30.0` | m | Latent space grid size | `mpc.jl:259` |
| **latent_elements** | `700` | - | Number of latent grid points | `mpc.jl:260` |
| **horizon** | `20` | steps | Prediction horizon (same as MPC) | `mpc.jl:261` |
| **nfreq** | `200` | - | Neural network frequency encoding | `mpc.jl:262` |
| **pml_scale** | `10000.0` | s⁻¹ | PML damping scale | `mpc.jl:263` |
| **lr** | `1e-4` | - | Learning rate (for reference, not used in MPC) | `mpc.jl:264` |
| **batchsize** | `16` | - | Training batch size (for reference) | `mpc.jl:265` |
| **epoch_number** | `400` | - | Model checkpoint epoch to load | `mpc.jl:271` |

**⚠️ CRITICAL: These MUST match `scripts/main.jl` training hyperparameters!**

**Why:**
- MPC uses a **pre-trained model** (doesn't train itself)
- Model architecture depends on these hyperparameters
- Mismatch causes errors or incorrect predictions

**Model Path:**
```
models/RERUN/latent_gs=30.0_latent_elements=700_horizon=20_nfreq=200_pml=10000.0_lr=0.0001_batchsize=16/epoch_400/model.bson
```

---

### **2.3 MPC Algorithm Types**

#### **2.3.1 FixedDesignMPC**

**Purpose**: Find a single optimal scatterer configuration and keep it fixed

**Parameters:**
- `model`: Trained neural network model
- `shots`: Number of random designs to evaluate (`256`)
- `horizon`: Prediction horizon (`20`)

**Algorithm:**
1. **First call**: Evaluate `shots` random designs with zero actions
2. **Select best**: Choose design with highest predicted signal
3. **Return action**: Action to move from current design to optimal design
4. **Subsequent calls**: Return zero action (keep design fixed)

**Code Structure:**
```julia
mutable struct FixedDesignMPC <: AbstractPolicy
    model::ScatteredEnergyModel
    shots::Int
    horizon::Int
    optimal_design::Union{Nothing, AbstractDesign}
    design_found::Bool
end
```

**Use Case**: Find optimal static scatterer arrangement (no movement after optimization)

---

#### **2.3.2 RandomShooting**

**Purpose**: Continuously optimize scatterer positions over time

**Parameters:**
- `policy`: Base policy for generating random actions
- `model`: Trained neural network model
- `horizon`: Prediction horizon (`20`)
- `shots`: Number of random action sequences (`256`)
- `beta`: Action penalty weight (`1.0`)

**Algorithm:**
1. **Generate shots**: Create `shots` random action sequences of length `horizon`
2. **Predict**: Evaluate each sequence using the model
3. **Compute cost**: `cost = -signal_total + beta × action_penalty`
4. **Select best**: Choose action sequence with minimum cost (maximum signal)
5. **Return first action**: Execute first action from best sequence
6. **Repeat**: At next time step, repeat process (receding horizon)

**Code Structure:**
```julia
struct RandomShooting <: AbstractPolicy
    policy::AbstractPolicy
    model::ScatteredEnergyModel
    horizon::Int
    shots::Int
    beta::Float32
end
```

**Use Case**: Continuous optimization with moving scatterers

---

## 📊 **3. MPC COST FUNCTIONS**

### **3.1 FixedDesignMPC Cost**

**Objective**: Maximize total signal (no action penalty)

**Formula:**
```julia
signal_total = sum(pred_signal, dims=1)  # Sum over time
optimal_design = designs[argmax(signal_total)]
```

**Explanation:**
- **No cost function**: Directly maximizes signal
- **Zero actions**: Evaluates designs with no movement
- **Single evaluation**: Finds best design once, then keeps it fixed

---

### **3.2 RandomShooting Cost**

**Objective**: Maximize signal while penalizing large actions

**Formula:**
```julia
signal_total = sum(pred_signal, dims=1)  # Sum over time
action_penalty = sum(sqrt(sum(action²)))  # L2 norm of actions
cost = -signal_total + beta × action_penalty
best_action = actions[argmin(cost)]
```

**Components:**

**Signal Total:**
- **What**: Sum of predicted signal over prediction horizon
- **Maximize**: Higher signal = stronger Willis coupling
- **Time integration**: `sum(pred_signal, dims=1)` sums over all time steps

**Action Penalty:**
- **What**: Penalty for large scatterer movements
- **Formula**: `sum(sqrt(sum(action²)))` (L2 norm)
- **Purpose**: Encourage smooth, gradual movements
- **Effect**: Higher `beta` = smoother actions, lower `beta` = more aggressive

**Cost Function:**
- **Minimize cost** = Maximize signal (negative signal = cost)
- **Balance**: `beta` controls trade-off between signal maximization and action smoothness

---

## 🎬 **4. MPC EXECUTION FLOW**

### **4.1 FixedDesignMPC Execution**

```
1. Load environment and model
   ↓
2. Create FixedDesignMPC policy
   ↓
3. Reset environment
   ↓
4. For each action step:
   ├─ If design_found == false:
   │  ├─ Generate 256 random designs
   │  ├─ Evaluate each with zero actions over horizon=20
   │  ├─ Find design with maximum signal
   │  ├─ Store optimal_design
   │  └─ Return action = optimal_design - current_design
   │
   └─ If design_found == true:
      └─ Return zero action (keep design fixed)
   ↓
5. Save episode and render video
```

**Timeline:**
- **Step 1**: Find optimal design (evaluates 256 designs)
- **Steps 2-100**: Keep design fixed (zero actions)

---

### **4.2 RandomShooting Execution**

```
1. Load environment and model
   ↓
2. Create RandomShooting policy
   ↓
3. Reset environment
   ↓
4. For each action step:
   ├─ Generate 256 random action sequences (horizon=20)
   ├─ Predict signal for each sequence using model
   ├─ Compute cost = -signal + beta × action_penalty
   ├─ Select sequence with minimum cost
   └─ Return first action from best sequence
   ↓
5. Save episode and render video
```

**Timeline:**
- **Every step**: Optimize action sequence (continuous optimization)

---

## 📈 **5. MPC OUTPUT FILES**

### **5.1 Episode File**

**File**: `willis_mpc_episode.bson`

**Location**: `scratch/data/willis_actions=20_.../willis_mpc_episode.bson`

**Contents:**
- **states**: `WaveEnvState[]` - Wave field snapshots (one per action)
- **actions**: `AbstractDesign[]` - MPC actions (scatterer position changes)
- **tspans**: `Vector{Float32}[]` - Time spans for each action
- **signals**: `Matrix{Float32}[]` - Willis coupling signals `(2, time_steps)` per action

**Usage**: Load with `WillisData(; path = "willis_mpc_episode.bson")`

---

### **5.2 Video File**

**File**: `willis_mpc_video.mp4`

**Location**: `scratch/data/willis_actions=20_.../willis_mpc_video.mp4`

**Contents**: Animated visualization of wave fields and scatterer positions

**Parameters:**
- **Duration**: `env.actions × 0.08 = 100 × 0.08 = 8.0` seconds
- **Frame rate**: `24` fps
- **Color range**: `[-0.5, +0.5]`
- **Colormap**: `:ice`

---

## 📊 **6. MPC ANALYSIS PLOTS**

### **6.1 Plot Generation Script**

**Script**: `scripts/willis_analysis_plot.jl`

**Input**: `willis_mpc_episode.bson`

**Output Directory**: `willis_analysis/`

**Plots Generated:**
1. **Signal Comparison** (`willis_signal_comparison.png`)
2. **Asymmetric Metric** (`willis_asymmetric_metric.png`)
3. **Cumulative Signal** (`willis_cumulative_signal.png`)
4. **Signal Ratio** (`willis_signal_ratio.png`)

---

### **6.2 Plot 1: Signal Comparison**

**File**: `willis_signal_comparison.png`

**What it Shows:**
- **Blue line**: Left focal region signal (x=+10m) over time
- **Red line**: Right focal region signal (x=-10m) over time
- **Green dashed line**: Total signal (left + right)

**Key Metrics:**
- **Signal magnitude**: Strength of Willis coupling
- **Signal difference**: Asymmetry between left and right
- **Temporal evolution**: How signal changes over time

**Interpretation:**
- **Higher signal** = Stronger Willis coupling
- **Large difference** = Asymmetric coupling (preference for one focal region)
- **Rising signal** = MPC successfully optimizing
- **Falling signal** = Wave dynamics (transient effects)

**For Presentation:**
- Shows **both focal regions** in one plot
- Demonstrates **asymmetry** (if lines diverge)
- Shows **optimization progress** (if signal increases)

---

### **6.3 Plot 2: Asymmetric Metric**

**File**: `willis_asymmetric_metric.png`

**What it Shows:**
- **Purple line**: `asymmetric_metric = left_signal - right_signal`
- **Black dashed line**: Zero (symmetric reference)

**Key Metrics:**
- **Mean**: Average asymmetry (positive = left preference, negative = right preference)
- **Std**: Variability of asymmetry
- **Max/Min**: Extreme asymmetry values

**Interpretation:**
- **Positive values**: Left focal region receives more energy
- **Negative values**: Right focal region receives more energy
- **Zero**: Symmetric coupling (equal energy in both regions)
- **Large magnitude**: Strong directional preference

**For Presentation:**
- **Best metric** for showing maximum asymmetric behavior
- **Clear visualization** of directional preference
- **Quantitative measure** of asymmetry strength

---

### **6.4 Plot 3: Cumulative Signal**

**File**: `willis_cumulative_signal.png`

**What it Shows:**
- **Blue line**: Cumulative left signal (time-integrated)
- **Red line**: Cumulative right signal (time-integrated)
- **Green dashed line**: Cumulative total signal

**Calculation:**
```julia
cumulative_left = cumsum(left_signal .* dt)
cumulative_right = cumsum(right_signal .* dt)
cumulative_total = cumsum(total_signal .* dt)
```

**Key Metrics:**
- **Slope**: Rate of energy accumulation
- **Final value**: Total energy accumulated over episode
- **Difference**: Total asymmetry (cumulative left - cumulative right)

**Interpretation:**
- **Increasing slope**: MPC successfully optimizing (energy accumulating)
- **Flat slope**: Steady state (no more optimization)
- **Large final value**: Strong overall Willis coupling
- **Large difference**: Strong cumulative asymmetry

**For Presentation:**
- Shows **total energy** accumulated over time
- Demonstrates **optimization success** (if slope increases)
- Shows **long-term asymmetry** (cumulative difference)

---

### **6.5 Plot 4: Signal Ratio**

**File**: `willis_signal_ratio.png`

**What it Shows:**
- **Orange line**: `signal_ratio = left_signal / right_signal`
- **Black dashed line**: Ratio = 1.0 (equal signals)

**Key Metrics:**
- **Ratio > 1.0**: Left receives more energy (e.g., ratio=2 means 2× more)
- **Ratio < 1.0**: Right receives more energy (e.g., ratio=0.5 means 2× less)
- **Ratio = 1.0**: Equal energy in both regions

**Interpretation:**
- **Ratio = 2.0**: Left gets 2× more energy than right
- **Ratio = 0.5**: Right gets 2× more energy than left
- **Ratio ≈ 1.0**: Symmetric coupling

**For Presentation:**
- **Relative comparison** of focal regions
- **Multiplicative measure** (easier to interpret than difference)
- **Shows balance** between left and right regions

---

## 🔍 **7. PLOT INTERPRETATION GUIDE**

### **7.1 Which Plot Shows Maximum Asymmetry?**

**Answer**: **Asymmetric Metric Plot** (`willis_asymmetric_metric.png`)

**Why:**
- **Direct measure**: `left - right` directly quantifies asymmetry
- **Zero reference**: Zero line shows symmetric baseline
- **Clear visualization**: Distance from zero = asymmetry strength
- **Best for presentation**: Most intuitive for showing directional preference

**Alternative**: Signal Comparison Plot also shows asymmetry (gap between lines)

---

### **7.2 Which Plot Shows Both Signals Visually?**

**Answer**: **Signal Comparison Plot** (`willis_signal_comparison.png`)

**Why:**
- **Both lines**: Shows left (blue) and right (red) signals together
- **Visual comparison**: Easy to see which is higher
- **Temporal evolution**: Shows how both signals change over time
- **Best for presentation**: Single plot showing both focal regions

---

### **7.3 Why Does Signal Rise, Then Fall, Then Flatten?**

**Explanation:**

**1. Rise Phase:**
- **MPC optimization**: Finding optimal scatterer arrangement
- **Wave buildup**: Waves accumulating in focal regions
- **Transient response**: Initial wave propagation

**2. Fall Phase:**
- **Wave dynamics**: Natural wave decay/dissipation
- **Transient effects**: Initial transients settling
- **PML absorption**: Some energy absorbed at boundaries

**3. Flatten Phase:**
- **Steady state**: Waves reach equilibrium
- **Fixed design**: Scatterers no longer moving (FixedDesignMPC)
- **Constant coupling**: Stable Willis coupling established

**This is normal and expected behavior!** Reflects MPC optimization and natural wave dynamics.

---

## 📋 **8. COMPLETE PARAMETER TABLE**

### **MPC Execution Parameters**

| Parameter | Value | Description |
|-----------|-------|-------------|
| `horizon` | `20` | Prediction horizon |
| `shots` | `256` | Number of evaluations |
| `beta` | `1.0` | Action penalty (RandomShooting only) |
| `batch_size` | `32` | GPU batch size |
| `env.actions` | `100` | Number of MPC actions |
| `epoch_number` | `400` | Model checkpoint epoch |

### **Model Hyperparameters**

| Parameter | Value | Must Match |
|-----------|-------|------------|
| `latent_grid_size` | `30.0` | `main.jl:36` |
| `latent_elements` | `700` | `main.jl:37` |
| `horizon` | `20` | `main.jl:38` |
| `nfreq` | `200` | `main.jl:33` |
| `pml_scale` | `10000.0` | `main.jl:42` |
| `lr` | `1e-4` | `main.jl:43` |
| `batchsize` | `16` | `main.jl:39` |

### **Plot Parameters**

| Plot | File | Key Metric |
|------|------|------------|
| Signal Comparison | `willis_signal_comparison.png` | Left vs Right signals |
| Asymmetric Metric | `willis_asymmetric_metric.png` | `left - right` |
| Cumulative Signal | `willis_cumulative_signal.png` | Time-integrated energy |
| Signal Ratio | `willis_signal_ratio.png` | `left / right` |

---

## 🎯 **9. MPC OPTIMIZATION OBJECTIVE**

### **9.1 What MPC Maximizes**

**Willis Coupling Signal:**
- **Definition**: Scattered energy integrated over focal regions
- **Formula**: `signal = ∫∫ (scattered_wave² × focal_mask) dx dy`
- **Components**: Left focal region (x=+10m) + Right focal region (x=-10m)
- **Goal**: Maximize total signal = maximize Willis coupling

**Physical Meaning:**
- **Higher signal** = Stronger wave interaction through scatterers
- **Asymmetric signal** = Directional coupling (Willis coupling effect)
- **Optimal arrangement** = Scatterer positions that maximize coupling

---

### **9.2 How MPC Achieves This**

**FixedDesignMPC:**
1. **Evaluates** 256 random scatterer configurations
2. **Predicts** signal for each configuration (with zero actions)
3. **Selects** configuration with highest predicted signal
4. **Applies** configuration and keeps it fixed

**RandomShooting:**
1. **Generates** 256 random action sequences
2. **Predicts** signal for each sequence
3. **Selects** sequence with maximum signal (minimum cost)
4. **Executes** first action from best sequence
5. **Repeats** at each time step (receding horizon)

---

## 📊 **10. SUMMARY STATISTICS**

### **10.1 Signal Statistics**

**From `willis_analysis_plot.jl`:**

- **Left focal region**:
  - Mean signal
  - Maximum signal
  - Total sum

- **Right focal region**:
  - Mean signal
  - Maximum signal
  - Total sum

- **Total signal**:
  - Mean signal
  - Maximum signal
  - Total sum

- **Asymmetric metric**:
  - Mean (average asymmetry)
  - Std (variability)
  - Max/Min (extreme values)

---

## 🎬 **11. RUNNING MPC**

### **11.1 Prerequisites**

1. **Trained model**: Train model using `scripts/main.jl` first
2. **Model checkpoint**: Use checkpoint from epoch 400+ for best results
3. **Environment**: Load Willis environment from dataset

### **11.2 Execution Steps**

```julia
# 1. Load environment and model
env = gpu(BSON.load("env.bson")[:env])
willis_model = gpu(BSON.load("model.bson")[:model])

# 2. Create MPC policy
mpc = FixedDesignMPC(willis_model, shots=256, horizon=20)

# 3. Run MPC episode
env.actions = 100
episode = WillisData(mpc, env)

# 4. Save results
save(episode, "willis_mpc_episode.bson")

# 5. Render video (optional)
render!(mpc, env, path="willis_mpc_video.mp4", seconds=8.0)

# 6. Generate plots
plot_willis_analysis("willis_mpc_episode.bson", output_dir="willis_analysis")
```

---

## 📈 **12. PRESENTATION TIPS**

### **12.1 Key Points to Highlight**

1. **MPC Objective**: Maximize Willis coupling signal
2. **Algorithm**: FixedDesignMPC finds optimal static configuration
3. **Evaluation**: 256 random designs evaluated
4. **Result**: Optimal scatterer arrangement maximizes coupling

### **12.2 Recommended Plots for Presentation**

1. **Signal Comparison**: Shows both focal regions and asymmetry
2. **Asymmetric Metric**: Best for showing maximum asymmetry
3. **Cumulative Signal**: Shows optimization success over time

### **12.3 Explanation Flow**

1. **Problem**: Maximize Willis coupling
2. **Method**: MPC evaluates designs, selects best
3. **Result**: Optimal scatterer configuration
4. **Validation**: Plots show increased signal and asymmetry

---

**End of MPC Parameters & Plots Reference**
