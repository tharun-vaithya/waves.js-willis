# Complete Plot Calculations Explained

**Detailed explanation of how each Willis coupling analysis plot is calculated, step-by-step.**

---

## 🔬 **1. FUNDAMENTAL SIGNAL CALCULATION**

### **1.1 Raw Signal Computation (During Episode Generation)**

**Location**: `scripts/willis.jl` lines 351-359

**Step-by-Step Calculation:**

```julia
# Step 1: Extract incident wave fields (waves WITHOUT scatterers)
u_inc = u[:, :, [1, 13], :]
# Channel 1:  Incident wave from source 1 (left, x=-14m)
# Channel 13: Incident wave from source 2 (right, x=+14m)
# Shape: (1024, 1024, 2, time_steps)

# Step 2: Extract total wave fields (waves WITH scatterers)
u_tot = u[:, :, [7, 19], :]
# Channel 7:  Total wave from source 1 (with scatterers)
# Channel 19: Total wave from source 2 (with scatterers)
# Shape: (1024, 1024, 2, time_steps)

# Step 3: Compute scattered energy (squared difference)
u_sc = (u_tot .- u_inc) .^ 2
# This is the energy that was redirected/scattered by scatterers
# Shape: (1024, 1024, 2, time_steps)

# Step 4: Get grid spacing
dim = cpu(env.dim)
dx = Flux.mean(diff(dim.x))  # Average x-spacing ≈ 0.0391 m
dy = Flux.mean(diff(dim.y))  # Average y-spacing ≈ 0.0391 m

# Step 5: Weight by focal regions and integrate
env.signal = dropdims(
    sum(u_sc .* env.focal[:, :, :, :], dims = (1, 2)), 
    dims = (1, 2)
) * dx * dy
# env.focal shape: (1024, 1024, 2) - left and right focal masks
# Result shape: (2, time_steps)
# signal[1, :] = Left focal region signal
# signal[2, :] = Right focal region signal
```

**Mathematical Formula:**
```
signal_left(t) = ∫∫ (u_sc(x,y,t) × focal_left(x,y)) dx dy
signal_right(t) = ∫∫ (u_sc(x,y,t) × focal_right(x,y)) dx dy
```

Where:
- `u_sc(x,y,t) = (u_tot(x,y,t) - u_inc(x,y,t))²` (scattered energy density)
- `focal_left(x,y)` = Gaussian mask centered at (x=+10m, y=0m)
- `focal_right(x,y)` = Gaussian mask centered at (x=-10m, y=0m)

**Physical Units**: Energy density (J/m²) integrated over area → Energy (J)

---

### **1.2 Focal Region Masks**

**Location**: `scripts/willis.jl` lines 269-272

**Gaussian Mask Formula:**
```julia
function normal(grid, x, y, σx, σy)
    μ = [x, y]  # Center position
    σ = [σx, σy]  # Standard deviations
    
    exponent = sum(((grid .- μ) .^ 2) ./ (2.0 * σ .^ 2))
    f = exp(-exponent) / (2.0 * π * σx * σy)
    
    return f
end

# Left focal region: centered at (x=+10m, y=0m)
f1 = normal(grid, 10.0f0, 0.0f0, 1.0f0, 1.0f0)

# Right focal region: centered at (x=-10m, y=0m)
f2 = normal(grid, -10.0f0, 0.0f0, 1.0f0, 1.0f0)

focal = cat(f1, f2, dims = 3)  # Shape: (1024, 1024, 2)
```

**Gaussian Formula:**
```
focal(x,y) = (1/(2πσxσy)) × exp(-((x-μx)²/(2σx²) + (y-μy)²/(2σy²)))
```

**Parameters:**
- **Left focal**: `μx = +10.0` m, `μy = 0.0` m, `σx = σy = 1.0` m
- **Right focal**: `μx = -10.0` m, `μy = 0.0` m, `σx = σy = 1.0` m

---

## 📊 **2. PLOT DATA PREPARATION**

### **2.1 Loading Episode Data**

**Location**: `scripts/willis_analysis_plot.jl` lines 24-67

**Steps:**

```julia
# Step 1: Load episode data
episode = WillisData(; path = episode_path)
# Contains:
# - episode.states: Vector{WaveEnvState} (one per action)
# - episode.actions: Vector{AbstractDesign} (scatterer position changes)
# - episode.tspans: Vector{Vector{Float32}} (time spans for each action)
# - episode.signals: Vector{AbstractMatrix{Float32}} (signals for each action)

# Step 2: Extract signals
signals = episode.signals
# Each signals[i] has shape (2, time_steps_per_action)
# signals[i][1, :] = Left focal region signal for action i
# signals[i][2, :] = Right focal region signal for action i

# Step 3: Extract time spans
tspans = episode.tspans
# Each tspans[i] is Vector{Float32} with time points for action i
```

---

### **2.2 Flattening Data**

**Location**: `scripts/willis_analysis_plot.jl` lines 69-75

**Steps:**

```julia
# Step 1: Concatenate all signals horizontally
all_signals = hcat(signals...)
# Shape: (2, total_time_steps)
# Combines signals from all actions into single arrays

# Step 2: Concatenate all time spans
all_times = vcat([tspan for tspan in tspans]...)
# Shape: (total_time_steps,)
# Combines time points from all actions

# Step 3: Extract left and right signals
left_signal = all_signals[1, :]   # Shape: (total_time_steps,)
right_signal = all_signals[2, :]  # Shape: (total_time_steps,)

# Step 4: Compute total signal
total_signal = left_signal .+ right_signal
# Shape: (total_time_steps,)
```

**Example:**
- If episode has `20` actions, each with `100` integration steps:
- `total_time_steps = 20 × 100 = 2000`
- `all_signals` shape: `(2, 2000)`
- `all_times` shape: `(2000,)`

---

## 📈 **3. PLOT 1: SIGNAL COMPARISON**

### **3.1 Calculation**

**File**: `willis_signal_comparison.png`

**Location**: `scripts/willis_analysis_plot.jl` lines 80-99

**Data Used:**
- `all_times`: Time points `(total_time_steps,)`
- `left_signal`: Left focal region signal `(total_time_steps,)`
- `right_signal`: Right focal region signal `(total_time_steps,)`
- `total_signal`: Sum of left and right `(total_time_steps,)`

**Plot Elements:**
```julia
# Blue line: Left focal region signal
lines!(ax1, all_times, left_signal, 
    label = "Left Focal Region (x=10m)", 
    linewidth = 2, color = :blue)

# Red line: Right focal region signal
lines!(ax1, all_times, right_signal, 
    label = "Right Focal Region (x=-10m)", 
    linewidth = 2, color = :red)

# Green dashed line: Total signal
lines!(ax1, all_times, total_signal, 
    label = "Total Signal", 
    linewidth = 2, color = :green, linestyle = :dash)
```

**What It Shows:**
- **X-axis**: Time (seconds)
- **Y-axis**: Scattered energy signal (energy units)
- **Three lines**: Left signal, right signal, and their sum

**Interpretation:**
- **Higher values** = More scattered energy = Stronger Willis coupling
- **Gap between lines** = Asymmetry (left vs right)
- **Rising trend** = MPC optimizing (signal increasing)

---

## 📊 **4. PLOT 2: ASYMMETRIC METRIC**

### **4.1 Calculation**

**File**: `willis_asymmetric_metric.png`

**Location**: `scripts/willis_analysis_plot.jl` lines 101-129

**Formula:**
```julia
# Compute asymmetric metric: difference between left and right
asymmetric_metric = left_signal .- right_signal
# Shape: (total_time_steps,)
```

**Mathematical Definition:**
```
asymmetric_metric(t) = signal_left(t) - signal_right(t)
```

**Plot Elements:**
```julia
# Purple line: Asymmetric metric
lines!(ax2, all_times, asymmetric_metric, 
    linewidth = 2, color = :purple)

# Black dashed line: Zero reference (symmetric)
hlines!(ax2, [0.0], 
    color = :black, linestyle = :dash, 
    linewidth = 1, label = "Symmetric (zero)")

# Statistics annotation
mean_asym = mean(asymmetric_metric)
std_asym = std(asymmetric_metric)
text!(ax2, 
    "Mean: $(round(mean_asym, digits=4))\nStd: $(round(std_asym, digits=4))",
    position = (all_times[end] * 0.7, maximum(asymmetric_metric) * 0.8),
    fontsize = 14
)
```

**Statistics Calculated:**
```julia
mean_asym = mean(asymmetric_metric)  # Average asymmetry
std_asym = std(asymmetric_metric)    # Standard deviation
maximum(asymmetric_metric)           # Maximum asymmetry
minimum(asymmetric_metric)           # Minimum asymmetry
```

**What It Shows:**
- **X-axis**: Time (seconds)
- **Y-axis**: Signal difference (left - right)
- **Zero line**: Reference for symmetric coupling
- **Positive values**: Left receives more energy
- **Negative values**: Right receives more energy
- **Magnitude**: Strength of asymmetry

**Interpretation:**
- **|asymmetric_metric| > 0**: Asymmetric Willis coupling
- **asymmetric_metric = 0**: Symmetric coupling (balanced)
- **Large magnitude**: Strong directional preference

---

## 📈 **5. PLOT 3: CUMULATIVE SIGNAL**

### **5.1 Calculation**

**File**: `willis_cumulative_signal.png`

**Location**: `scripts/willis_analysis_plot.jl` lines 131-158

**Step-by-Step:**

```julia
# Step 1: Compute time differences
dt = diff(all_times)
# Shape: (total_time_steps - 1,)
# dt[i] = all_times[i+1] - all_times[i]

# Step 2: Pad dt for cumulative sum
dt = [dt[1]; dt]
# Shape: (total_time_steps,)
# First element duplicated to match signal length

# Step 3: Compute cumulative signals
cumulative_left = cumsum(left_signal .* dt)
cumulative_right = cumsum(right_signal .* dt)
cumulative_total = cumsum(total_signal .* dt)
# Shape: (total_time_steps,)
```

**Mathematical Formula:**
```
cumulative_left(t) = ∫₀ᵗ signal_left(τ) dτ
                    ≈ Σᵢ signal_left(tᵢ) × Δtᵢ
```

**Discrete Integration:**
```julia
cumulative[i] = Σⱼ₌₁ᵢ signal[j] × dt[j]
```

**Plot Elements:**
```julia
# Blue line: Cumulative left signal
lines!(ax3, all_times, cumulative_left, 
    label = "Left (cumulative)", 
    linewidth = 2, color = :blue)

# Red line: Cumulative right signal
lines!(ax3, all_times, cumulative_right, 
    label = "Right (cumulative)", 
    linewidth = 2, color = :red)

# Green dashed line: Cumulative total signal
lines!(ax3, all_times, cumulative_total, 
    label = "Total (cumulative)", 
    linewidth = 2, color = :green, linestyle = :dash)
```

**What It Shows:**
- **X-axis**: Time (seconds)
- **Y-axis**: Cumulative scattered energy (energy × time)
- **Slope**: Rate of energy accumulation
- **Final value**: Total energy accumulated over episode

**Interpretation:**
- **Increasing slope**: Energy accumulating (MPC optimizing)
- **Flat slope**: Steady state (no more accumulation)
- **Large final value**: Strong overall Willis coupling
- **Difference between lines**: Cumulative asymmetry

---

## 📊 **6. PLOT 4: SIGNAL RATIO**

### **6.1 Calculation**

**File**: `willis_signal_ratio.png`

**Location**: `scripts/willis_analysis_plot.jl` lines 160-181

**Formula:**
```julia
# Avoid division by zero: add small epsilon to denominator
signal_ratio = left_signal ./ (right_signal .+ Float32(1e-10))
# Shape: (total_time_steps,)
```

**Mathematical Definition:**
```
signal_ratio(t) = signal_left(t) / signal_right(t)
```

**Epsilon Addition:**
- **Why**: Prevents division by zero when `right_signal ≈ 0`
- **Value**: `1e-10` (very small, negligible effect)
- **Effect**: Ensures numerical stability

**Plot Elements:**
```julia
# Orange line: Signal ratio
lines!(ax4, all_times, signal_ratio, 
    linewidth = 2, color = :orange)

# Black dashed line: Ratio = 1 (equal signals)
hlines!(ax4, [1.0], 
    color = :black, linestyle = :dash, 
    linewidth = 1, label = "Equal (ratio=1)")
```

**What It Shows:**
- **X-axis**: Time (seconds)
- **Y-axis**: Ratio (left / right)
- **Ratio = 1.0**: Equal energy in both regions (symmetric)
- **Ratio > 1.0**: Left receives more energy
- **Ratio < 1.0**: Right receives more energy

**Interpretation:**
- **Ratio = 2.0**: Left gets 2× more energy than right
- **Ratio = 0.5**: Right gets 2× more energy than left
- **Ratio ≈ 1.0**: Symmetric coupling
- **Ratio >> 1**: Strong left preference
- **Ratio << 1**: Strong right preference

---

## 📋 **7. SUMMARY STATISTICS**

### **7.1 Calculated Statistics**

**Location**: `scripts/willis_analysis_plot.jl` lines 183-209

**Left Focal Region:**
```julia
mean(left_signal)      # Average signal value
maximum(left_signal)   # Peak signal value
sum(left_signal)       # Total signal sum
```

**Right Focal Region:**
```julia
mean(right_signal)     # Average signal value
maximum(right_signal)  # Peak signal value
sum(right_signal)      # Total signal sum
```

**Total Signal:**
```julia
mean(total_signal)     # Average total signal
maximum(total_signal)  # Peak total signal
sum(total_signal)      # Total signal sum
```

**Asymmetric Metric:**
```julia
mean(asymmetric_metric)    # Average asymmetry
std(asymmetric_metric)     # Standard deviation
maximum(asymmetric_metric) # Maximum asymmetry
minimum(asymmetric_metric) # Minimum asymmetry
```

---

## 🔍 **8. COMPLETE CALCULATION FLOW**

### **8.1 End-to-End Flow**

```
1. Episode Generation (willis.jl)
   ↓
   Wave simulation with scatterers
   ↓
   Extract u_inc and u_tot
   ↓
   Compute u_sc = (u_tot - u_inc)²
   ↓
   Weight by focal masks and integrate
   ↓
   Store signals: (2, time_steps_per_action)
   ↓
2. Plot Generation (willis_analysis_plot.jl)
   ↓
   Load episode data
   ↓
   Extract signals and time spans
   ↓
   Flatten: hcat(signals...) → (2, total_time_steps)
   ↓
   Extract: left_signal, right_signal
   ↓
   Compute metrics:
   - total_signal = left + right
   - asymmetric_metric = left - right
   - cumulative_left = cumsum(left × dt)
   - cumulative_right = cumsum(right × dt)
   - signal_ratio = left / (right + ε)
   ↓
   Generate plots
```

---

## 📐 **9. MATHEMATICAL FORMULAS SUMMARY**

### **9.1 Fundamental Signal**

```
u_sc(x,y,t) = (u_tot(x,y,t) - u_inc(x,y,t))²

signal_left(t) = ∫∫ u_sc(x,y,t) × focal_left(x,y) dx dy
signal_right(t) = ∫∫ u_sc(x,y,t) × focal_right(x,y) dx dy
```

### **9.2 Derived Metrics**

```
total_signal(t) = signal_left(t) + signal_right(t)

asymmetric_metric(t) = signal_left(t) - signal_right(t)

cumulative_left(t) = ∫₀ᵗ signal_left(τ) dτ

cumulative_right(t) = ∫₀ᵗ signal_right(τ) dτ

signal_ratio(t) = signal_left(t) / signal_right(t)
```

### **9.3 Statistics**

```
mean = (1/N) × Σᵢ signal[i]
std = √((1/N) × Σᵢ (signal[i] - mean)²)
max = max(signal)
min = min(signal)
sum = Σᵢ signal[i]
```

---

## 🎯 **10. PHYSICAL INTERPRETATION**

### **10.1 What Each Metric Represents**

**Signal (left/right):**
- **Physical meaning**: Scattered energy density integrated over focal region
- **Units**: Energy (J) or Energy density × Area
- **Higher value**: More energy redirected to focal region

**Asymmetric Metric:**
- **Physical meaning**: Difference in scattered energy between directions
- **Units**: Energy (J)
- **Non-zero**: Directional preference in Willis coupling

**Cumulative Signal:**
- **Physical meaning**: Total energy accumulated over time
- **Units**: Energy × Time (J·s)
- **Increasing**: Energy continuously accumulating

**Signal Ratio:**
- **Physical meaning**: Relative balance between focal regions
- **Units**: Dimensionless
- **Ratio ≠ 1**: Asymmetric coupling

---

## 📊 **11. NUMERICAL IMPLEMENTATION DETAILS**

### **11.1 Integration Method**

**Spatial Integration:**
```julia
# Discrete integration over 2D grid
signal = sum(u_sc .* focal_mask, dims=(1,2)) * dx * dy
```

**Trapezoidal Rule:**
- Uses average grid spacing: `dx = mean(diff(x))`
- Assumes uniform grid spacing
- Approximates: `∫∫ f(x,y) dx dy ≈ Σᵢⱼ f(xᵢ,yⱼ) × Δx × Δy`

**Time Integration (Cumulative):**
```julia
# Discrete integration over time
cumulative = cumsum(signal .* dt)
```

**Rectangular Rule:**
- Uses time differences: `dt = diff(times)`
- Approximates: `∫ f(t) dt ≈ Σᵢ f(tᵢ) × Δtᵢ`

---

### **11.2 Numerical Stability**

**Division by Zero Prevention:**
```julia
signal_ratio = left_signal ./ (right_signal .+ Float32(1e-10))
```

**Why**: Prevents `Inf` or `NaN` when `right_signal ≈ 0`

**Epsilon Value**: `1e-10` (negligible compared to signal values)

---

### **11.3 Data Flattening**

**Concatenation:**
```julia
all_signals = hcat(signals...)  # Horizontal concatenation
all_times = vcat([tspan for tspan in tspans]...)  # Vertical concatenation
```

**Result**: Single continuous time series from all actions

---

## 📋 **12. CODE LOCATIONS**

| Component | File | Lines |
|-----------|------|-------|
| **Signal calculation** | `scripts/willis.jl` | `351-359` |
| **Focal mask creation** | `scripts/willis.jl` | `269-272` |
| **Plot generation** | `scripts/willis_analysis_plot.jl` | `20-212` |
| **Signal comparison** | `scripts/willis_analysis_plot.jl` | `80-99` |
| **Asymmetric metric** | `scripts/willis_analysis_plot.jl` | `101-129` |
| **Cumulative signal** | `scripts/willis_analysis_plot.jl` | `131-158` |
| **Signal ratio** | `scripts/willis_analysis_plot.jl` | `160-181` |

---

## 🎯 **13. QUICK REFERENCE**

### **Plot 1: Signal Comparison**
- **Data**: `left_signal`, `right_signal`, `total_signal`
- **X-axis**: `all_times`
- **Y-axis**: Signal values

### **Plot 2: Asymmetric Metric**
- **Data**: `asymmetric_metric = left_signal - right_signal`
- **X-axis**: `all_times`
- **Y-axis**: Signal difference

### **Plot 3: Cumulative Signal**
- **Data**: `cumulative_left = cumsum(left_signal × dt)`
- **X-axis**: `all_times`
- **Y-axis**: Cumulative energy

### **Plot 4: Signal Ratio**
- **Data**: `signal_ratio = left_signal / (right_signal + ε)`
- **X-axis**: `all_times`
- **Y-axis**: Ratio (dimensionless)

---

**End of Plot Calculations Explained**
