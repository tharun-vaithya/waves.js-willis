# Willis Analytics: Detailed Explanation

## Overview

The Willis analytics script (`willis_analysis_plot.jl`) measures and visualizes the **Willis coupling effect** - a wave interaction phenomenon where two waves interact through scatterers, creating enhanced scattering in specific focal regions. This document explains what each metric measures and why it's important.

---

## 1. The Willis Coupling Signal (Fundamental Measurement)

### What is it?
The **Willis coupling signal** measures the **scattered energy** in two focal regions when two plane waves interact through scatterers.

### How is it computed?
From `willis.jl` lines 351-359:

```julia
u_inc = u[:, :, [1, 13], :]  # Incident fields (waves without scatterers)
u_tot = u[:, :, [7, 19], :]  # Total fields (waves with scatterers)
u_sc = (u_tot .- u_inc) .^ 2  # Scattered energy (squared difference)

# Weight by focal regions and integrate over space
signal = ∫∫ (u_sc × focal_mask) dx dy
```

### Physical Meaning:
- **Incident waves (`u_inc`)**: The two plane waves propagating from left (x=-14m) and right (x=+14m) **without** any scatterers
- **Total waves (`u_tot`)**: The same waves **with** scatterers present, including all interactions
- **Scattered energy (`u_sc`)**: The difference squared = energy that was redirected/scattered by the scatterers
- **Focal regions**: Gaussian masks at x=±10m where we measure the coupling effect
- **Signal**: The integrated scattered energy within each focal region

### Why it matters:
- **Higher signal** = stronger wave coupling = scatterers are effectively redirecting energy to focal regions
- **MPC objective**: Maximize this signal by finding optimal scatterer positions

---

## 2. Plot 1: Signal Comparison (Left vs Right vs Total)

**File**: `willis_signal_comparison.png`

### What it shows:
- **Blue line**: Left focal region signal (x=+10m) over time
- **Red line**: Right focal region signal (x=-10m) over time  
- **Green dashed line**: Total signal (left + right) over time

### What to look for:
- **Magnitude**: Higher values = stronger coupling effect
- **Temporal evolution**: How the signal changes as scatterers move/arrange
- **Balance**: Are left and right signals similar (symmetric) or different (asymmetric)?

### Interpretation:
- If **total signal increases over time**: MPC is successfully optimizing scatterer positions
- If **left ≈ right**: Symmetric coupling (both focal regions receive similar energy)
- If **left ≠ right**: Asymmetric coupling (one focal region dominates)

---

## 3. Plot 2: Asymmetric Metric

**File**: `willis_asymmetric_metric.png`

### What it measures:
```
asymmetric_metric = left_signal - right_signal
```

### Physical Meaning:
- **Positive values**: Left focal region has MORE scattered energy than right
- **Negative values**: Right focal region has MORE scattered energy than left
- **Zero**: Perfect symmetry (both regions receive equal energy)

### Why it matters:
- **Willis coupling can be asymmetric**: The scatterer arrangement may favor one direction
- **Directional control**: Understanding asymmetry helps design directional wave devices
- **Optimization insight**: If MPC finds asymmetric solutions, it may indicate optimal but non-symmetric arrangements

### Statistics shown:
- **Mean**: Average asymmetry (positive = left-favored, negative = right-favored)
- **Std**: Variability of asymmetry over time
- **Max/Min**: Extreme asymmetry values

### Interpretation:
- **Mean ≈ 0**: Symmetric coupling (balanced)
- **Mean > 0**: Left-favored coupling
- **Mean < 0**: Right-favored coupling
- **Large std**: Asymmetry varies significantly over time (scatterers moving/changing)

---

## 4. Plot 3: Cumulative Signal

**File**: `willis_cumulative_signal.png`

### What it measures:
```
cumulative_signal(t) = ∫₀ᵗ signal(τ) dτ
```

The **time-integrated** scattered energy (total energy accumulated up to time t).

### Physical Meaning:
- **Cumulative energy**: Total scattered energy delivered to each focal region over the entire simulation
- **Slope**: Rate of energy accumulation (steeper = faster coupling)
- **Final value**: Total energy delivered by end of simulation

### Why it matters:
- **Performance metric**: Higher cumulative signal = better overall coupling performance
- **Efficiency**: Steeper slope = faster energy transfer to focal regions
- **Comparison**: Compare total energy delivered vs. peak instantaneous signal

### Interpretation:
- **Steep initial slope**: Fast coupling (scatterers quickly arrange optimally)
- **Plateau**: Coupling stabilizes (optimal arrangement reached)
- **Left vs Right**: Which focal region receives more total energy over time

---

## 5. Plot 4: Signal Ratio

**File**: `willis_signal_ratio.png`

### What it measures:
```
signal_ratio = left_signal / right_signal
```

### Physical Meaning:
- **Ratio = 1.0**: Perfect symmetry (left = right)
- **Ratio > 1.0**: Left focal region receives MORE energy (e.g., ratio=2 means left gets 2× more)
- **Ratio < 1.0**: Right focal region receives MORE energy (e.g., ratio=0.5 means right gets 2× more)

### Why it matters:
- **Relative performance**: Shows which focal region dominates, regardless of absolute signal magnitude
- **Directional preference**: Ratio > 1 = left-favored, ratio < 1 = right-favored
- **Stability**: Constant ratio = stable directional preference; varying ratio = changing preference

### Interpretation:
- **Ratio ≈ 1**: Balanced coupling
- **Ratio >> 1**: Strong left preference
- **Ratio << 1**: Strong right preference
- **Varying ratio**: Directional preference changes over time

---

## 6. Summary Statistics

The script prints comprehensive statistics:

### Signal Statistics:
- **Mean**: Average signal value over time
- **Max**: Peak signal value (maximum coupling strength)
- **Sum**: Total signal over entire simulation

### Asymmetric Metric Statistics:
- **Mean**: Average asymmetry (positive = left-favored)
- **Std**: Variability of asymmetry
- **Max/Min**: Extreme asymmetry values

### What to look for:
- **High total signal sum**: Good overall performance
- **High max signal**: Strong peak coupling achieved
- **Low std of asymmetry**: Stable directional preference
- **Mean asymmetry ≈ 0**: Balanced coupling

---

## Physical Setup Context

### Wave Sources:
- **Left source**: Plane wave at x = -14m, propagating **rightward** (→)
- **Right source**: Plane wave at x = +14m, propagating **leftward** (←)

### Scatterers:
- Located in circular region (radius = 8m) in the middle
- Can move/adjust positions to optimize coupling
- **MPC goal**: Find optimal positions to maximize Willis signal

### Focal Regions:
- **Left focal region**: Gaussian mask centered at x = +10m
- **Right focal region**: Gaussian mask centered at x = -10m
- These are where we measure the coupling effect

### The Willis Effect:
When scatterers are optimally arranged:
1. Waves from both sources interact through scatterers
2. Scattered waves constructively interfere
3. Enhanced energy appears in focal regions (±10m)
4. This is the **Willis coupling signal** we measure

---

## Key Takeaways

1. **Willis Signal**: Measures scattered energy in focal regions (what we maximize)
2. **Asymmetric Metric**: Measures directional preference (left vs right)
3. **Cumulative Signal**: Total energy delivered over time (performance metric)
4. **Signal Ratio**: Relative performance between focal regions (directional balance)

### For MPC Optimization:
- **Maximize**: Total signal (left + right)
- **Monitor**: Asymmetric metric (understand directional effects)
- **Track**: Cumulative signal (overall performance)
- **Analyze**: Signal ratio (symmetry vs asymmetry)

---

## Example Interpretation

If you see:
- **High total signal**: ✅ Good coupling achieved
- **Asymmetric metric mean = +0.5**: Left focal region receives more energy
- **Signal ratio ≈ 2.0**: Left gets 2× more energy than right
- **Cumulative signal increasing**: MPC is successfully optimizing

This means: **MPC found an optimal scatterer arrangement that creates strong Willis coupling, but with a preference for the left focal region.**
