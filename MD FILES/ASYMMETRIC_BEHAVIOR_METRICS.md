# Maximum Asymmetric Behavior: Metrics and Plots

## Quick Answer

**To show maximum asymmetric behavior, use:**

1. **Primary Metric**: `asymmetric_metric = left_signal - right_signal`
2. **Best Plot**: `willis_asymmetric_metric.png` 
3. **Secondary Metric**: `signal_ratio = left_signal / right_signal`
4. **Secondary Plot**: `willis_signal_ratio.png`

---

## 1. Asymmetric Metric (Primary)

### Formula:
```julia
asymmetric_metric = left_signal - right_signal
```

### What It Shows:
- **Positive values**: Left focal region receives MORE energy than right
- **Negative values**: Right focal region receives MORE energy than left
- **Zero**: Perfect symmetry (equal energy in both regions)
- **Magnitude**: How much asymmetry (larger = more asymmetric)

### Plot: `willis_asymmetric_metric.png`

**This is THE plot for asymmetric behavior!**

### How to Read It:

#### Maximum Asymmetric Behavior:
- **Maximum positive value** = Maximum left-favored asymmetry
- **Maximum negative value** = Maximum right-favored asymmetry
- **Large magnitude** (far from zero) = Strong asymmetry
- **Small magnitude** (near zero) = Weak asymmetry

#### Example Interpretation:
```
asymmetric_metric = +0.5  → Left gets 0.5 more than right (left-favored)
asymmetric_metric = -0.3  → Right gets 0.3 more than left (right-favored)
asymmetric_metric = 0.0   → Perfect symmetry
asymmetric_metric = +1.2  → Strong left-favored asymmetry
```

### Statistics Shown:
- **Mean**: Average asymmetry over time
  - Positive mean = Generally left-favored
  - Negative mean = Generally right-favored
  - Mean ≈ 0 = Generally symmetric
- **Std**: Variability of asymmetry
  - Large std = Asymmetry changes a lot over time
  - Small std = Stable asymmetry

---

## 2. Signal Ratio (Secondary)

### Formula:
```julia
signal_ratio = left_signal / right_signal
```

### What It Shows:
- **Ratio = 1.0**: Perfect symmetry (left = right)
- **Ratio > 1.0**: Left-favored (e.g., ratio = 2 means left gets 2× more)
- **Ratio < 1.0**: Right-favored (e.g., ratio = 0.5 means right gets 2× more)
- **Ratio → ∞**: Extreme left-favored (right ≈ 0)
- **Ratio → 0**: Extreme right-favored (left ≈ 0)

### Plot: `willis_signal_ratio.png`

### How to Read It:

#### Maximum Asymmetric Behavior:
- **Maximum ratio** = Maximum left-favored asymmetry
- **Minimum ratio** = Maximum right-favored asymmetry
- **Ratio far from 1.0** = Strong asymmetry
- **Ratio near 1.0** = Weak asymmetry

#### Example Interpretation:
```
ratio = 2.0   → Left gets 2× more than right (left-favored)
ratio = 0.5   → Right gets 2× more than left (right-favored)
ratio = 1.0   → Perfect symmetry
ratio = 5.0   → Strong left-favored (left gets 5× more)
ratio = 0.2   → Strong right-favored (right gets 5× more)
```

---

## Comparison: Which Metric is Better?

### Asymmetric Metric (`left - right`):

**Advantages:**
- ✅ **Direct measure** of asymmetry
- ✅ **Zero = symmetry** (easy to interpret)
- ✅ **Units**: Same as signal (energy)
- ✅ **Shows magnitude** directly
- ✅ **Best for**: Finding maximum asymmetry

**Disadvantages:**
- ⚠️ Depends on absolute signal values
- ⚠️ Harder to compare across different signal magnitudes

### Signal Ratio (`left / right`):

**Advantages:**
- ✅ **Relative measure** (ratio, dimensionless)
- ✅ **1.0 = symmetry** (easy to interpret)
- ✅ **Shows relative strength** (2×, 3×, etc.)
- ✅ **Better for**: Comparing relative asymmetry

**Disadvantages:**
- ⚠️ Can be misleading if one signal is very small
- ⚠️ Less intuitive for absolute differences

---

## Which Plot Reveals Maximum Asymmetric Behavior?

### 🏆 **PRIMARY: `willis_asymmetric_metric.png`**

**This is THE plot for maximum asymmetric behavior!**

**Why:**
- ✅ Shows **direct asymmetry** (left - right)
- ✅ **Zero line** clearly marks symmetry
- ✅ **Maximum/minimum values** show extreme asymmetry
- ✅ **Statistics** (mean, std) quantify asymmetry
- ✅ **Easiest to interpret**

**What to Look For:**
- **Peaks** (positive) = Maximum left-favored asymmetry
- **Valleys** (negative) = Maximum right-favored asymmetry
- **Distance from zero** = Strength of asymmetry
- **Mean** = Overall directional preference
- **Std** = Stability of asymmetry

### 🥈 **SECONDARY: `willis_signal_ratio.png`**

**Useful for relative asymmetry**

**Why:**
- ✅ Shows **relative strength** (2×, 3×, etc.)
- ✅ **1.0 line** marks symmetry
- ✅ Good for **comparing** different scenarios

**What to Look For:**
- **Ratio >> 1** = Strong left-favored
- **Ratio << 1** = Strong right-favored
- **Ratio ≈ 1** = Symmetric

---

## How to Find Maximum Asymmetric Behavior

### Method 1: From Asymmetric Metric Plot

1. **Look for maximum absolute value**
   - Maximum positive = Maximum left-favored
   - Maximum negative = Maximum right-favored

2. **Check statistics**
   - Mean: Overall preference
   - Std: Variability
   - Max/Min: Extreme values

3. **Identify time points**
   - When does maximum occur?
   - Is it stable or transient?

### Method 2: From Signal Ratio Plot

1. **Look for extreme ratios**
   - Maximum ratio = Maximum left-favored
   - Minimum ratio = Maximum right-favored

2. **Distance from 1.0**
   - Further from 1.0 = More asymmetric

### Method 3: From Signal Comparison Plot

1. **Compare left vs right lines**
   - Large gap = Asymmetric
   - Small gap = Symmetric

2. **Visual inspection**
   - Which line is higher?
   - How much difference?

---

## Example: Finding Maximum Asymmetry

### Scenario 1: Maximum Left-Favored Asymmetry

**Asymmetric Metric Plot:**
```
Maximum value: +1.5
Mean: +0.8
→ Strong left-favored asymmetry
```

**Signal Ratio Plot:**
```
Maximum ratio: 3.0
→ Left gets 3× more than right
```

**Interpretation:**
- Maximum asymmetry occurs when left gets 1.5 more than right
- Left receives 3× more energy than right at peak
- Generally left-favored (mean = +0.8)

### Scenario 2: Maximum Right-Favored Asymmetry

**Asymmetric Metric Plot:**
```
Minimum value: -0.9
Mean: -0.4
→ Right-favored asymmetry
```

**Signal Ratio Plot:**
```
Minimum ratio: 0.3
→ Right gets ~3× more than left
```

**Interpretation:**
- Maximum asymmetry occurs when right gets 0.9 more than left
- Right receives ~3× more energy than left at peak
- Generally right-favored (mean = -0.4)

### Scenario 3: Symmetric (No Asymmetry)

**Asymmetric Metric Plot:**
```
Maximum: +0.1
Minimum: -0.1
Mean: 0.0
→ Symmetric (no asymmetry)
```

**Signal Ratio Plot:**
```
Ratio: ~1.0 (fluctuates around 1.0)
→ Equal energy in both regions
```

---

## Summary Table

| Metric | Formula | Symmetry Value | Maximum Asymmetry | Best Plot |
|--------|---------|----------------|------------------|-----------|
| **Asymmetric Metric** | `left - right` | 0 | Large |±| value | `willis_asymmetric_metric.png` ✅ |
| **Signal Ratio** | `left / right` | 1.0 | Far from 1.0 | `willis_signal_ratio.png` |
| **Signal Comparison** | Visual comparison | Lines overlap | Large gap | `willis_signal_comparison.png` |

---

## Key Takeaways

### To Show Maximum Asymmetric Behavior:

1. **Primary Metric**: `asymmetric_metric = left_signal - right_signal`
2. **Primary Plot**: `willis_asymmetric_metric.png` ✅ **USE THIS!**
3. **Look for**: Maximum absolute value (positive or negative)
4. **Check**: Mean, std, max, min statistics

### What Maximum Asymmetry Means:

- **Maximum positive** = Maximum left-favored asymmetry
- **Maximum negative** = Maximum right-favored asymmetry
- **Large magnitude** = Strong asymmetry
- **Small magnitude** = Weak asymmetry

### The Best Plot:

**`willis_asymmetric_metric.png`** is THE plot for asymmetric behavior because:
- ✅ Direct measure of asymmetry
- ✅ Zero = symmetry (clear reference)
- ✅ Shows maximum/minimum values
- ✅ Includes statistics
- ✅ Easiest to interpret

---

## Quick Reference

**Question**: "What's the maximum asymmetric behavior?"

**Answer**: 
1. Look at `willis_asymmetric_metric.png`
2. Find the **maximum absolute value** (positive or negative)
3. Check the **statistics** (mean, std, max, min)
4. Identify **when** it occurs (time point)

**Example**:
- Maximum = +1.2 → Maximum left-favored asymmetry
- Maximum = -0.8 → Maximum right-favored asymmetry
- Mean = +0.5 → Generally left-favored
- Std = 0.3 → Moderate variability

🎯 **The asymmetric metric plot is your go-to for maximum asymmetric behavior!**
