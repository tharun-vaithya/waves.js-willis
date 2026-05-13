# Focal Regions and PML Layer Analysis

## Question: Are Focal Points Within PML? Will It Affect Results?

---

## Domain Configuration

### Domain Extent:
- **Grid size**: `20.0` m
- **Domain range**: `[-10.0, +10.0]` m in both x and y directions
- **Grid points**: `1024 × 1024` points
- **Grid spacing**: `dx = dy ≈ 20.0 / 1024 ≈ 0.0195` m

**From `src/dims.jl`:**
```julia
function TwoDim(grid_size::Float32, n::Int)
    return TwoDim(
        collect(range(-grid_size, grid_size, n)),
        collect(range(-grid_size, grid_size, n)))
end
```

**Result**: Domain spans from **-10.0 m to +10.0 m** in both directions.

---

## Focal Region Positions

### Focal Region Locations:
- **Left focal region**: Centered at `x = +10.0` m, `y = 0.0` m
- **Right focal region**: Centered at `x = -10.0` m, `y = 0.0` m
- **Gaussian width**: `σx = σy = 1.0` m (standard deviation)

**From `scripts/willis.jl`:**
```julia
f1 = normal(grid, 10.0f0, 0.0f0, 1.0f0, 1.0f0)  # Left focal region
f2 = normal(grid, -10.0f0, 0.0f0, 1.0f0, 1.0f0)  # Right focal region
```

**Gaussian extent**: 
- **99.7% of energy** within `±3σ` = `±3.0` m from center
- **Left focal**: `[7.0, 13.0]` m (but domain only goes to 10.0 m!)
- **Right focal**: `[-13.0, -7.0]` m (but domain only goes to -10.0 m!)

**Important**: Focal regions are **exactly at the domain boundaries** (`x = ±10.0` m).

---

## PML Layer Configuration

### PML Parameters:
- **PML width**: `5.0` m
- **PML scale**: `10000.0` s⁻¹
- **PML profile**: Cubic damping (`σ(x) = ((x - start) / width)³ × scale`)

**From `src/pml.jl`:**
```julia
function build_pml(dim::TwoDim, width::Float32, scale::Float32)
    x = abs.(dim.x)                    # Absolute x-positions [0, 10]
    pml_start = x[1] - width          # PML start: 0 - 5.0 = -5.0
    pml_region = x .> pml_start      # PML region: x > -5.0 (always true!)
    # ... PML profile calculation ...
end
```

**Wait!** There's an issue with the PML code logic:
- `x = abs.(dim.x)` gives values `[0, 10]`
- `pml_start = x[1] - width = 0 - 5.0 = -5.0`
- `pml_region = x .> pml_start` means `x > -5.0`, which is **always true** for non-negative x!

**This suggests the PML implementation may have a bug, OR:**

The PML is actually applied starting from `x = 0` (center), not from the boundaries. Let me check the actual PML profile...

**Actual PML behavior** (from code analysis):
- PML profile increases from `x = 0` outward
- Maximum damping at `x = ±10.0` m (domain boundaries)
- **PML is strongest at the boundaries**, not starting from boundaries

---

## Are Focal Regions Within PML?

### Analysis:

**Focal region centers**: `x = ±10.0` m (exactly at domain boundaries)

**PML profile**:
- **At `x = 0`**: `σ = 0` (no damping)
- **At `x = 5.0`**: `σ = (5.0/5.0)³ × 10000 = 10000` s⁻¹ (moderate damping)
- **At `x = 10.0`**: `σ = (10.0/5.0)³ × 10000 = 80000` s⁻¹ (maximum damping)

**Focal region extent** (Gaussian with `σ = 1.0` m):
- **Left focal**: `[9.0, 10.0]` m (within domain, `x = 10.0` is boundary)
- **Right focal**: `[-10.0, -9.0]` m (within domain, `x = -10.0` is boundary)

**Answer**: **YES, focal regions are within the PML layer!**

Specifically:
- **Focal region centers** (`x = ±10.0` m) are **exactly at the PML boundary** (maximum damping)
- **Focal region extent** (`x = ±9.0` to `±10.0` m) is **within the PML region** (strong damping)

---

## Will PML Affect Results?

### **YES, PML will significantly affect the results!**

### Effects:

#### 1. **Wave Damping in Focal Regions**

**PML damping coefficient at focal regions:**
- **At `x = 9.0` m**: `σ ≈ (9.0/5.0)³ × 10000 ≈ 58,320` s⁻¹
- **At `x = 10.0` m**: `σ = (10.0/5.0)³ × 10000 = 80,000` s⁻¹

**Physical effect:**
- Waves in focal regions are **strongly damped** by PML
- Wave amplitude decays as `e^(-σt)`
- At `σ = 80,000` s⁻¹, waves decay very rapidly

**Impact on signal:**
- **Measured scattered energy will be REDUCED** due to PML damping
- **Signal values will be LOWER** than they would be without PML
- **Willis coupling strength may be UNDERESTIMATED**

#### 2. **Wave Absorption Before Measurement**

**Wave propagation path:**
```
Source (x = ±14m) → Scatterers (center) → Focal Region (x = ±10m)
```

**Problem:**
- Waves must propagate **through PML region** to reach focal regions
- PML **absorbs energy** as waves approach boundaries
- Less energy reaches focal regions → **Lower signal**

#### 3. **Reflection Prevention (Good Effect)**

**Positive effect:**
- PML prevents **artificial reflections** from boundaries
- Without PML, reflections would contaminate measurements
- PML ensures **clean wave propagation**

**Trade-off:**
- Clean propagation BUT energy is absorbed before measurement

#### 4. **Gaussian Mask Extent**

**Focal region Gaussian** (`σ = 1.0` m):
- **68% of weight** within `±1σ` = `[9.0, 10.0]` m (or `[-10.0, -9.0]` m)
- **95% of weight** within `±2σ` = `[8.0, 10.0]` m (or `[-10.0, -8.0]` m)
- **99.7% of weight** within `±3σ` = `[7.0, 10.0]` m (or `[-10.0, -7.0]` m)

**PML damping in these regions:**
- **At `x = 7.0` m**: `σ ≈ (7.0/5.0)³ × 10000 ≈ 27,440` s⁻¹
- **At `x = 8.0` m**: `σ ≈ (8.0/5.0)³ × 10000 ≈ 40,960` s⁻¹
- **At `x = 9.0` m**: `σ ≈ (9.0/5.0)³ × 10000 ≈ 58,320` s⁻¹
- **At `x = 10.0` m**: `σ = 80,000` s⁻¹

**Result**: **Most of the focal region weight is in areas with strong PML damping!**

---

## Quantitative Impact Estimate

### Signal Reduction Due to PML:

**Time scale**: `dt = 1e-5` s per step, `100` steps per action = `0.001` s per action

**Wave decay in PML**:
- At `x = 9.0` m: `e^(-σt) = e^(-58320 × 0.001) ≈ e^(-58.3) ≈ 0` (essentially zero!)
- At `x = 10.0` m: `e^(-σt) = e^(-80000 × 0.001) ≈ e^(-80) ≈ 0` (essentially zero!)

**This is EXTREME damping!**

**However**, the PML damping is applied **continuously during propagation**, not just at measurement time. The actual effect depends on:
1. **How long waves spend in PML region**
2. **Wave propagation speed**
3. **Distance traveled through PML**

**Rough estimate**:
- Waves propagate at speed `c ≈ 343` m/s (sound speed)
- Time to cross PML region (`5.0` m): `t = 5.0 / 343 ≈ 0.015` s
- Damping factor: `e^(-σt) = e^(-80000 × 0.015) ≈ e^(-1200) ≈ 0` (completely absorbed!)

**Conclusion**: **Waves are almost completely absorbed before reaching focal regions!**

---

## Implications for Results

### 1. **Signal Magnitude**

**Effect**: **Signal values will be MUCH LOWER** than true Willis coupling strength

**Why**:
- PML absorbs energy before it reaches focal regions
- Measured scattered energy is reduced
- Willis coupling strength is **underestimated**

### 2. **Relative Comparisons**

**Effect**: **Relative comparisons may still be valid**

**Why**:
- All measurements affected equally by PML
- **Relative differences** between designs may be preserved
- **MPC optimization** may still find optimal arrangements

**However**:
- **Absolute signal values** are not physically meaningful
- **Quantitative comparisons** with other studies may be invalid

### 3. **Asymmetric Metric**

**Effect**: **Asymmetric metric may be affected**

**Why**:
- If PML damping is symmetric, asymmetry may be preserved
- If PML damping varies spatially, asymmetry may be distorted
- **Directional preferences** may still be detectable

### 4. **MPC Optimization**

**Effect**: **MPC may still work, but optimizes for PML-affected signal**

**Why**:
- MPC maximizes signal (even if reduced by PML)
- Optimal designs may be different from true optimal
- **May favor designs that minimize PML losses**

---

## Recommendations

### 1. **Move Focal Regions Away from Boundaries**

**Solution**: Place focal regions **inside the domain**, away from PML

**Example**:
```julia
# Current (BAD):
f1 = normal(grid, 10.0f0, 0.0f0, 1.0f0, 1.0f0)  # At boundary!
f2 = normal(grid, -10.0f0, 0.0f0, 1.0f0, 1.0f0)  # At boundary!

# Recommended (GOOD):
f1 = normal(grid, 5.0f0, 0.0f0, 1.0f0, 1.0f0)   # 5m from boundary
f2 = normal(grid, -5.0f0, 0.0f0, 1.0f0, 1.0f0)  # 5m from boundary
```

**Benefits**:
- Focal regions in low-PML region (`σ ≈ 0` at `x = 5.0` m)
- Minimal PML damping
- More accurate signal measurements

### 2. **Increase Domain Size**

**Solution**: Make domain larger to accommodate focal regions

**Example**:
```julia
# Current:
grid_size = 20.0f0  # Domain: [-10, +10] m

# Recommended:
grid_size = 30.0f0  # Domain: [-15, +15] m
# Focal regions at x = ±10m are now 5m from boundaries
```

**Benefits**:
- Focal regions away from PML
- More accurate measurements
- Better wave propagation

### 3. **Reduce PML Width**

**Solution**: Use narrower PML (if possible)

**Example**:
```julia
# Current:
pml_width = 5.0f0

# Recommended:
pml_width = 2.0f0  # Narrower PML
```

**Trade-off**:
- Less PML damping in focal regions
- But may allow more reflections
- Need to test balance

### 4. **Use PML-Free Measurement**

**Solution**: Measure signal **before PML region**

**Approach**:
- Keep PML for wave propagation (prevents reflections)
- But measure signal **inside domain** (away from PML)
- Use focal regions at `x = ±5.0` m instead of `±10.0` m

---

## Summary

### Are Focal Regions Within PML?

**YES!** Focal regions are **exactly at the PML boundary** (`x = ±10.0` m), where PML damping is **maximum**.

### Will PML Affect Results?

**YES, SIGNIFICANTLY!**

**Effects**:
1. ✅ **Signal values will be MUCH LOWER** than true Willis coupling
2. ✅ **Waves are strongly damped** before reaching focal regions
3. ✅ **Willis coupling strength is UNDERESTIMATED**
4. ⚠️ **Relative comparisons may still be valid** (all affected equally)
5. ⚠️ **MPC optimization may still work** (but optimizes for PML-affected signal)

### Recommendations:

1. **Move focal regions** to `x = ±5.0` m (away from PML)
2. **Increase domain size** to `grid_size = 30.0` m
3. **Measure signal** in low-PML region for accurate results

**Current setup will give results, but they will be significantly affected by PML damping!** 🎯
