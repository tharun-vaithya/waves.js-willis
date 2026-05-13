# PML Boundaries - Corrected Analysis

## Domain Configuration

- **Domain**: `[-10.0, +10.0]` m (total width: 20.0 m)
- **PML width**: `5.0` m
- **Focal regions**: `x = ±10.0` m

---

## PML Code Analysis

**From `src/pml.jl` (lines 21-28):**
```julia
function build_pml(dim::TwoDim, width::Float32, scale::Float32)
    x = abs.(dim.x)                    # Absolute x-positions
    pml_start = x[1] - width          # PML start position
    pml_region = x .> pml_start      # PML region: |x| > pml_start
    ...
end
```

**What this means:**
- `dim.x` goes from `-10.0` to `+10.0` m
- `abs.(dim.x)` gives `[10.0, 9.99, ..., 0.0, ..., 9.99, 10.0]`
- `x[1]` = `10.0` (first element, absolute value of -10.0)
- `pml_start = x[1] - width = 10.0 - 5.0 = 5.0`
- `pml_region = x .> pml_start` means `|x| > 5.0`

---

## PML Boundaries

**PML region**: Where `|x| > 5.0` m

This means:
- **PML starts at**: `|x| = 5.0` m
- **PML ends at**: `|x| = 10.0` m (domain boundary)
- **PML width**: `10.0 - 5.0 = 5.0` m ✓ (correct!)

**Visual representation:**
```
Domain:  [-10.0]  [-5.0]  [0.0]  [+5.0]  [+10.0]
         |        |       |      |       |
         |← PML → |       |← PML →|
         |  5m    |       |  5m   |
         |        |       |       |
         Boundary Interior Interior Boundary
```

---

## Focal Regions vs PML

**Focal regions**: `x = ±10.0` m (exactly at domain boundaries)

**PML region**: `|x| > 5.0` m, which includes:
- `5.0 < |x| ≤ 10.0` m

**Answer**: **YES, focal regions ARE within PML!**

- Focal regions at `x = ±10.0` m are **exactly at the PML boundary** (maximum damping)
- The entire focal region Gaussian (`σ = 1.0` m) extends from `x = 9.0` to `x = 10.0` m, which is **fully within the PML region**

---

## PML Damping Profile

**PML damping coefficient**:
- At `|x| = 5.0` m: `σ = 0` (PML starts, no damping)
- At `|x| = 7.5` m: `σ = ((7.5-5.0)/5.0)³ × 10000 ≈ 12,500` s⁻¹
- At `|x| = 9.0` m: `σ = ((9.0-5.0)/5.0)³ × 10000 ≈ 51,200` s⁻¹
- At `|x| = 10.0` m: `σ = ((10.0-5.0)/5.0)³ × 10000 = 80,000` s⁻¹ (maximum)

**Focal region extent**:
- Center: `x = ±10.0` m (σ = 80,000 s⁻¹ - maximum damping!)
- `±1σ`: `x = 9.0` to `10.0` m (σ ≈ 51,200 to 80,000 s⁻¹ - very strong damping)
- `±2σ`: `x = 8.0` to `10.0` m (σ ≈ 21,600 to 80,000 s⁻¹ - strong damping)

---

## Conclusion

**You're correct!**
- Domain: `[-10, +10]` m (20 m total)
- PML width: `5.0` m
- PML region: `|x| > 5.0` m, so PML spans from `|x| = 5.0` to `|x| = 10.0` m
- **PML does NOT extend to 15 m** - it ends at the domain boundary (`±10.0` m)

**Focal regions ARE within PML:**
- Focal regions at `x = ±10.0` m are **exactly at the PML boundary** (maximum damping)
- This will significantly affect the results!

---

## Impact

**PML damping at focal regions:**
- **Very strong damping** (σ = 51,200 to 80,000 s⁻¹)
- **Waves are heavily absorbed** before/during measurement
- **Signal values will be MUCH LOWER** than true Willis coupling

**Recommendation**: Move focal regions away from boundaries (e.g., to `x = ±5.0` m) to avoid PML damping!
