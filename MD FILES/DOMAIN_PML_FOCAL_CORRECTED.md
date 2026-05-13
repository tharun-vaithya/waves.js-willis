# Domain, PML, and Focal Regions - CORRECTED Analysis

## Domain Configuration

**From `src/dims.jl`:**
```julia
function TwoDim(grid_size::Float32, n::Int)
    return TwoDim(
        collect(range(-grid_size, grid_size, n)),
        collect(range(-grid_size, grid_size, n)))
end
```

**From `scripts/data.jl`:**
```julia
grid_size = 20.0f0
dim = TwoDim(grid_size, elements)
```

**Result**: Domain spans from **-20.0 m to +20.0 m** in both directions!
- **Total domain width**: `40.0` m (not 20.0 m!)
- **Domain range**: `[-20.0, +20.0]` m

---

## PML Layer Configuration

**PML Parameters:**
- **PML width**: `5.0` m
- **PML scale**: `10000.0` s⁻¹

**From `src/pml.jl`:**
```julia
function build_pml(dim::TwoDim, width::Float32, scale::Float32)
    x = abs.(dim.x)                    # Absolute x-positions [0, 20]
    pml_start = x[1] - width          # PML start: 20.0 - 5.0 = 15.0
    pml_region = x .> pml_start      # PML region: |x| > 15.0
    ...
end
```

**PML Boundaries:**
- **PML starts at**: `|x| = 15.0` m
- **PML ends at**: `|x| = 20.0` m (domain boundary)
- **PML width**: `20.0 - 15.0 = 5.0` m ✓ (correct!)

**Visual representation:**
```
Domain:  [-20.0]  [-15.0]  [-10.0]  [0.0]  [+10.0]  [+15.0]  [+20.0]
         |        |        |        |      |        |        |
         |← PML → |        |        |      |        |← PML → |
         |  5m    |        |        |      |        |  5m    |
         |        |        |        |      |        |        |
         Boundary          |        |      |        Boundary
                          |        |      |        
                    Focal |        | Focal
                    Region|        |Region
```

---

## Focal Region Positions

**Focal Region Locations:**
- **Left focal region**: Centered at `x = +10.0` m, `y = 0.0` m
- **Right focal region**: Centered at `x = -10.0` m, `y = 0.0` m
- **Gaussian width**: `σx = σy = 1.0` m

**Focal region extent** (Gaussian with `σ = 1.0` m):
- **Left focal**: `[9.0, 11.0]` m (centered at 10.0 m)
- **Right focal**: `[-11.0, -9.0]` m (centered at -10.0 m)

---

## Are Focal Regions Within PML?

### Analysis:

**Focal region centers**: `x = ±10.0` m
- `|x| = 10.0` m

**PML region**: `|x| > 15.0` m
- PML starts at `|x| = 15.0` m
- PML ends at `|x| = 20.0` m

**Comparison:**
- Focal regions: `|x| = 10.0` m
- PML starts: `|x| = 15.0` m
- **10.0 < 15.0** ✓

**Answer**: **NO, focal regions are NOT within the PML layer!**

**Distance from PML:**
- Focal regions are **5.0 m away** from PML start (`15.0 - 10.0 = 5.0` m)
- Focal regions are **well inside the interior domain** (no PML damping)

---

## PML Damping at Focal Regions

**PML damping coefficient:**
- **At `|x| = 10.0` m**: `σ = 0` (no PML damping - focal regions are outside PML!)
- **At `|x| = 15.0` m**: `σ = 0` (PML starts, no damping yet)
- **At `|x| = 17.5` m**: `σ = ((17.5-15.0)/5.0)³ × 10000 ≈ 12,500` s⁻¹
- **At `|x| = 20.0` m**: `σ = ((20.0-15.0)/5.0)³ × 10000 = 80,000` s⁻¹ (maximum)

**Focal regions experience ZERO PML damping!**

---

## Impact on Results

### **PML will NOT affect focal region measurements!**

**Why:**
1. ✅ **Focal regions are 5.0 m away from PML** (`|x| = 10.0` vs `|x| = 15.0`)
2. ✅ **No PML damping** at focal region locations (`σ = 0`)
3. ✅ **Clean wave propagation** to focal regions
4. ✅ **Accurate signal measurements** (no PML interference)

**This is GOOD!** The focal regions are positioned correctly, away from PML damping.

---

## Summary

### Domain:
- **Range**: `[-20.0, +20.0]` m (total width: 40.0 m)
- **Half-size**: `grid_size = 20.0` m

### PML:
- **Region**: `|x| > 15.0` m (outer 5.0 m on each side)
- **Starts at**: `|x| = 15.0` m
- **Ends at**: `|x| = 20.0` m (domain boundary)

### Focal Regions:
- **Positions**: `x = ±10.0` m
- **Distance from PML**: `5.0` m (well inside interior domain)
- **PML damping**: `σ = 0` (no damping!)

### Conclusion:
**✅ Focal regions are NOT in PML - they are safely away from PML damping!**

**Your results should be accurate and not affected by PML!** 🎯
