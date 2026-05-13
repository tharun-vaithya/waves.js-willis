# Complete Scatterer & Medium Properties Reference

**Comprehensive documentation of all scatterer properties, medium properties, constraints, and non-overlap conditions.**

---

## 🎯 **1. SCATTERER GEOMETRIC PROPERTIES**

### **1.1 Basic Scatterer Parameters**

| Parameter | Value | Unit | Description | Location |
|-----------|-------|------|-------------|----------|
| **num_scatterers** | `60` (or `45`) | - | Number of scatterers in the design | `data.jl:30` |
| **uniform_radius** | `0.5` | m | Radius of each scatterer (all uniform) | `data.jl:31` |
| **scatterer_shape** | Circular cylinder | - | All scatterers are circular cylinders | `designs.jl:69` |
| **scatterer_type** | `AdjustablePositionScatterers` | - | Positions adjustable, radius fixed | `willis.jl:469` |

**Scatterer Structure:**
```julia
struct Cylinders <: AbstractDesign
    pos::AbstractMatrix{Float32}  # (num_scatterers, 2) - [x, y] positions
    r::AbstractVector{Float32}     # (num_scatterers,) - radii
    c::AbstractVector{Float32}     # (num_scatterers,) - wave speeds
end
```

**Key Properties:**
- **Shape**: Perfect circles (cylinders in 2D)
- **Uniformity**: All scatterers have **identical radius** (`0.5` m)
- **Position**: Each scatterer has `(x, y)` coordinates
- **Material**: Each scatterer has its own wave speed `c` (can vary, but uniform in this setup)

---

## 📐 **2. SCATTERER PLACEMENT CONSTRAINTS**

### **2.1 Circular Region Constraint**

| Parameter | Value | Unit | Description | Location |
|-----------|-------|------|-------------|----------|
| **circle_radius** | `8.0` | m | Radius of circular placement region | `data.jl:32` |
| **placement_center** | `(0.0, 0.0)` | m | Center of circular region (origin) | `willis.jl:401-404` |
| **placement_method** | Uniform sampling | - | Uniform distribution within circle | `willis.jl:401` |

**Circular Constraint Details:**
- **Region**: Circle centered at origin `(0, 0)` with radius `8.0` m
- **Bounds**: `x² + y² ≤ (8.0)²` (all scatterers must be within this circle)
- **Sampling**: Uses polar coordinates with uniform radial distribution
  - Radial distance: `r = circle_radius × √(rand())` (uniform area density)
  - Angle: `θ = 2π × rand()` (uniform angular distribution)
- **Enforcement**: Applied during both initial sampling and action updates

**Position Bounds:**
```julia
pos_low = [-8.0, -8.0]  # Lower bound for all scatterers
pos_high = [+8.0, +8.0]  # Upper bound for all scatterers
```

**Circular Projection:**
- If action moves scatterer outside circle (`√(x² + y²) > 8.0`), position is **projected back** onto circle boundary
- Projection formula: `pos_new = pos_old × (circle_radius / distance)`

---

### **2.2 Non-Overlap Constraint**

| Parameter | Value | Unit | Description | Location |
|-----------|-------|------|-------------|----------|
| **min_distance** | `2.0 × uniform_radius = 1.0` | m | Minimum distance between scatterer centers | `willis.jl:391` |
| **collision_detection** | Pairwise distance check | - | Checks all pairs during sampling | `willis.jl:408-416` |
| **max_attempts** | `10000` | - | Maximum sampling attempts per scatterer | `willis.jl:384` |

**Non-Overlap Condition:**
```
distance(center_i, center_j) ≥ 2 × radius = 1.0 m
```
for all pairs `(i, j)` where `i ≠ j`.

**Physical Meaning:**
- **Minimum distance**: `1.0` m between scatterer centers
- **Why**: Ensures scatterers don't overlap (touching is allowed, but not overlapping)
- **Enforcement**: Applied during **initial sampling only** (not during action updates)

**Collision Detection Algorithm:**
```julia
function sample_non_overlapping_circular_positions(...)
    min_distance = 2.0f0 * scatterer_radius  # 1.0 m
    
    for i in 1:num_scatterers
        attempts = 0
        valid = false
        
        while !valid && attempts < max_attempts
            # Sample candidate position
            r = circle_radius * sqrt(rand(Float32))
            θ = 2.0f0 * π * rand(Float32)
            x = r * cos(θ)
            y = r * sin(θ)
            
            # Check collision with existing scatterers
            valid = true
            for j in 1:(i-1)
                dx = x - positions[j, 1]
                dy = y - positions[j, 2]
                distance = sqrt(dx^2 + dy^2)
                
                if distance < min_distance
                    valid = false
                    break
                end
            end
            
            if valid
                positions[i, 1] = x
                positions[i, 2] = y
            end
        end
    end
end
```

**Important Notes:**
- ⚠️ **Non-overlap is enforced only during initial sampling** (`Base.rand`)
- ⚠️ **Actions can cause overlap** if they move scatterers too close together
- ⚠️ **Circular constraint is enforced during actions** (via `DesignSpace` call operator)

---

## 💧 **3. MEDIUM PROPERTIES**

### **3.1 Ambient Medium (Background)**

| Parameter | Value | Unit | Description | Location |
|-----------|-------|------|-------------|----------|
| **ambient_speed** | `WATER = 1531.0` | m/s | Speed of sound in water | `data.jl:70` |
| **ambient_material** | Water | - | Background medium | `designs.jl:13` |

**Ambient Medium Details:**
- **Material**: Water
- **Speed of sound**: `c_water = 1531.0` m/s
- **Source**: https://www.sfu.ca/sonic-studio-webdav/handbook/Speed__Of_Sound.html
- **Fills entire domain** except where scatterers are located

---

### **3.2 Scatterer Material Properties**

| Parameter | Value | Unit | Description | Location |
|-----------|-------|------|-------------|----------|
| **scatterer_speed** | `3 × AIR = 1032.0` | m/s | Speed of sound inside scatterers | `willis.jl:447` |
| **DESIGN_SPEED** | `3 × AIR` | m/s | Constant used for scatterer speed | `willis.jl:447` |
| **speed_ratio** | `1032.0 / 1531.0 ≈ 0.674` | - | Scatterer speed / ambient speed | Calculated |

**Scatterer Material Details:**
- **Speed**: `c_scatterer = 3 × AIR = 3 × 344.0 = 1032.0` m/s
- **Uniform**: All scatterers have **identical wave speed** (uniform material)
- **Speed ratio**: `c_scatterer / c_water = 1032.0 / 1531.0 ≈ 0.674` (< 1.0, so scatterers are "softer" than water)

**Physical Interpretation:**
- **Lower speed** = Higher density or lower bulk modulus
- **Speed ratio < 1.0**: Scatterers are "softer" than water (waves travel slower inside)
- **This creates impedance mismatch** → Strong scattering

---

### **3.3 Available Material Constants**

| Material | Speed | Unit | Description | Location |
|----------|-------|------|-------------|----------|
| **AIR** | `344.0` | m/s | Speed of sound in air | `designs.jl:12` |
| **WATER** | `1531.0` | m/s | Speed of sound in water | `designs.jl:13` |
| **ALUMINIUM** | `3100.0` | m/s | Speed of sound in aluminium | `designs.jl:8` |
| **COPPER** | `2260.0` | m/s | Speed of sound in copper | `designs.jl:9` |
| **BRASS** | `2120.0` | m/s | Speed of sound in brass | `designs.jl:10` |

**Material Speed Hierarchy:**
```
AIR (344) < BRASS (2120) < COPPER (2260) < WATER (1531) < ALUMINIUM (3100)
```

**Note**: Water is actually faster than BRASS and COPPER in this list, but the scatterers use `3 × AIR = 1032.0` m/s, which is slower than water.

---

## 🔧 **4. WAVE SPEED FIELD COMPUTATION**

### **4.1 Speed Field Calculation**

**Algorithm:**
```julia
function speed(cyls::Cylinders, grid, ambient_speed)
    # 1. Create location masks for each scatterer
    mask = location_mask(cyls, grid)  # Shape: (nx, ny, num_scatterers)
    
    # 2. Find ambient regions (no scatterers)
    ambient_mask = sum(mask, dims=3) .== 0  # True where no scatterers
    
    # 3. Set ambient speed
    C0 = ambient_mask * ambient_speed  # 1531.0 m/s in water
    
    # 4. Set scatterer speeds
    C_design = sum(mask .* reshape(cyls.c, 1, 1, num_scatterers), dims=3)
    
    # 5. Combine: ambient + scatterer speeds
    return C0 .+ C_design
end
```

**Location Mask:**
```julia
function location_mask(cyls::Cylinders, grid)
    # For each scatterer i:
    #   mask[:, :, i] = (distance from grid point to scatterer center) < radius²
    return dropdims(sum((grid .- pos) .^ 2, dims = 3), dims = 3) .< r²
end
```

**Result:**
- **Inside scatterer**: `c = 1032.0` m/s (scatterer speed)
- **Outside scatterer**: `c = 1531.0` m/s (water speed)
- **At boundaries**: Sharp transition (no smoothing)

---

## 📊 **5. SCATTERER DESIGN SPACE**

### **5.1 Design Space Structure**

**Type:** `DesignSpace{AdjustablePositionScatterers}`

**Components:**
```julia
DesignSpace(
    low = AdjustablePositionScatterers(
        Cylinders(
            pos = [-8.0, -8.0] × num_scatterers,  # Lower bounds
            r = [0.5, 0.5, ...],                  # Fixed radii
            c = [1032.0, 1032.0, ...]             # Fixed speeds
        )
    ),
    high = AdjustablePositionScatterers(
        Cylinders(
            pos = [+8.0, +8.0] × num_scatterers,  # Upper bounds
            r = [0.5, 0.5, ...],                   # Fixed radii
            c = [1032.0, 1032.0, ...]              # Fixed speeds
        )
    )
)
```

**Action Space:**
- **Adjustable**: Positions `(x, y)` for each scatterer
- **Fixed**: Radii `r` and speeds `c` (not adjustable)

**Action Bounds:**
- Determined by `action_speed × dt × integration_steps`
- Example: `500.0 × 1e-5 × 100 = 0.5` m per action

---

### **5.2 Sampling from Design Space**

**Initial Sampling (`Base.rand`):**
1. **Sample positions** with non-overlap constraint within circle
2. **Set radii** to uniform value (`0.5` m)
3. **Set speeds** to uniform value (`1032.0` m/s)

**Action Application (`DesignSpace` call operator):**
1. **Add action** to current design: `design + action`
2. **Clamp** to square bounds: `clamp(design + action, low, high)`
3. **Project** to circular region: If `√(x² + y²) > 8.0`, scale position back to circle
4. **Note**: Non-overlap is **not enforced** during actions (can cause overlap)

---

## 🎯 **6. PHYSICAL PROPERTIES SUMMARY**

### **6.1 Scatterer Physical Properties**

| Property | Value | Unit | Notes |
|----------|-------|------|-------|
| **Number** | `60` (or `45`) | - | Total scatterers |
| **Shape** | Circular cylinder | - | Perfect circles |
| **Radius** | `0.5` | m | Uniform for all |
| **Diameter** | `1.0` | m | `2 × radius` |
| **Area** | `π × 0.5² ≈ 0.785` | m² | Per scatterer |
| **Total area** | `60 × 0.785 ≈ 47.1` | m² | All scatterers combined |
| **Placement region** | Circle, radius `8.0` m | - | Area = `π × 8² ≈ 201` m² |
| **Area fraction** | `47.1 / 201 ≈ 23.4%` | - | Fraction of circle occupied |

### **6.2 Medium Properties**

| Property | Ambient (Water) | Scatterer | Ratio |
|----------|----------------|-----------|-------|
| **Speed** | `1531.0` m/s | `1032.0` m/s | `0.674` |
| **Material** | Water | `3 × AIR` | - |
| **Impedance** | Higher | Lower | `0.674` |

**Impedance Mismatch:**
- **Speed ratio < 1.0**: Scatterers are "softer" than water
- **Strong scattering**: Large impedance mismatch → strong reflections
- **Wavelength**: `λ = c / f = 1531.0 / 500.0 ≈ 3.062` m
- **Scatterer size**: `radius / λ = 0.5 / 3.062 ≈ 0.163` (small compared to wavelength)

---

## 🔍 **7. CONSTRAINT ENFORCEMENT DETAILS**

### **7.1 Constraint Hierarchy**

**During Initial Sampling (`Base.rand`):**
1. ✅ **Circular constraint**: Enforced via sampling method
2. ✅ **Non-overlap constraint**: Enforced via collision detection
3. ✅ **Bounds constraint**: Enforced via sampling range

**During Action Updates (`DesignSpace` call operator):**
1. ✅ **Square bounds**: Enforced via `clamp(design + action, low, high)`
2. ✅ **Circular constraint**: Enforced via projection (if outside circle)
3. ❌ **Non-overlap**: **NOT enforced** (can cause overlap)

### **7.2 Circular Projection Algorithm**

**When scatterer moves outside circle:**
```julia
# Calculate distance from origin
distance = sqrt(x² + y²)

# If outside circle, project back
if distance > circle_radius
    scale = circle_radius / distance
    x_new = x × scale
    y_new = y × scale
end
```

**Result**: Scatterer is moved to the nearest point on the circle boundary.

---

## 📐 **8. GEOMETRIC RELATIONSHIPS**

### **8.1 Distance Relationships**

| Distance Type | Value | Formula | Notes |
|---------------|-------|---------|-------|
| **Scatterer radius** | `0.5` m | `r` | Half of diameter |
| **Scatterer diameter** | `1.0` m | `2 × r` | Full width |
| **Min center distance** | `1.0` m | `2 × r` | Non-overlap condition |
| **Circle radius** | `8.0` m | `R` | Placement region |
| **Max scatterer extent** | `8.5` m | `R + r` | Furthest edge from origin |

### **8.2 Packing Density**

**Theoretical Maximum:**
- **Circle area**: `π × 8² ≈ 201.1` m²
- **Scatterer area**: `π × 0.5² ≈ 0.785` m² per scatterer
- **Theoretical max**: `201.1 / 0.785 ≈ 256` scatterers (if perfectly packed)
- **Actual**: `60` scatterers (or `45`)
- **Packing density**: `60 / 256 ≈ 23.4%` (or `45 / 256 ≈ 17.6%`)

**Non-Overlap Constraint:**
- **Min distance**: `1.0` m between centers
- **Effective radius**: `0.5` m (scatterer) + `0.5` m (buffer) = `1.0` m
- **Max possible**: Limited by non-overlap, not area

---

## 🎯 **9. SCATTERER INTERACTION WITH WAVES**

### **9.1 Scattering Parameters**

| Parameter | Value | Description |
|----------|-------|-------------|
| **Wavelength** | `3.062` m | `λ = c_water / f = 1531.0 / 500.0` |
| **Scatterer size** | `0.5` m radius | `r = 0.5` m |
| **Size ratio** | `r / λ ≈ 0.163` | Small compared to wavelength |
| **Scattering regime** | Rayleigh-like | Small scatterers relative to wavelength |

**Scattering Behavior:**
- **Small scatterers** (`r << λ`): Weak scattering per scatterer
- **Many scatterers**: Collective effect → Strong overall scattering
- **Asymmetric arrangement**: Creates directional coupling (Willis coupling)

### **9.2 Wave-Scatterer Interaction**

**Wave Speed Field:**
- **Inside scatterer**: `c = 1032.0` m/s (slower)
- **Outside scatterer**: `c = 1531.0` m/s (faster)
- **Boundary**: Sharp transition (no smoothing)

**Physical Effect:**
- **Slower speed inside** → Wavefronts bend/refract
- **Impedance mismatch** → Reflections at boundaries
- **Multiple scatterers** → Complex interference patterns

---

## 📋 **10. COMPLETE PARAMETER TABLE**

### **Scatterer Parameters**

| Parameter | Value | Unit | Location |
|-----------|-------|------|----------|
| `num_scatterers` | `60` (or `45`) | - | `data.jl:30` |
| `uniform_radius` | `0.5` | m | `data.jl:31` |
| `circle_radius` | `8.0` | m | `data.jl:32` |
| `min_distance` | `1.0` | m | `willis.jl:391` |
| `scatterer_speed` | `1032.0` | m/s | `willis.jl:447` |
| `DESIGN_SPEED` | `3 × AIR` | m/s | `willis.jl:447` |

### **Medium Parameters**

| Parameter | Value | Unit | Location |
|-----------|-------|------|----------|
| `ambient_speed` | `1531.0` | m/s | `data.jl:70` |
| `WATER` | `1531.0` | m/s | `designs.jl:13` |
| `AIR` | `344.0` | m/s | `designs.jl:12` |
| `speed_ratio` | `0.674` | - | Calculated |

### **Constraint Parameters**

| Parameter | Value | Unit | Location |
|-----------|-------|------|----------|
| `circle_radius` | `8.0` | m | `data.jl:32` |
| `min_distance` | `1.0` | m | `willis.jl:391` |
| `max_attempts` | `10000` | - | `willis.jl:384` |

---

## 🔧 **11. CODE LOCATIONS**

| Component | File | Lines |
|-----------|------|-------|
| **Material constants** | `src/designs.jl` | `7-13` |
| **Cylinders struct** | `src/designs.jl` | `69-73` |
| **Speed calculation** | `src/designs.jl` | `110-116` |
| **Non-overlap sampling** | `scripts/willis.jl` | `380-431` |
| **Circular constraint** | `scripts/willis.jl` | `507-554` |
| **Design space builder** | `scripts/willis.jl` | `436-473` |
| **Scatterer parameters** | `scripts/data.jl` | `29-32` |

---

## ⚠️ **12. IMPORTANT NOTES**

### **12.1 Constraint Enforcement**

1. **Non-overlap**: ✅ Enforced during **initial sampling only**
   - Actions can cause overlap if scatterers move too close
   - No runtime collision detection during actions

2. **Circular constraint**: ✅ Enforced during **both sampling and actions**
   - Initial sampling uses polar coordinates
   - Actions project positions back to circle if outside

3. **Bounds constraint**: ✅ Enforced during **actions only**
   - Square bounds `[-8, +8]` are clamped
   - Then circular projection is applied

### **12.2 Material Properties**

1. **Uniform scatterers**: All scatterers have identical radius and speed
2. **Fixed properties**: Radii and speeds are **not adjustable** (only positions)
3. **Speed ratio**: `c_scatterer / c_water = 0.674` (< 1.0, "softer" than water)

### **12.3 Physical Interpretation**

1. **Small scatterers**: `r / λ ≈ 0.163` (small compared to wavelength)
2. **Many scatterers**: `60` scatterers create collective scattering
3. **Asymmetric arrangement**: Creates directional coupling (Willis coupling)

---

**End of Scatterer & Medium Properties Reference**
