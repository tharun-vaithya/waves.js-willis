# PML (Perfectly Matched Layer) Design and Implementation

## Table of Contents
1. [What is PML?](#what-is-pml)
2. [PML Design](#pml-design)
3. [File Locations](#file-locations)
4. [How PML is Called](#how-pml-is-called)
5. [Mathematical Formulation](#mathematical-formulation)
6. [Implementation Details](#implementation-details)
7. [Usage in Different Solvers](#usage-in-different-solvers)
8. [Parameters](#parameters)

---

## What is PML?

**PML (Perfectly Matched Layer)** is an **absorbing boundary condition** used in wave simulations to:
- ✓ **Absorb outgoing waves** at domain boundaries
- ✓ **Prevent reflections** from boundaries
- ✓ **Simulate infinite domain** in finite computational domain
- ✓ **Maintain numerical stability**

**Physical Concept:**
- PML acts as a **damping layer** at boundaries
- Gradually increases damping coefficient from 0 (interior) to maximum (boundary)
- Waves entering PML are exponentially attenuated
- Prevents artificial reflections that would contaminate the solution

---

## PML Design

### Design Principle

**Graded Damping Profile:**
```
Interior Domain          PML Region
    |                        |
    |  σ = 0              σ increases
    |                        |
    |                    σ = σ_max
    |                        |
    └────────────────────────┘
         Domain Boundary
```

**Key Features:**
1. **Smooth transition:** Damping increases gradually (cubic profile)
2. **Zero in interior:** No damping in main domain
3. **Maximum at boundary:** Strongest damping at edges
4. **Width control:** PML width determines transition region

### Mathematical Profile

**1D PML Profile:**
```
σ(x) = {
    0,                    if x < x_start
    ((x - x_start) / width)³ × scale,  if x_start ≤ x ≤ x_boundary
}
```

**Where:**
- `x_start = min(|x[1]|, |x[end]|) - width`
- `width` = PML width parameter
- `scale` = PML scaling factor
- Cubic power (³) ensures smooth transition

**2D PML Profile:**
- Similar profile applied to x-direction
- For y-direction: transpose of x-direction PML
- Combined: `σ_total = σx + σy` (in 2D dynamics)

---

## File Locations

### Primary PML Implementation

**File:** `src/pml.jl`

**Location:** `/home/018192122/Waves.jl-willis/src/pml.jl`

**Contents:**
- `build_pml(dim::OneDim, width, scale)` - 1D PML construction
- `build_pml(dim::TwoDim, width, scale)` - 2D PML construction

**Lines:**
- 1D PML: Lines 6-15
- 2D PML: Lines 21-28

### PML Usage in Solvers

**1. Original Wave Solver:**
- **File:** `src/dynamics.jl`
- **Lines:** 180-242
- **Function:** `WaveDynamics` constructor (line 204)
- **Usage:** Line 221 (`σx = dyn.pml`), Line 230-235

**2. Willis Coupling Solver:**
- **File:** `scripts/willis.jl`
- **Lines:** 57-73 (constructor), 75-103 (`pml_wave_dynamics`)
- **Function:** `WillisDynamics` constructor (line 69)
- **Usage:** Lines 96-101 (in `pml_wave_dynamics`)

**3. Latent Dynamics (Deep Learning Model):**
- **File:** `scripts/improved_model.jl`
- **Lines:** 308-352
- **Function:** `LatentDynamics` constructor (line 320)
- **Usage:** Lines 337-341 (in dynamics equations)

**4. Environment:**
- **File:** `src/env.jl`
- **Lines:** 63-64 (default parameters), 71-72 (construction)

### Module Inclusion

**File:** `src/Waves.jl`
- **Line 72:** `include("pml.jl")`
- Exports `build_pml` function

---

## How PML is Called

### 1. Construction (Called Once During Initialization)

**In WaveDynamics:**
```julia
# File: src/dynamics.jl, Line 204
function WaveDynamics(dim::AbstractDim; 
        ambient_speed::Float32,
        pml_width::Float32,      # PML width parameter
        pml_scale::Float32,      # PML scaling factor
        ...
    )
    # ... other setup ...
    pml = build_pml(dim, pml_width, pml_scale)  # ← PML construction
    # ... store in struct ...
    return WaveDynamics(..., pml, ...)
end
```

**In WillisDynamics:**
```julia
# File: scripts/willis.jl, Line 69
function WillisDynamics(dim::AbstractDim; 
        pml_width::Float32,
        pml_scale::Float32,
        ...
    )
    pml = build_pml(dim, pml_width, pml_scale)  # ← PML construction
    return WillisDynamics(..., pml, ...)
end
```

**In LatentDynamics:**
```julia
# File: scripts/improved_model.jl, Line 320
function LatentDynamics(dim::OneDim; 
        ambient_speed, 
        freq, 
        pml_width, 
        pml_scale
    )
    pml = build_pml(dim, pml_width, pml_scale)  # ← PML construction
    return LatentDynamics(ambient_speed, freq, pml, grad, bc)
end
```

### 2. Usage in Dynamics (Called Every Time Step)

**In WaveDynamics:**
```julia
# File: src/dynamics.jl, Lines 210-238
function (dyn::WaveDynamics)(wave::AbstractArray{Float32, 3}, t::Float32)
    # Extract PML coefficient
    σx = dyn.pml      # ← PML damping coefficient (x-direction)
    σy = σx'          # ← PML damping coefficient (y-direction, transpose)
    
    # Apply PML in wave equations
    dU = b .* (Vxx .+ Vyy) .+ Ψx .+ Ψy .- (σx .+ σy) .* U .- Ω
    dVx = Ux .- σx .* Vx      # ← PML damping on velocity x
    dVy = Uy .- σy .* Vy      # ← PML damping on velocity y
    dΨx = b .* σx .* Vyy      # ← PML coupling term
    dΨy = b .* σy .* Vxx      # ← PML coupling term
    dΩ = σx .* σy .* U        # ← PML cross-term
    
    return cat(dyn.bc .* dU, dVx, dVy, dΨx, dΨy, dΩ, dims = 3)
end
```

**In LatentDynamics (1D):**
```julia
# File: scripts/improved_model.jl, Lines 327-352
function (dyn::LatentDynamics)(wave::AbstractArray{Float32, 3}, t::AbstractVector{Float32})
    # Extract fields
    u_inc = wave[:, 1, :]
    u_tot = wave[:, 2, :]
    v_inc = wave[:, 3, :]
    v_tot = wave[:, 4, :]
    
    # Apply PML in wave equations
    du_inc = dyn.C0 ^ 2 * (dyn.grad * v_inc) .- dyn.pml .* u_inc    # ← PML damping
    du_tot = dyn.C0 ^ 2 * c .* (dyn.grad * v_tot) .- dyn.pml .* u_tot  # ← PML damping
    
    dv_inc = (dyn.grad * (u_inc .+ force)) .- dyn.pml .* v_inc      # ← PML damping
    dv_tot = (dyn.grad * (u_tot .+ force)) .- dyn.pml .* v_tot      # ← PML damping
    
    return hcat(...)
end
```

**In WillisDynamics (pml_wave_dynamics):**
```julia
# File: scripts/willis.jl, Lines 75-103
function pml_wave_dynamics(
        wave::AbstractArray{Float32, 3}, 
        b::Union{Float32, AbstractMatrix{Float32}}, 
        ∇::AbstractMatrix{Float32}, 
        σx::AbstractMatrix{Float32},  # ← PML coefficient (x-direction)
        σy::AbstractMatrix{Float32},  # ← PML coefficient (y-direction)
        ...
    )
    # Apply PML in Willis coupling equations
    dU = b .* (Vxx .+ Vyy) .+ Ψx .+ Ψy .- (σx .+ σy) .* U .- Ω
    dVx = Ux .- σx .* Vx      # ← PML damping
    dVy = Uy .- σy .* Vy      # ← PML damping
    dΨx = b .* σx .* Vyy      # ← PML coupling
    dΨy = b .* σy .* Vxx      # ← PML coupling
    dΩ = σx .* σy .* U        # ← PML cross-term
    
    return cat(...)
end
```

---

## Mathematical Formulation

### PML Damping Coefficient

**1D PML Profile:**
```
σ(x) = {
    0,                                    if |x| < |x_start|
    ((|x| - |x_start|) / width)³ × scale,  if |x_start| ≤ |x| ≤ |x_boundary|
}
```

**Where:**
- `x_start = min(|x[1]|, |x[end]|) - width`
- `width` = PML width [m]
- `scale` = PML scaling factor [1/s] or [s⁻¹]

**2D PML Profile:**
```
σx(x, y) = {
    0,                                    if |x| < |x_start|
    ((|x| - |x_start|) / width)³ × scale,  if |x_start| ≤ |x| ≤ |x_boundary|
}

σy(x, y) = σx(y, x)'  (transpose for y-direction)
```

### Wave Equations with PML

**1D Wave Equation with PML:**
```
∂u/∂t = C₀² × (∂v/∂x) - σ(x) × u
∂v/∂t = ∂(u + f)/∂x - σ(x) × v
```

**2D Wave Equation with PML (Willis Coupling):**
```
∂U/∂t = b × (∂²Vx/∂x² + ∂²Vy/∂y²) + Ψx + Ψy - (σx + σy) × U - Ω
∂Vx/∂t = ∂(U + f)/∂x - σx × Vx
∂Vy/∂t = ∂(U + f)/∂y - σy × Vy
∂Ψx/∂t = b × σx × ∂²Vy/∂y²
∂Ψy/∂t = b × σy × ∂²Vx/∂x²
∂Ω/∂t = σx × σy × U
```

**Where:**
- `U` = Displacement field
- `Vx, Vy` = Velocity components
- `Ψx, Ψy` = PML auxiliary fields
- `Ω` = PML cross-term
- `σx, σy` = PML damping coefficients
- `b = C²` = Wavespeed squared

### Physical Interpretation

**PML Terms:**
1. **`-σ × u`**: Damping on displacement (exponential decay)
2. **`-σ × v`**: Damping on velocity (exponential decay)
3. **`Ψx, Ψy`**: Auxiliary fields for PML coupling
4. **`Ω`**: Cross-term for PML stability

**Effect:**
- Waves entering PML region: `u(t) ∝ e^(-σt) × u₀`
- Exponential attenuation
- Prevents reflections

---

## Implementation Details

### 1D PML Construction

**File:** `src/pml.jl`, Lines 6-15

```julia
function build_pml(dim::OneDim, width::Float32, scale::Float32)
    x = abs.(dim.x)                    # Absolute positions
    start = min(x[1], x[end]) - width  # PML start position
    pml = zeros(Float32, size(dim))    # Initialize PML array
    
    for i ∈ axes(pml, 1)
        # Normalized distance into PML: [0, 1]
        pml[i] = max(x[i] - start, 0.0f0) / width
    end
    
    clamp!(pml, 0.0f0, 1.0f0)         # Ensure [0, 1] range
    return pml .^ 3 * scale           # Cubic profile × scale
end
```

**Step-by-Step:**
1. Take absolute value of positions
2. Calculate PML start position (`start = boundary - width`)
3. For each grid point:
   - Calculate distance into PML: `(x[i] - start) / width`
   - Clamp to [0, 1]
4. Apply cubic profile: `pml³`
5. Scale by `scale` factor

**Result:**
- Interior: `pml = 0` (no damping)
- Boundary: `pml = scale` (maximum damping)
- Smooth cubic transition

### 2D PML Construction

**File:** `src/pml.jl`, Lines 21-28

```julia
function build_pml(dim::TwoDim, width::Float32, scale::Float32)
    x = abs.(dim.x)                    # Absolute x-positions
    pml_start = x[1] - width          # PML start position
    pml_region = x .> pml_start      # Boolean mask: PML region
    
    # Zero out non-PML region
    x[.~ pml_region] .= 0.0f0
    
    # Normalize PML region: [0, 1]
    x[pml_region] .= (x[pml_region] .- minimum(x[pml_region])) / width
    
    # Extend to 2D: repeat for all y-positions
    x = repeat(x, 1, length(dim.y))
    
    return x .^ 3 * scale             # Cubic profile × scale
end
```

**Step-by-Step:**
1. Take absolute value of x-positions
2. Identify PML region (`x > pml_start`)
3. Zero out non-PML region
4. Normalize PML region to [0, 1]
5. Extend to 2D by repeating for all y
6. Apply cubic profile and scale

**Result:**
- 2D array with PML profile in x-direction
- For y-direction: transpose this array

---

## Usage in Different Solvers

### 1. Original Wave Solver (`WaveDynamics`)

**File:** `src/dynamics.jl`

**PML Storage:**
```julia
struct WaveDynamics <: AbstractDynamics
    ...
    pml::AbstractArray{Float32}  # ← PML coefficient array
    ...
end
```

**PML Application:**
```julia
function (dyn::WaveDynamics)(wave::AbstractArray{Float32, 3}, t::Float32)
    σx = dyn.pml      # Get PML coefficient
    σy = σx'          # Transpose for y-direction
    
    # Apply PML damping
    dU = ... .- (σx .+ σy) .* U .- Ω
    dVx = Ux .- σx .* Vx
    dVy = Uy .- σy .* Vy
    ...
end
```

**Fields Affected:**
- Displacement (`U`)
- Velocity (`Vx`, `Vy`)
- PML auxiliary fields (`Ψx`, `Ψy`, `Ω`)

---

### 2. Willis Coupling Solver (`WillisDynamics`)

**File:** `scripts/willis.jl`

**PML Storage:**
```julia
struct WillisDynamics <: AbstractDynamics
    ...
    pml::AbstractArray{Float32}  # ← PML coefficient array
    ...
end
```

**PML Application:**
```julia
function pml_wave_dynamics(..., σx, σy, ...)
    # Apply PML in Willis coupling equations
    dU = ... .- (σx .+ σy) .* U .- Ω
    dVx = Ux .- σx .* Vx
    dVy = Uy .- σy .* Vy
    dΨx = b .* σx .* Vyy
    dΨy = b .* σy .* Vxx
    dΩ = σx .* σy .* U
end
```

**Fields Affected:**
- Incident and total waves
- All 6 wave components per wave
- PML auxiliary fields

---

### 3. Latent Dynamics (Deep Learning Model)

**File:** `scripts/improved_model.jl`

**PML Storage:**
```julia
struct LatentDynamics <: AbstractDynamics
    C0::Float32
    freq::Float32
    pml::AbstractVector{Float32}  # ← PML coefficient (1D)
    grad::AbstractMatrix{Float32}
    bc::AbstractVector{Float32}
end
```

**PML Application:**
```julia
function (dyn::LatentDynamics)(wave::AbstractArray{Float32, 3}, t::AbstractVector{Float32})
    # Apply PML damping
    du_inc = dyn.C0 ^ 2 * (dyn.grad * v_inc) .- dyn.pml .* u_inc
    du_tot = dyn.C0 ^ 2 * c .* (dyn.grad * v_tot) .- dyn.pml .* u_tot
    dv_inc = (dyn.grad * (u_inc .+ force)) .- dyn.pml .* v_inc
    dv_tot = (dyn.grad * (u_tot .+ force)) .- dyn.pml .* v_tot
end
```

**Fields Affected:**
- Incident displacement (`u_inc`)
- Total displacement (`u_tot`)
- Incident velocity (`v_inc`)
- Total velocity (`v_tot`)

**Note:** Simplified PML (1D, no auxiliary fields)

---

## Parameters

### PML Parameters

| Parameter | Symbol | Typical Value | Unit | Description |
|-----------|--------|---------------|------|-------------|
| **PML Width** | `pml_width` | 5.0 - 10.0 | [m] | Thickness of PML region |
| **PML Scale** | `pml_scale` | 10000.0 - 20000.0 | [s⁻¹] | Maximum damping coefficient |

### Default Values

**In Environment (`src/env.jl`):**
```julia
pml_width::Float32 = 2.0f0
pml_scale::Float32 = 20000.0f0
```

**In Data Generation (`scripts/data.jl`):**
```julia
pml_width = 5.0f0
pml_scale = 10000.0f0
```

**In Model Training (`scripts/main.jl`):**
```julia
pml_width = 10.0f0
pml_scale = 10000.0f0
```

### Parameter Effects

**PML Width (`pml_width`):**
- **Larger:** Smoother transition, better absorption
- **Smaller:** Sharper transition, may cause reflections
- **Typical:** 5-10% of domain size

**PML Scale (`pml_scale`):**
- **Larger:** Stronger damping, faster absorption
- **Smaller:** Weaker damping, may allow reflections
- **Typical:** 10000-20000 [s⁻¹] for wave problems

**Trade-offs:**
- Too large `pml_width`: Wastes computational domain
- Too small `pml_width`: Insufficient absorption
- Too large `pml_scale`: Numerical instability
- Too small `pml_scale`: Insufficient damping

---

## Code Flow Summary

### Initialization Flow

```
1. User creates WaveDynamics/WillisDynamics/LatentDynamics
   ↓
2. Constructor calls build_pml(dim, pml_width, pml_scale)
   ↓
3. build_pml calculates PML profile
   ↓
4. PML array stored in dynamics struct
```

### Runtime Flow

```
1. Dynamics function called each time step
   ↓
2. Extract PML coefficient: σ = dyn.pml
   ↓
3. Apply PML in wave equations:
   - Displacement: -σ × u
   - Velocity: -σ × v
   - Auxiliary fields (if applicable)
   ↓
4. Return updated wave fields
```

---

## Key Functions

### `build_pml(dim, width, scale)`

**Purpose:** Construct PML damping coefficient array

**Inputs:**
- `dim::AbstractDim` - Domain dimensions (OneDim or TwoDim)
- `width::Float32` - PML width [m]
- `scale::Float32` - PML scaling factor [s⁻¹]

**Output:**
- `pml::AbstractArray{Float32}` - PML coefficient array

**Location:** `src/pml.jl`

**Overloads:**
- `build_pml(dim::OneDim, ...)` - 1D PML
- `build_pml(dim::TwoDim, ...)` - 2D PML

---

## Summary

### PML Design
- ✓ **Graded damping profile** (cubic)
- ✓ **Zero in interior**, maximum at boundary
- ✓ **Smooth transition** prevents reflections
- ✓ **Configurable width and scale**

### File Locations
- **Implementation:** `src/pml.jl`
- **Usage:** `src/dynamics.jl`, `scripts/willis.jl`, `scripts/improved_model.jl`
- **Module:** Included in `src/Waves.jl`

### How It's Called
1. **Construction:** Called once during dynamics initialization
2. **Usage:** Applied every time step in wave equations
3. **Storage:** Stored in dynamics struct as `pml` field

### Mathematical Formulation
- **Profile:** `σ(x) = ((x - x_start) / width)³ × scale`
- **Application:** `du/dt = ... - σ × u`, `dv/dt = ... - σ × v`
- **Effect:** Exponential wave attenuation in PML region

### Parameters
- **pml_width:** 5.0 - 10.0 m (typical)
- **pml_scale:** 10000.0 - 20000.0 s⁻¹ (typical)

**PML is essential for accurate wave simulations with finite computational domains!**
