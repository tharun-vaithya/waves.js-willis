# Scatterer Count and Episode Cost Plot Information

## Number of Scatterers Used

### Design Configuration: Triple Ring Design Space

**Location:** `scripts/data.jl` lines 45-58

**Function:** `build_triple_ring_design_space()`

### Scatterer Breakdown:

```
Total Scatterers = 19

Breakdown:
├── Center scatterer: 1
│   └── Position: [0.0, 0.0]
│
├── Ring 1 (radius = 3.5 m): 6 scatterers
│   └── hexagon_ring(3.5f0) creates 6 points
│
├── Ring 2 (radius = 4.75 m): 6 scatterers  
│   └── hexagon_ring(4.75f0) rotated by 30°
│
└── Ring 3 (radius = 6.0 m): 6 scatterers
    └── hexagon_ring(6.0f0) creates 6 points
```

### Code Reference:

```julia
function hexagon_ring(r::Float32)
    pos = Vector{Vector{Float32}}()
    for i in 1:6  # Creates 6 scatterers
        push!(pos, [r * cos((i-1) * 2pi/6.0f0), r * sin((i-1) * 2pi/6.0f0)])
    end
    return Matrix{Float32}(hcat(pos...)')
end

function build_triple_ring_design_space()
    rot = Float32.(Waves.build_2d_rotation_matrix(30))
    
    cloak_rings = vcat(
        [0.0f0, 0.0f0]',           # 1 scatterer (center)
        Waves.hexagon_ring(3.5f0),  # 6 scatterers
        Waves.hexagon_ring(4.75f0) * rot,  # 6 scatterers (rotated)
        Waves.hexagon_ring(6.0f0)   # 6 scatterers
    )
    # Total: 1 + 6 + 6 + 6 = 19 scatterers
end
```

---

## Episode Cost Plot Details

### Plot Information:

**File:** `episode_costs.png`

**Location:** `/scratch/data/actions=20_design_space=build_triple_ring_design_space_freq=500.0/visualizations/episode_costs.png`

**Function:** `plot_episode_costs()` in `scripts/episode_vis.jl` (lines 126-145)

### What the Plot Shows:

**X-axis:** Episode Index (1, 2, 3, 4, 5)
- Shows 5 episodes being compared
- Each episode uses the same 19 scatterers
- Different episodes = different random design sequences

**Y-axis:** Total Cost [Normalized Energy Units]
- Total accumulated scattered energy over entire episode
- Lower cost = better performance (less scattering)
- Higher cost = worse performance (more scattering)

### Episode Configuration:

**From `episode_vis.jl` line 686:**
```julia
episode_indices = 1:5  # 5 episodes visualized
```

**From `data.jl` line 84:**
```julia
actions = 20  # 20 actions per episode
```

**Each Episode:**
- Uses **19 scatterers** (triple ring configuration)
- Performs **20 actions** (design modifications)
- Each action modifies scatterer radii (adjustable radii design)
- Measures scattered energy (sigma) at each step

### Cost Calculation:

**Formula:**
```
Cost = Σ σ₁ + Σᵢ₌₂²⁰ Σ σᵢ[2:end]
```

**Where:**
- **σ₁** = sigma vector from first action (all values included)
- **σᵢ** = sigma vector from action i (first value skipped to avoid double-counting)
- **i = 2 to 20** = remaining 19 actions

**Physical Meaning:**
- Total scattered energy accumulated over all 20 actions
- Represents total "visibility" of the design to waves
- Lower cost = better cloaking performance

---

## Summary Table

| Parameter | Value | Location |
|-----------|-------|----------|
| **Total Scatterers** | **19** | `build_triple_ring_design_space()` |
| Center scatterer | 1 | Position [0,0] |
| Ring 1 scatterers | 6 | Radius 3.5 m |
| Ring 2 scatterers | 6 | Radius 4.75 m (rotated 30°) |
| Ring 3 scatterers | 6 | Radius 6.0 m |
| **Actions per Episode** | **20** | `data.jl` line 84 |
| **Episodes in Plot** | **5** | `episode_vis.jl` line 686 |
| **Scatterer Type** | AdjustableRadiiScatterers | Radii adjustable: 0.2-1.0 m |
| **Design Speed** | 3 × AIR | `build_radii_design_space()` |

---

## Visual Representation

### Scatterer Layout:

```
        ●
      ●   ●
    ●   ●   ●
      ●   ●
        ●
    ●       ●
  ●           ●
●               ●
  ●           ●
    ●       ●
        ●
      ●   ●
    ●   ●   ●
      ●   ●
        ●
```

**Legend:**
- **●** = Scatterer (19 total)
- Arranged in 3 hexagonal rings + 1 center
- Radii adjustable between 0.2 m and 1.0 m
- Positions fixed, radii change during actions

---

## Cost Plot Interpretation

**What Each Point Represents:**
- One complete episode (20 actions)
- Total scattered energy accumulated
- Performance metric for that episode

**What the Plot Shows:**
- **Variability:** How consistent the policy is
- **Performance:** Which episodes performed better/worse
- **Distribution:** Range of costs across episodes

**For Willis Coupling:**
- Lower cost = less scattering = better cloaking
- Higher cost = more scattering = design is "visible"
- Goal: Minimize cost through optimal design sequences
