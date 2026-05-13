# What is Coupled in This Setup?

## Direct Answer

**In your setup, TWO WAVES are coupled through SCATTERERS.**

Specifically:
- **Wave 1** (from left source, x=-14m) ↔ **Wave 2** (from right source, x=+14m)
- The coupling happens through the **scatterers** in the middle
- The coupling manifests as **cross-interaction** between the displacement fields of the two waves

---

## Detailed Breakdown

### 1. The Two Waves Being Coupled

#### Wave 1 (Source 1 - Left):
- **Position**: x = -14.0 m
- **Direction**: Propagating **rightward** (→)
- **Fields**: 
  - `wave¹_inc` (channels 1-6): Incident wave **without** scatterers
  - `wave¹_tot` (channels 7-12): Total wave **with** scatterers

#### Wave 2 (Source 2 - Right):
- **Position**: x = +14.0 m  
- **Direction**: Propagating **leftward** (←)
- **Fields**:
  - `wave²_inc` (channels 13-18): Incident wave **without** scatterers
  - `wave²_tot` (channels 19-24): Total wave **with** scatterers

### 2. What Each Wave Contains

Each wave has **6 components**:

```julia
U   = wave[:, :, 1]   # Displacement field
Vx  = wave[:, :, 2]   # Velocity in x-direction
Vy  = wave[:, :, 3]   # Velocity in y-direction
Ψx  = wave[:, :, 4]   # PML auxiliary field (x)
Ψy  = wave[:, :, 5]   # PML auxiliary field (y)
Ω   = wave[:, :, 6]   # PML cross-term
```

**Physical meaning**:
- **U**: Displacement/pressure field (the main wave amplitude)
- **Vx, Vy**: Velocity components (rate of change)
- **Ψx, Ψy, Ω**: PML auxiliary fields (for absorbing boundaries)

### 3. How the Coupling Happens

#### Without Scatterers (No Coupling):
```
Wave 1 (→) ────────────────┐
                           │  No interaction
Wave 2 (←) ────────────────┘
```
- Each wave propagates independently
- `wave¹_inc` and `wave²_inc` don't interact
- No coupling = low scattered energy

#### With Scatterers (Coupling Occurs):
```
Wave 1 (→) ──→  [Scatterers]  ←── Wave 2 (←)
                  ↓
            Cross-coupling!
            Wave 1 ↔ Wave 2
                  ↓
         Enhanced scattering
```
- Scatterers mediate interaction between Wave 1 and Wave 2
- `wave¹_tot` and `wave²_tot` interact through scatterers
- This creates **cross-coupling** = Willis coupling!

### 4. The Coupling Mechanism

The coupling happens through the **scatterers**:

1. **Wave 1 hits scatterers** → creates scattered field
2. **Wave 2 hits scatterers** → creates scattered field  
3. **Scattered fields interact** → cross-coupling occurs
4. **Scatterers mediate** → the interaction is enhanced/controlled

**Key point**: The scatterers create a **bridge** between the two waves, allowing them to interact in ways they wouldn't without scatterers.

### 5. What Fields Are Actually Coupled?

Looking at the signal computation (lines 351-359):

```julia
u_inc = u[:, :, [1, 13], :]  # Channels 1 and 13
u_tot = u[:, :, [7, 19], :]  # Channels 7 and 19
```

**Channels being compared**:
- **Channel 1**: Displacement (`U`) from `wave¹_inc` (Wave 1, no scatterers)
- **Channel 13**: Displacement (`U`) from `wave²_inc` (Wave 2, no scatterers)
- **Channel 7**: Displacement (`U`) from `wave¹_tot` (Wave 1, with scatterers)
- **Channel 19**: Displacement (`U`) from `wave²_tot` (Wave 2, with scatterers)

**So the coupling is between**:
- **Displacement field of Wave 1** ↔ **Displacement field of Wave 2**
- Through the scatterers

### 6. Physical Interpretation

#### What "Coupling" Means Here:

**Normal (uncoupled) behavior**:
- Wave 1 propagates independently
- Wave 2 propagates independently
- They pass through each other without interaction

**Coupled behavior (Willis coupling)**:
- Wave 1's displacement field affects Wave 2's displacement field
- Wave 2's displacement field affects Wave 1's displacement field
- This happens **through the scatterers**
- The scatterer arrangement determines the strength of coupling

#### The Scatterers' Role:

The scatterers act like a **"coupling medium"**:
- They receive energy from both waves
- They re-radiate/scatter energy
- The scattered fields from both waves **interfere constructively** in focal regions
- This creates enhanced scattering = Willis coupling signal

### 7. Why This is Willis Coupling

Willis coupling requires:
1. ✅ **Two different excitations** → You have Wave 1 and Wave 2
2. ✅ **Asymmetric medium** → Scatterers can be arranged asymmetrically
3. ✅ **Cross-coupling** → Waves interact through scatterers
4. ✅ **Directional effects** → Left vs right focal regions show asymmetry

**Your setup**: Two waves + scatterers = **Willis coupling** ✅

### 8. What Gets Measured

The signal measures:
```julia
u_sc = (u_tot - u_inc) .^ 2
signal = ∫∫ (u_sc × focal_mask) dx dy
```

**What this captures**:
- **u_tot**: Combined displacement from Wave 1 + Wave 2 **with coupling**
- **u_inc**: Combined displacement from Wave 1 + Wave 2 **without coupling**
- **u_sc**: The **difference** = energy from coupling interaction
- **signal**: Coupled energy in focal regions

**Key insight**: The signal measures how much **extra energy** appears due to the coupling between the two waves through scatterers.

---

## Summary Table

| Element | What It Is | Role in Coupling |
|---------|------------|------------------|
| **Wave 1** | Left source (x=-14m, →) | First excitation |
| **Wave 2** | Right source (x=+14m, ←) | Second excitation |
| **Scatterers** | Cylinders in middle region | **Coupling medium** |
| **Displacement (U)** | Main wave field | **What gets coupled** |
| **Focal regions** | Gaussian masks at x=±10m | Where coupling is measured |

---

## Visual Summary

```
┌─────────────────────────────────────────────────────────┐
│              WHAT IS COUPLED IN THIS SETUP               │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  Source 1 (Left)        Source 2 (Right)              │
│      ↓                       ↓                        │
│   Wave 1 (→)            Wave 2 (←)                    │
│      ↓                       ↓                        │
│      └───────────→ [SCATTERERS] ←───────────┘         │
│                          ↓                            │
│                    COUPLING HAPPENS                   │
│                    (Willis Coupling)                  │
│                          ↓                            │
│              Wave 1 ↔ Wave 2                          │
│              (through scatterers)                      │
│                          ↓                            │
│              Enhanced Scattering                      │
│              in Focal Regions                         │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

**Answer**: **Two waves (Wave 1 and Wave 2) are coupled through scatterers. Specifically, their displacement fields interact, creating enhanced scattering in focal regions.**
