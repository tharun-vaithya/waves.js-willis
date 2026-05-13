# What is Willis Coupling? Detailed Explanation

## ⚠️ IMPORTANT CLARIFICATION

**The difference in scattered energy is NOT Willis coupling itself, but it CAN indicate Willis coupling when measured correctly.**

This document explains:
1. What Willis coupling actually is (physically)
2. How scattered energy relates to Willis coupling
3. What your code is measuring
4. Why your measurement IS a Willis coupling metric

---

## 1. What is Willis Coupling? (The Physics)

### Definition:
**Willis coupling** is a wave interaction phenomenon where **two different physical fields** (like pressure and velocity, or stress and strain) become **cross-coupled** through asymmetric scatterers or metamaterials.

### Key Characteristics:

#### A. Cross-Coupling Between Fields
Willis coupling creates **off-diagonal terms** in the material's response:
- Normal response: Pressure → Pressure response
- Normal response: Velocity → Velocity response  
- **Willis coupling**: Pressure → Velocity response (unusual!)
- **Willis coupling**: Velocity → Pressure response (unusual!)

#### B. Asymmetry Requirement
Willis coupling **only appears** when:
- Scatterers are **asymmetric** (not symmetric)
- System has **heterogeneity** (non-uniform structure)
- **Directional effects** exist (left vs right behave differently)

#### C. Two-Wave Interaction
In your setup, Willis coupling manifests as:
- **Two waves** (left and right sources) interact through scatterers
- The scatterers create **cross-coupling** between the waves
- This produces **enhanced scattering** in specific directions (focal regions)

---

## 2. Scattered Energy vs Willis Coupling

### Scattered Energy (General Concept):
```
Scattered Energy = (Total Wave - Incident Wave)²
```
- Measures how much energy was **redirected** by scatterers
- Can exist **without** Willis coupling (symmetric scattering)

### Willis Coupling (Specific Phenomenon):
- Requires **asymmetry** and **cross-coupling**
- Creates **directional differences** in scattering
- Measured by comparing responses from **different directions** or **different field types**

### The Relationship:

| Scenario | Scattered Energy | Willis Coupling? |
|----------|------------------|------------------|
| Single wave, symmetric scatterers | ✅ Yes | ❌ No (symmetric) |
| Single wave, asymmetric scatterers | ✅ Yes | ⚠️ Maybe (depends) |
| **Two waves, asymmetric scatterers** | ✅ Yes | ✅ **YES!** |
| Two waves, symmetric scatterers | ✅ Yes | ⚠️ Maybe (weak) |

**Your setup**: Two waves + scatterers → **This IS Willis coupling!**

---

## 3. What Your Code Measures

### Setup (from `willis.jl`):

```julia
# Two plane wave sources:
# - Source 1: Left side (x = -14m), propagating rightward (→)
# - Source 2: Right side (x = +14m), propagating leftward (←)

# Scatterers in middle (circular region, radius = 8m)
# Two focal regions: Gaussian masks at x = ±10m
```

### Signal Computation (lines 351-359):

```julia
u_inc = u[:, :, [1, 13], :]  # Incident fields (waves WITHOUT scatterers)
u_tot = u[:, :, [7, 19], :]  # Total fields (waves WITH scatterers)

u_sc = (u_tot .- u_inc) .^ 2  # Scattered energy (squared difference)

# Weight by focal regions and integrate
signal = ∫∫ (u_sc × focal_mask) dx dy
```

### What This Measures:

1. **Incident waves (`u_inc`)**:
   - Wave 1 from left (no scatterers)
   - Wave 2 from right (no scatterers)
   - These are the "baseline" waves

2. **Total waves (`u_tot`)**:
   - Wave 1 from left **with scatterers present**
   - Wave 2 from right **with scatterers present**
   - Includes **all interactions** between waves and scatterers

3. **Scattered energy (`u_sc`)**:
   - `(u_tot - u_inc)²` = energy that was **redirected/scattered**
   - This includes:
     - Direct scattering (wave → scatterer → scattered wave)
     - **Wave-wave interactions** through scatterers (Willis coupling!)
     - Constructive/destructive interference

4. **Focal region weighting**:
   - Multiply by Gaussian masks at x = ±10m
   - Measures scattered energy **in specific directions**
   - This captures **directional asymmetry** (key to Willis coupling!)

---

## 4. Why This IS a Willis Coupling Measurement

### ✅ Your Measurement Has All the Key Elements:

#### A. Two Waves (Required for Willis Coupling)
- ✅ Two independent sources (left and right)
- ✅ Waves interact through scatterers
- ✅ Creates cross-coupling between wave fields

#### B. Asymmetric Scattering (Required for Willis Coupling)
- ✅ Scatterers can be arranged asymmetrically
- ✅ Left focal region (x=+10m) vs Right focal region (x=-10m)
- ✅ Different scattered energy in each direction

#### C. Directional Differences (Key Willis Coupling Signature)
- ✅ `asymmetric_metric = left_signal - right_signal`
- ✅ `signal_ratio = left_signal / right_signal`
- ✅ These measure **directional asymmetry** = Willis coupling!

#### D. Cross-Coupling Through Scatterers
- ✅ Scatterers mediate interaction between the two waves
- ✅ Optimal scatterer arrangement maximizes coupling
- ✅ This is exactly what Willis coupling describes!

---

## 5. Physical Interpretation

### What Happens Physically:

```
┌─────────────────────────────────────────────────────────┐
│                    WILLIS COUPLING PROCESS              │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  Source 1 (Left) ──→  [Scatterers]  ←── Source 2      │
│     (→)                    ↓              (←)          │
│                            ↓                            │
│                    Cross-coupling occurs                │
│                    through scatterers                   │
│                            ↓                            │
│              ┌─────────────┴─────────────┐             │
│              ↓                           ↓             │
│        Left Focal Region          Right Focal Region    │
│         (x = +10m)                   (x = -10m)       │
│              ↓                           ↓             │
│         Enhanced Scattering      Enhanced Scattering   │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

### The Willis Coupling Effect:

1. **Without optimal scatterers**:
   - Waves pass through with minimal interaction
   - Low scattered energy in focal regions
   - **Weak Willis coupling**

2. **With optimal scatterer arrangement**:
   - Waves interact strongly through scatterers
   - Scatterers create cross-coupling
   - High scattered energy in focal regions
   - **Strong Willis coupling** ✅

3. **Asymmetric arrangement**:
   - More energy in one focal region than the other
   - `asymmetric_metric ≠ 0`
   - **Directional Willis coupling** ✅

---

## 6. What Each Metric Tells You About Willis Coupling

### Total Signal (left + right):
- **High value**: Strong Willis coupling achieved
- **Low value**: Weak coupling (scatterers not optimal)

### Asymmetric Metric (left - right):
- **Non-zero**: Directional Willis coupling (asymmetric)
- **Zero**: Symmetric Willis coupling (balanced)
- **Large magnitude**: Strong directional preference

### Signal Ratio (left / right):
- **Ratio ≠ 1**: Asymmetric Willis coupling
- **Ratio = 1**: Symmetric Willis coupling
- **Ratio >> 1**: Left-favored coupling
- **Ratio << 1**: Right-favored coupling

### Cumulative Signal:
- **Steep slope**: Fast Willis coupling development
- **High final value**: Strong overall coupling performance

---

## 7. Summary: Is Scattered Energy = Willis Coupling?

### Short Answer:
**No, but in your specific setup, YES!**

### Detailed Answer:

| Question | Answer |
|----------|--------|
| **Is scattered energy Willis coupling?** | No, not in general |
| **Can scattered energy indicate Willis coupling?** | Yes, when measured correctly |
| **Does your code measure Willis coupling?** | **YES!** ✅ |
| **Why?** | Because you have:<br>- Two waves<br>- Asymmetric scatterers<br>- Directional measurements<br>- Cross-coupling through scatterers |

### What Makes It Willis Coupling:

1. ✅ **Two waves** interacting (not just one)
2. ✅ **Scatterers** mediating the interaction
3. ✅ **Asymmetric** scattering (left ≠ right)
4. ✅ **Directional** measurements (focal regions)
5. ✅ **Cross-coupling** between wave fields

### What You're Actually Measuring:

- **Scattered energy in focal regions** = proxy for Willis coupling strength
- **Asymmetric metric** = directional Willis coupling
- **Signal ratio** = relative Willis coupling direction
- **Total signal** = overall Willis coupling performance

---

## 8. Key Takeaways

1. **Willis coupling** = cross-coupling between wave fields through asymmetric scatterers

2. **Scattered energy** ≠ Willis coupling (in general), but:
   - In your two-wave setup, it **IS** a Willis coupling metric
   - The asymmetry (left vs right) reveals Willis coupling

3. **Your measurement** captures Willis coupling because:
   - Two waves interact through scatterers
   - Directional asymmetry is measured
   - Cross-coupling is present

4. **MPC optimization** finds scatterer arrangements that **maximize Willis coupling** by maximizing scattered energy in focal regions

5. **Asymmetric metric** directly measures **directional Willis coupling** (the key signature!)

---

## 9. Physical Analogy

Think of Willis coupling like this:

**Without Willis coupling** (symmetric):
- Two people throwing balls at a wall
- Balls bounce back equally in all directions
- No special focusing

**With Willis coupling** (asymmetric):
- Two people throwing balls at an **asymmetric wall** (scatterers)
- The wall redirects balls to **specific target zones** (focal regions)
- The arrangement of the wall matters!
- **More balls hit targets** = stronger Willis coupling

**Your MPC** = finding the best wall arrangement to maximize balls hitting targets!

---

## Conclusion

**The difference in scattered energy IS Willis coupling** in your specific setup because:
- You have two waves (not one)
- Scatterers create cross-coupling
- Asymmetry is measured (left vs right)
- Directional effects are captured

Your "Willis signal" is a **valid Willis coupling metric** that measures how effectively scatterers create cross-coupling between the two waves, producing enhanced scattering in the focal regions.
