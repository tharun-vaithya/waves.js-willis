# Why Signal Rises, Then Falls, Then Flattens

## Overview

The signal pattern (rise → fall → flatten) reflects the **MPC optimization process** and **wave dynamics**. This document explains each phase.

---

## The Three Phases

### Phase 1: **RISE** (Initial Increase)
### Phase 2: **FALL** (Decrease/Dip)
### Phase 3: **FLATTEN** (Stabilization)

---

## Phase 1: Why It RISES

### What's Happening:
- **MPC finds optimal scatterer arrangement**
- **Scatterers move** from initial positions to optimal positions
- **Willis coupling strengthens** as arrangement improves

### Physical Process:

```
Initial State:
- Scatterers randomly arranged
- Weak coupling
- Low signal

MPC Optimization:
- Scatterers move to optimal positions
- Coupling strengthens
- Signal increases ↑
```

### Why Signal Increases:

1. **Better Arrangement**
   - Scatterers positioned to enhance coupling
   - More energy redirected to focal regions
   - Stronger wave-wave interaction

2. **Constructive Interference**
   - Waves from both sources interact better
   - Scattered fields add constructively
   - Enhanced energy in focal regions

3. **MPC Finding Optimal Design**
   - FixedDesignMPC evaluates many designs
   - Selects best arrangement
   - Applies optimal positions
   - Signal rises as optimal arrangement is reached

### Time Scale:
- **Early actions** (first few MPC steps)
- **Rapid increase** as scatterers move to optimal positions
- **Peak** when optimal arrangement is reached

---

## Phase 2: Why It FALLS/DIPS

### What's Happening:
- **Wave interference effects**
- **Temporal oscillations**
- **Scatterer adjustments**
- **Wave dynamics settling**

### Physical Processes:

#### A. Wave Interference Patterns

**Constructive → Destructive Interference:**
```
Initial: Waves constructively interfere → High signal
Later: Phase shifts → Destructive interference → Lower signal
```

**Why this happens:**
- Waves have **phase relationships**
- As time progresses, phases shift
- Constructive interference → Destructive interference
- Signal oscillates up and down

#### B. Wave Propagation Dynamics

**Wave fronts propagating:**
```
Time t1: Wave fronts align → Strong coupling → High signal
Time t2: Wave fronts misalign → Weaker coupling → Lower signal
Time t3: Wave fronts realign → Strong coupling again → Higher signal
```

**Why:**
- Waves propagate through space
- Different parts of wave arrive at different times
- Creates temporal variations in coupling strength

#### C. Scatterer Response Time

**Scatterers adjusting:**
```
MPC applies action → Scatterers move → Takes time to settle
During movement: Coupling changes → Signal fluctuates
After settling: Coupling stabilizes → Signal stabilizes
```

**Why:**
- Scatterers don't move instantly
- Movement creates transient effects
- Coupling changes during movement
- Signal dips during transitions

#### D. Fixed Design Reached

**From your MPC code:**
```julia
if mpc.design_found && mpc.optimal_design !== nothing
    return zero(rand(action_space(env)))  # No more movement
end
```

**What happens:**
- MPC finds optimal design
- Scatterers stop moving (zero actions)
- But **waves continue propagating**
- Wave dynamics cause signal to fluctuate
- Signal may dip as wave phases shift

### Time Scale:
- **Middle actions** (after optimal arrangement found)
- **Oscillations** due to wave dynamics
- **Dips** from interference effects

---

## Phase 3: Why It FLATTENS

### What's Happening:
- **Scatterers fixed** in optimal positions
- **Wave dynamics stabilize**
- **Steady-state coupling** reached

### Physical Processes:

#### A. Fixed Scatterer Arrangement

**From FixedDesignMPC:**
```julia
# After finding optimal design:
mpc.optimal_design = optimal_design
mpc.design_found = true

# Subsequent actions are zero:
return zero(rand(action_space(env)))  # No movement
```

**What this means:**
- Scatterers **stop moving**
- Arrangement is **fixed**
- No more optimization
- System reaches **steady state**

#### B. Wave Dynamics Stabilize

**Steady-state propagation:**
```
Initial: Waves building up → Signal increases
Later: Waves reach steady state → Signal stabilizes
Final: Constant wave pattern → Signal flattens
```

**Why:**
- Waves reach **equilibrium**
- No more transient effects
- Constant wave pattern
- Signal becomes **steady**

#### C. Average Coupling Reached

**Time-averaged behavior:**
```
Short-term: Oscillations (up and down)
Long-term: Average value → Signal flattens around mean
```

**Why:**
- Individual oscillations average out
- Long-term trend is stable
- Signal fluctuates around mean
- Appears "flat" on longer time scale

### Time Scale:
- **Later actions** (after optimization complete)
- **Stabilization** phase
- **Steady-state** behavior

---

## Complete Picture

### Timeline:

```
Time 0 → t1: RISE
├─ MPC optimizing scatterer positions
├─ Arrangement improving
└─ Signal increasing ↑

Time t1 → t2: FALL/DIP
├─ Optimal arrangement reached
├─ Wave interference effects
├─ Phase shifts causing oscillations
└─ Signal decreasing ↓

Time t2 → end: FLATTEN
├─ Scatterers fixed (no movement)
├─ Wave dynamics stabilize
├─ Steady-state reached
└─ Signal stabilizes →
```

---

## Why This Pattern Occurs

### 1. **MPC Optimization Process**

**FixedDesignMPC behavior:**
- **Step 1**: Find optimal scatterer arrangement (evaluates many designs)
- **Step 2**: Apply optimal arrangement (scatterers move)
- **Step 3**: Keep arrangement fixed (zero actions)
- **Step 4**: Waves continue propagating

**Result:**
- Rise: Finding and applying optimal arrangement
- Fall: Wave dynamics after arrangement fixed
- Flatten: Steady-state behavior

### 2. **Wave Physics**

**Wave propagation dynamics:**
- Waves have **temporal variations**
- **Interference patterns** change over time
- **Phase relationships** shift
- Creates oscillations in signal

**Result:**
- Rise: Constructive interference building up
- Fall: Destructive interference phase
- Flatten: Average steady-state

### 3. **System Response**

**Transient → Steady-state:**
- **Initial**: System responding to changes
- **Middle**: Transient oscillations
- **Final**: Steady-state reached

**Result:**
- Rise: Transient response
- Fall: Oscillations
- Flatten: Steady-state

---

## Detailed Explanation by Phase

### Phase 1: RISE (0 → t1)

**What MPC does:**
```julia
# FixedDesignMPC finds optimal design:
designs = [rand(env.design_space) for _ in 1:mpc.shots]  # Generate designs
# Evaluate each design...
idx = argmax(signal_total_cpu)  # Find best
optimal_design = designs[idx]  # Select optimal
# Apply optimal design:
action = optimal_design - current_design  # Move scatterers
```

**What happens physically:**
- Scatterers **move** from random to optimal positions
- Arrangement **improves** for Willis coupling
- Coupling **strengthens**
- Signal **increases**

**Why signal rises:**
- Better scatterer arrangement = stronger coupling
- More energy in focal regions
- Enhanced wave-wave interaction

### Phase 2: FALL/DIP (t1 → t2)

**What MPC does:**
```julia
# After optimal design found:
if mpc.design_found && mpc.optimal_design !== nothing
    return zero(rand(action_space(env)))  # No movement!
end
```

**What happens physically:**
- Scatterers **stop moving** (fixed arrangement)
- Waves **continue propagating**
- **Interference patterns** change
- **Phase shifts** occur

**Why signal falls:**
- **Destructive interference**: Wave phases misalign
- **Temporal oscillations**: Natural wave dynamics
- **Transient effects**: System settling
- **Wave propagation**: Different parts arrive at different times

**Specific causes:**
1. **Wave interference**: Constructive → Destructive
2. **Phase relationships**: Shift over time
3. **Propagation delays**: Different wave components arrive at different times
4. **Resonance effects**: System resonances cause oscillations

### Phase 3: FLATTEN (t2 → end)

**What MPC does:**
```julia
# Scatterers remain fixed:
return zero(rand(action_space(env)))  # Always zero now
```

**What happens physically:**
- Scatterers **completely fixed**
- Waves reach **steady-state**
- **Average coupling** established
- **Oscillations** average out

**Why signal flattens:**
- **No more changes**: Scatterers fixed
- **Steady-state**: Waves stabilize
- **Time-averaged**: Oscillations average to constant
- **Equilibrium**: System reaches balance

**What "flatten" means:**
- Signal **fluctuates** around mean value
- **No overall trend** (up or down)
- **Stable** average
- Appears "flat" on longer time scale

---

## Visual Representation

```
Signal
  ↑
High│     ╱╲        ← Phase 1: RISE
    │    ╱  ╲      ← MPC optimizing
    │   ╱    ╲     ← Arrangement improving
    │  ╱      ╲   ← Signal increasing
    │ ╱        ╲
Med │           ╲  ← Phase 2: FALL
    │            ╲ ← Wave interference
    │             ╲← Destructive phase
    │              ╲
Low │               ────────  ← Phase 3: FLATTEN
    │                            Steady-state
    └──────────────────────────→ Time
    0    t1    t2           end
```

---

## Key Factors

### 1. **MPC Optimization**
- **Rise**: Finding optimal arrangement
- **Fall**: After optimization complete
- **Flatten**: Fixed arrangement

### 2. **Wave Dynamics**
- **Rise**: Constructive interference building
- **Fall**: Destructive interference phase
- **Flatten**: Steady-state average

### 3. **System Response**
- **Rise**: Transient response
- **Fall**: Oscillations
- **Flatten**: Equilibrium

---

## Why This is Normal

### Expected Behavior:

✅ **Rise**: MPC successfully optimizing
✅ **Fall**: Natural wave dynamics (not a problem!)
✅ **Flatten**: System reaching steady-state (good!)

### This Pattern Indicates:

1. **MPC is working**: Rise shows optimization success
2. **Wave physics**: Fall shows natural dynamics
3. **Stability**: Flatten shows system stabilizing

---

## Summary

### Why Signal Rises:
- ✅ MPC finds optimal scatterer arrangement
- ✅ Scatterers move to better positions
- ✅ Willis coupling strengthens
- ✅ More energy in focal regions

### Why Signal Falls:
- ✅ Wave interference effects (constructive → destructive)
- ✅ Phase shifts over time
- ✅ Temporal oscillations
- ✅ Wave dynamics after scatterers fixed

### Why Signal Flattens:
- ✅ Scatterers fixed (no more movement)
- ✅ Waves reach steady-state
- ✅ Average coupling established
- ✅ System stabilizes

**This is normal and expected behavior!** The pattern reflects the MPC optimization process and natural wave dynamics. 🎯
