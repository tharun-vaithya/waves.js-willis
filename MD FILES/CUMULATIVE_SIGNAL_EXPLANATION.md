# Cumulative Signal Plot Explanation

## File Location
`scratch/data/willis_actions=20_moving_scatterers_radius=0.5_n=45_freq=500.0/willis_analysis/willis_cumulative_signal.png`

---

## What This Plot Shows

The **Cumulative Signal Plot** shows the **total accumulated scattered energy** delivered to each focal region over the entire simulation time.

### Key Concept:
- **Instantaneous signal**: Energy at a specific moment (like a snapshot)
- **Cumulative signal**: Total energy accumulated from start to that moment (like a running total)

---

## How It's Computed

### Step-by-Step Calculation:

```julia
# 1. Get time differences
dt = diff(all_times)  # Time step between measurements

# 2. Compute cumulative sum (integration over time)
cumulative_left = cumsum(left_signal .* dt)
cumulative_right = cumsum(right_signal .* dt)
cumulative_total = cumsum(total_signal .* dt)
```

### Mathematical Formula:

```
Cumulative Signal(t) = ∫₀ᵗ Signal(τ) dτ
```

**In discrete form:**
```
Cumulative Signal[i] = Σⱼ₌₁ⁱ (Signal[j] × dt[j])
```

Where:
- `Signal[j]` = scattered energy at time step j
- `dt[j]` = time interval between measurements
- The sum accumulates from start (j=1) to current time (j=i)

---

## What Each Line Represents

### 1. Blue Line: "Left (cumulative)"
- **What**: Total accumulated energy in the **left focal region** (x = +10m)
- **Physical meaning**: How much total scattered energy has been delivered to the left focal region from the beginning of the simulation up to each time point
- **Units**: Energy × time (e.g., J·s or energy-seconds)

### 2. Red Line: "Right (cumulative)"
- **What**: Total accumulated energy in the **right focal region** (x = -10m)
- **Physical meaning**: How much total scattered energy has been delivered to the right focal region from the beginning of the simulation up to each time point
- **Units**: Energy × time

### 3. Green Dashed Line: "Total (cumulative)"
- **What**: Sum of left + right cumulative signals
- **Physical meaning**: Total accumulated energy delivered to **both** focal regions combined
- **Formula**: `cumulative_total = cumulative_left + cumulative_right`
- **Units**: Energy × time

---

## Physical Interpretation

### What "Cumulative Scattered Energy" Means:

Think of it like a **water bucket**:
- **Instantaneous signal**: How fast water is flowing into the bucket (rate)
- **Cumulative signal**: How much water is **total** in the bucket (accumulated amount)

### In Your Willis Coupling Context:

1. **Scatterers redirect waves** → Creates scattered energy
2. **Energy accumulates** in focal regions over time
3. **Cumulative signal** = Total energy delivered to focal regions

### Real-World Analogy:

**Energy Harvesting Application**:
- **Instantaneous signal**: Power being generated right now (Watts)
- **Cumulative signal**: Total energy generated so far (Joules)
- **Higher cumulative** = More energy harvested = Better performance!

---

## How to Read the Plot

### X-Axis: Time (s)
- Shows simulation time from start to end
- Your simulation: 20 actions × ~0.01s per action ≈ **0.02 seconds total**

### Y-Axis: Cumulative Scattered Energy
- Shows accumulated energy (energy × time units)
- **Higher values** = More total energy delivered
- **Steeper slope** = Faster energy accumulation

### Key Features to Look For:

#### 1. **Slope (Rate of Accumulation)**
```
Steep slope = Fast energy accumulation = Strong coupling
Gentle slope = Slow accumulation = Weak coupling
Flat line = No energy accumulation = No coupling
```

#### 2. **Final Value (Total Energy)**
```
High final value = Good overall performance
Low final value = Poor performance
```

#### 3. **Left vs Right Comparison**
```
Left > Right = Left focal region receives more energy
Right > Left = Right focal region receives more energy
Left ≈ Right = Balanced (symmetric coupling)
```

#### 4. **Total Line (Green)**
```
Shows overall performance
Higher = Better total coupling
```

---

## What Good Performance Looks Like

### ✅ **Optimal Willis Coupling**:
- **Steep initial slope**: Fast energy accumulation (scatterers quickly optimize)
- **High final value**: Large total energy delivered
- **Consistent upward trend**: Continuous energy delivery
- **Balanced left/right**: Similar cumulative values (symmetric) OR
- **Controlled asymmetry**: One side higher if directional control is desired

### ❌ **Poor Performance**:
- **Flat line**: No energy accumulation (no coupling)
- **Low final value**: Little total energy delivered
- **Gentle slope**: Slow energy accumulation

---

## Interpreting Your Specific Plot

Based on your file path: `willis_actions=20_moving_scatterers_radius=0.5_n=45_freq=500.0`

### Your Simulation Parameters:
- **20 actions**: MPC optimized scatterer positions 20 times
- **45 scatterers**: 45 scatterers in the system
- **Radius 0.5**: Each scatterer has radius 0.5m
- **Frequency 500 Hz**: Wave frequency

### What to Look For:

1. **Does the cumulative signal increase?**
   - ✅ Yes → MPC is successfully optimizing (energy is accumulating)
   - ❌ No → MPC not working effectively

2. **How steep is the slope?**
   - **Steep** → Fast optimization, strong coupling
   - **Gentle** → Slower optimization, weaker coupling

3. **What's the final value?**
   - **High** → Good total performance
   - **Low** → Poor performance

4. **Left vs Right?**
   - **Similar** → Symmetric coupling (balanced)
   - **Different** → Asymmetric coupling (directional)

5. **Total (green) line?**
   - **High** → Good overall Willis coupling
   - **Low** → Weak coupling

---

## Comparison with Other Plots

### Cumulative Signal vs Instantaneous Signal:

| Aspect | Instantaneous Signal | Cumulative Signal |
|--------|---------------------|-------------------|
| **Shows** | Energy at each moment | Total energy accumulated |
| **Units** | Energy (power) | Energy × time |
| **Interpretation** | "How much right now?" | "How much total so far?" |
| **Use** | See temporal variations | See overall performance |

### Why Both Are Important:

- **Instantaneous**: Shows **when** coupling is strong/weak
- **Cumulative**: Shows **overall** performance and efficiency

---

## Practical Applications

### 1. **Energy Harvesting**
- **Cumulative signal** = Total energy harvested
- **Higher cumulative** = More power generated
- **Steep slope** = Fast energy collection

### 2. **Performance Evaluation**
- Compare different scatterer arrangements
- Higher cumulative = Better design
- Use to optimize MPC parameters

### 3. **Efficiency Analysis**
- **Steep initial slope** = Fast optimization
- **High final value** = Good efficiency
- **Consistent growth** = Stable performance

---

## Key Takeaways

1. **Cumulative signal** = Total energy accumulated over time
2. **Steeper slope** = Faster energy accumulation = Better coupling
3. **Higher final value** = More total energy = Better performance
4. **Left vs Right** = Shows directional preference (symmetric vs asymmetric)
5. **Total line** = Overall Willis coupling performance

### For Your MPC Optimization:

- ✅ **Goal**: Maximize cumulative signal (especially total)
- ✅ **Monitor**: How fast it increases (slope)
- ✅ **Compare**: Left vs Right for directional control
- ✅ **Evaluate**: Final value for overall performance

---

## Example Interpretation

### Scenario 1: Good Performance
```
- Blue line (left): Steep upward curve, ends at high value
- Red line (right): Steep upward curve, ends at high value  
- Green line (total): Very steep, highest value
→ Strong Willis coupling, good optimization!
```

### Scenario 2: Asymmetric Coupling
```
- Blue line (left): Steep, ends at high value
- Red line (right): Gentle, ends at low value
- Green line (total): Moderate slope
→ Directional Willis coupling (left-favored)
```

### Scenario 3: Poor Performance
```
- Blue line: Flat or very gentle slope
- Red line: Flat or very gentle slope
- Green line: Low final value
→ Weak coupling, MPC not optimizing well
```

---

## Summary

The **Cumulative Signal Plot** tells you:
- ✅ **How much total energy** has been delivered to focal regions
- ✅ **How fast** energy is accumulating (slope)
- ✅ **Which focal region** receives more energy (left vs right)
- ✅ **Overall performance** of your Willis coupling system

**For your MPC work**: Higher cumulative signal = Better scatterer arrangement = Stronger Willis coupling! 🎯
