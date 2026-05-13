# Cumulative Signal vs Signal Comparison: Key Differences

## Overview

These two plots show **different aspects** of the same Willis coupling data:
- **Signal Comparison**: Shows **instantaneous** energy at each moment
- **Cumulative Signal**: Shows **total accumulated** energy over time

They complement each other to give a complete picture of Willis coupling performance.

---

## Plot 1: Signal Comparison (`willis_signal_comparison.png`)

### What It Shows:
**Instantaneous scattered energy** at each time point

### The Three Lines:

1. **Blue Line**: "Left Focal Region (x=10m)"
   - Scattered energy in left focal region **at each moment**
   - Shows **instantaneous power** (energy rate)

2. **Red Line**: "Right Focal Region (x=-10m)"
   - Scattered energy in right focal region **at each moment**
   - Shows **instantaneous power** (energy rate)

3. **Green Dashed Line**: "Total Signal"
   - Sum of left + right **at each moment**
   - Shows **instantaneous total power**

### Key Characteristics:
- ✅ Shows **temporal variations** (how signal changes over time)
- ✅ Reveals **peaks and valleys** (when coupling is strong/weak)
- ✅ Shows **fluctuations** and **oscillations**
- ✅ Units: **Energy** (or power)

### What You Can See:
- **Peaks**: Moments when coupling is strongest
- **Valleys**: Moments when coupling is weaker
- **Oscillations**: Wave interference patterns
- **Trends**: Whether signal increases/decreases over time
- **Balance**: Left vs Right at each moment

---

## Plot 2: Cumulative Signal (`willis_cumulative_signal.png`)

### What It Shows:
**Total accumulated scattered energy** from start to each time point

### The Three Lines:

1. **Blue Line**: "Left (cumulative)"
   - **Total energy** accumulated in left focal region
   - Running sum from start to current time

2. **Red Line**: "Right (cumulative)"
   - **Total energy** accumulated in right focal region
   - Running sum from start to current time

3. **Green Dashed Line**: "Total (cumulative)"
   - **Total energy** accumulated in both regions combined
   - Running sum of left + right

### Key Characteristics:
- ✅ Shows **overall performance** (total energy delivered)
- ✅ Always **increases** (never decreases - it's cumulative!)
- ✅ Shows **rate of accumulation** (slope = speed)
- ✅ Units: **Energy × Time** (integrated energy)

### What You Can See:
- **Slope**: How fast energy accumulates
- **Final value**: Total energy delivered over entire simulation
- **Overall trend**: Whether performance is improving
- **Balance**: Total left vs total right energy

---

## Side-by-Side Comparison

| Aspect | Signal Comparison | Cumulative Signal |
|--------|------------------|-------------------|
| **What it shows** | Instantaneous energy | Total accumulated energy |
| **Can it decrease?** | ✅ Yes (fluctuates) | ❌ No (always increases) |
| **Units** | Energy (power) | Energy × Time |
| **Shows** | Temporal variations | Overall performance |
| **Use for** | See when coupling is strong/weak | See total performance |
| **Slope meaning** | Rate of change | Rate of accumulation |
| **Final value** | Last instantaneous value | Total energy delivered |

---

## Visual Comparison

### Signal Comparison Plot:
```
     Energy
       ↑
   High│     ╱╲    ╱╲
       │    ╱  ╲  ╱  ╲
   Med │   ╱    ╲╱    ╲
       │  ╱            ╲
   Low │ ╱              ╲
       └──────────────────→ Time
      Fluctuates up and down
```

### Cumulative Signal Plot:
```
     Total Energy
       ↑
   High│        ╱
       │       ╱
   Med │      ╱
       │     ╱
   Low │    ╱
       └───────→ Time
      Always increases
```

---

## What Each Plot Tells You

### Signal Comparison Plot Tells You:

1. **When coupling is strongest**
   - Look for peaks in the signal
   - Higher peaks = stronger instantaneous coupling

2. **Temporal patterns**
   - Oscillations = wave interference
   - Trends = improving/degrading performance

3. **Balance at each moment**
   - Left vs Right comparison at specific times
   - See if asymmetry changes over time

4. **Fluctuations**
   - How much the signal varies
   - Stability of coupling

### Cumulative Signal Plot Tells You:

1. **Overall performance**
   - Total energy delivered
   - Final value = total performance

2. **Rate of accumulation**
   - Steep slope = fast energy delivery
   - Gentle slope = slow delivery

3. **Total balance**
   - Total left vs total right energy
   - Overall directional preference

4. **Efficiency**
   - How much energy accumulated over time
   - Better for comparing different designs

---

## How They Work Together

### Example Scenario:

**Signal Comparison shows:**
```
Time 0.01s: Signal = 0.5 (peak)
Time 0.015s: Signal = 0.2 (valley)
Time 0.02s: Signal = 0.6 (peak)
```

**Cumulative Signal shows:**
```
Time 0.01s: Cumulative = 0.005 (accumulated so far)
Time 0.015s: Cumulative = 0.008 (still increasing!)
Time 0.02s: Cumulative = 0.015 (total accumulated)
```

**Together they tell you:**
- ✅ Signal fluctuates (comparison plot)
- ✅ But energy still accumulates (cumulative plot)
- ✅ Overall performance is good (high cumulative)
- ✅ Even with fluctuations, net effect is positive

---

## When to Use Each Plot

### Use Signal Comparison When:
- ✅ You want to see **when** coupling is strong/weak
- ✅ You need to understand **temporal patterns**
- ✅ You want to see **fluctuations** and **oscillations**
- ✅ You're analyzing **wave interference** effects
- ✅ You need to identify **specific moments** of high/low coupling

### Use Cumulative Signal When:
- ✅ You want to see **overall performance**
- ✅ You need to **compare different designs** (total energy)
- ✅ You want to evaluate **efficiency** (energy per time)
- ✅ You're interested in **total energy delivered**
- ✅ You need to see **rate of accumulation** (slope)

---

## Real-World Analogy

### Signal Comparison = Speedometer
- Shows **current speed** at each moment
- Fluctuates: 60 mph → 65 mph → 58 mph
- Tells you **how fast** you're going **right now**

### Cumulative Signal = Odometer
- Shows **total distance** traveled
- Always increases: 100 miles → 101 miles → 102 miles
- Tells you **how far** you've traveled **total**

**Together:**
- Speedometer: "I'm going 65 mph right now"
- Odometer: "I've traveled 500 miles total"
- Both needed for complete picture!

---

## For Your MPC Analysis

### Signal Comparison Helps You:
1. **See optimization progress**
   - Are peaks getting higher over time?
   - Is signal improving?

2. **Identify problems**
   - Sudden drops = issues
   - Oscillations = interference patterns

3. **Understand dynamics**
   - How signal changes as scatterers move
   - Temporal response to MPC actions

### Cumulative Signal Helps You:
1. **Evaluate overall performance**
   - Total energy delivered = success metric
   - Compare different MPC runs

2. **See efficiency**
   - Steep slope = fast optimization
   - High final value = good performance

3. **Compare designs**
   - Which scatterer arrangement delivers more total energy?
   - Better for quantitative comparison

---

## Key Takeaways

### Signal Comparison:
- ✅ **Instantaneous** energy at each moment
- ✅ **Fluctuates** up and down
- ✅ Shows **temporal variations**
- ✅ Use to see **when** coupling is strong/weak

### Cumulative Signal:
- ✅ **Total accumulated** energy over time
- ✅ **Always increases** (never decreases)
- ✅ Shows **overall performance**
- ✅ Use to see **total** energy delivered

### Together:
- ✅ **Complete picture** of Willis coupling
- ✅ Signal Comparison = **temporal dynamics**
- ✅ Cumulative Signal = **overall performance**
- ✅ Both needed for **full analysis**

---

## Summary

| Question | Use This Plot |
|----------|---------------|
| "When is coupling strongest?" | Signal Comparison |
| "How much total energy?" | Cumulative Signal |
| "Are there oscillations?" | Signal Comparison |
| "What's the overall performance?" | Cumulative Signal |
| "How does signal change over time?" | Signal Comparison |
| "How fast is energy accumulating?" | Cumulative Signal |
| "Compare two different designs?" | Cumulative Signal |
| "See wave interference patterns?" | Signal Comparison |

**Both plots are essential** - they show different aspects of the same phenomenon and complement each other perfectly! 🎯
