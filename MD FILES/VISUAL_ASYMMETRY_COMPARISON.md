# Which Plot Shows Both Left and Right Visually?

## Quick Answer

**`willis_signal_comparison.png`** shows **BOTH left and right signals** as separate lines in one plot, making it easy to visually see asymmetry!

---

## Plot Comparison

### 🏆 **BEST: `willis_signal_comparison.png`**

**Shows:**
- ✅ **Blue line**: Left focal region signal
- ✅ **Red line**: Right focal region signal  
- ✅ **Green dashed line**: Total signal

**Why it's best for visual asymmetry:**
- ✅ **Both signals visible** side-by-side
- ✅ **Easy to see the gap** between left and right
- ✅ **Visual comparison** of magnitudes
- ✅ **See when asymmetry occurs** (when lines diverge)

**How to read asymmetry:**
- **Large gap** between blue and red = Strong asymmetry
- **Small gap** = Weak asymmetry
- **Lines overlap** = Symmetric
- **Blue higher** = Left-favored
- **Red higher** = Right-favored

---

### 🥈 **SECONDARY: `willis_cumulative_signal.png`**

**Shows:**
- ✅ **Blue line**: Cumulative left signal
- ✅ **Red line**: Cumulative right signal
- ✅ **Green dashed line**: Cumulative total

**Why it's useful:**
- ✅ **Both signals visible** side-by-side
- ✅ **Shows total accumulated** asymmetry
- ✅ **Visual comparison** of total energy

**Limitation:**
- ⚠️ Shows cumulative (total), not instantaneous asymmetry
- ⚠️ Always increases (can't see fluctuations)

---

### Other Plots (Don't Show Both Signals)

#### `willis_asymmetric_metric.png`
- Shows **difference** (left - right) as single line
- ❌ Doesn't show individual left/right signals
- ✅ Shows asymmetry magnitude directly

#### `willis_signal_ratio.png`
- Shows **ratio** (left/right) as single line
- ❌ Doesn't show individual left/right signals
- ✅ Shows relative asymmetry

---

## Visual Comparison

### `willis_signal_comparison.png`:
```
     Energy
       ↑
   High│     Blue ╱╲    ╱╲
       │        ╱  ╲  ╱  ╲
   Med │   Red ╱    ╲╱    ╲
       │      ╱            ╲
   Low │     ╱              ╲
       └────────────────────→ Time
      Both lines visible!
      Gap shows asymmetry
```

**You can see:**
- Both blue (left) and red (right) lines
- The gap between them = asymmetry
- Which one is higher = directional preference

### `willis_asymmetric_metric.png`:
```
     Difference
       ↑
   High│     ╱╲    ╱╲
       │    ╱  ╲  ╱  ╲
   Med │   ╱    ╲╱    ╲
       │  ╱            ╲
   Low │ ╱              ╲
       └──────────────────→ Time
      Single line (difference)
      Can't see individual signals
```

**You can see:**
- Only the difference (left - right)
- Magnitude of asymmetry
- ❌ Can't see individual left/right values

---

## Why Signal Comparison is Best for Visual Asymmetry

### 1. **Direct Visual Comparison**
- Both signals plotted together
- Easy to see which is higher
- Gap between lines = asymmetry magnitude

### 2. **Temporal Patterns**
- See when asymmetry occurs
- See how asymmetry changes over time
- See fluctuations in both signals

### 3. **Intuitive Understanding**
- Blue line = Left signal
- Red line = Right signal
- Gap = Asymmetry
- Simple to interpret!

### 4. **Complete Picture**
- See individual signal magnitudes
- See total signal (green line)
- See relationship between all three

---

## How to Read Asymmetry from Signal Comparison Plot

### Strong Left-Favored Asymmetry:
```
Blue line (left) is MUCH higher than red line (right)
Large gap between them
→ Strong left-favored asymmetry
```

### Strong Right-Favored Asymmetry:
```
Red line (right) is MUCH higher than blue line (left)
Large gap between them
→ Strong right-favored asymmetry
```

### Symmetric (No Asymmetry):
```
Blue and red lines overlap or are very close
Small gap between them
→ Symmetric (balanced)
```

### Changing Asymmetry:
```
Gap changes over time
Lines converge/diverge
→ Asymmetry varies over time
```

---

## Example Interpretation

### Scenario 1: Visual Asymmetry from Signal Comparison

**What you see:**
- Blue line peaks at 0.8
- Red line peaks at 0.3
- Large gap between them

**Interpretation:**
- ✅ Strong left-favored asymmetry
- ✅ Left gets ~2.7× more energy (0.8/0.3)
- ✅ Visually obvious from the plot!

### Scenario 2: Visual Symmetry from Signal Comparison

**What you see:**
- Blue and red lines overlap
- Both peak around 0.5
- Small gap between them

**Interpretation:**
- ✅ Symmetric (balanced)
- ✅ Equal energy in both regions
- ✅ Visually obvious from the plot!

---

## Comparison Table

| Plot | Shows Both Signals? | Visual Asymmetry? | Best For |
|------|---------------------|-------------------|----------|
| **Signal Comparison** | ✅ YES | ✅ YES | **Visual comparison** |
| **Cumulative Signal** | ✅ YES | ✅ YES | Total accumulated |
| **Asymmetric Metric** | ❌ NO | ⚠️ Indirect | Magnitude of asymmetry |
| **Signal Ratio** | ❌ NO | ⚠️ Indirect | Relative asymmetry |

---

## Summary

### To Show Both Left and Right Visually:

**Use: `willis_signal_comparison.png`** ✅

**Why:**
- ✅ Shows **both signals** as separate lines
- ✅ **Visual comparison** of left vs right
- ✅ **Easy to see asymmetry** (gap between lines)
- ✅ **Intuitive** (blue = left, red = right)
- ✅ **Complete picture** (shows total too)

**Alternative: `willis_cumulative_signal.png`**
- ✅ Also shows both signals
- ⚠️ But shows cumulative (total), not instantaneous

---

## Key Takeaway

**`willis_signal_comparison.png`** is THE plot for visually seeing both left and right signals together and comparing them to see asymmetry!

**What to look for:**
- **Gap between blue and red lines** = Asymmetry
- **Large gap** = Strong asymmetry
- **Small gap** = Weak asymmetry
- **Overlapping lines** = Symmetric

🎯 **This is the plot that shows both things visually in one plot!**
