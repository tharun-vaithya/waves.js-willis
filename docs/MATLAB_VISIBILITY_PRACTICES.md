# How the MATLAB Code Makes the Grid and Waves Visible

Summary of practices from `AcousticWillisCoupling_GBO_DO_NOT_EDIT/TotalField_pressure_*.m` for plotting the wave/pressure field so the grid and frequency are visible.

---

## 1. Grid

- **Definition**: `[X,Y] = meshgrid(-side: 0.0051:side)` — uniform 2D grid with step **0.0051** (in the same length units as the problem).
- **Domain**: `side` is either a fixed size (e.g. `0.15`) or scaled to the problem (e.g. `side = 3*R2`). So the plot domain is chosen so the wave and scatterers fit in view.
- **Resolution**: The fixed step gives enough points per wavelength to resolve the wave spatially when `k` is not too small.

---

## 2. Making the Wave Visible

### Cap the field (avoid hotspots dominating)

Before plotting, values that would blow up the color scale are clamped:

```matlab
p_max = 5;   % or 4, 1.5, etc.
vind = find(abs(p_total) > p_max);
p_total(vind) = p_max;
```

So the **color scale is not stretched** by a few large values (e.g. near scatterers). The wave oscillation in the rest of the domain stays visible.

### Explicit, symmetric color limits (`clim`)

They set the color axis to a **fixed, symmetric range** matched to the wave amplitude:

| What is plotted     | Typical `clim`   | Reason |
|---------------------|------------------|--------|
| `real(p_total)`     | `[-5 5]`, `[-1.5 1.5]`, `[-50 50]` | Symmetric so peaks and troughs are visible |
| `abs(p_total)`      | `[0 5]`, `[0 1.5]`                  | Magnitude non‑negative |
| `real(p_i)` incident| **`[-1 1]`** or `[-1.5 1.5]`        | Plane wave has amplitude 1, so real part ∈ [-1, 1] |

For the **incident plane wave** they use `clim([-1 1])` because `p_i = exp(1i*k0*(...))` has amplitude 1. That makes the wave stripes clearly visible instead of being squashed into a narrow band.

### Plot the real part (oscillation)

They use `contourf(X,Y,real(p_total))` and `contourf(X,Y,real(p_i))`. The **real part** shows the oscillating wave pattern; magnitude alone can look like smooth blobs.

### Scatterers

Inside scatterers they set the field to `p_max` (flat), then overlay **circle** and **filledCircle** so scatterers are drawn on top and don’t distort the field color scale.

---

## 3. Applying this in the Julia render

- Use **symmetric color limits** matched to your wave amplitude (e.g. **[-1, 1]** if the source amplitude is 1).
- **Clamp** the displayed field to the color range before plotting so that a few large values don’t wash out the wave (same role as MATLAB’s `p_total(vind)=p_max`).
- Our PDE state is already real (displacement), so we don’t need to take `real(...)`; just use the same clamping and colorrange ideas.

See `scripts/willis.jl` (`render!`) and `scripts/render_episode.jl` for the current defaults and optional clamping.
