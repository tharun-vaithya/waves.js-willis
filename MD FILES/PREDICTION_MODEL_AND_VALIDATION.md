# Prediction Model for Willis Coupling and How to Check If It’s Right

## What is the “model”?

The **prediction model** in this project is a **neural surrogate** for the Willis coupling physics:

- **Class:** `ScatteredEnergyModel` with **`LatentWillisDynamics`** (in `scripts/improved_model.jl` and `scripts/willis.jl`).
- **Inputs:** Current state (wave field + design), a **sequence of actions** (scatterer designs over a horizon), and the corresponding **time spans**.
- **Output:** Predicted **Willis signal** in a reduced form: it predicts the **asymmetry** `(left_focal_signal − right_focal_signal)` over time, not the full `(2, time_steps)` left/right signals.

So the model **predicts** what the Willis coupling signal would be **without** running the full PDE solver. It is used for fast MPC (e.g. in `scripts/mpc.jl`) to choose actions that maximize the predicted signal.

## What is “ground truth”?

**Ground truth** comes from **`WillisEnv`** (the physics simulator in `scripts/willis.jl`):

- At each step it runs the full **WillisDynamics** (wave equation with two sources and scatterers).
- It computes **incident** and **total** fields, then **scattered energy** `(u_tot - u_inc)²`, then integrates over the **focal regions** (Gaussian masks at x = ±10 m).
- That gives the **Willis signal** with shape `(2, time_steps)` (left and right focal region).

So:

- **Model** = fast neural predictor of (a function of) that signal.
- **Ground truth** = signal computed by the full physics in `WillisEnv`.

## How to check whether the model is right

You check the model by comparing its **predictions** to the **ground truth** on the **same** (state, action sequence, tspan):

1. **Same inputs:** Use the same `(states, actions, tspans)` that come from real episodes (or from new runs of `WillisEnv`).
2. **Prediction:** Run `model(states, actions, tspans)` to get the predicted asymmetry time series.
3. **Ground truth:** From the same episodes, use the stored **signals** (e.g. in `WillisData`): form the asymmetry `left - right` and reshape to match the model’s output (same horizon and flattening as in training).
4. **Metrics:** Compare the two with:
   - **MSE** (mean squared error) — same loss as in training.
   - **Relative L2 error** — e.g. `norm(pred - true) / (norm(true) + ε)`.
   - **Correlation** — whether predicted and true signals go up/down together.

If MSE and relative error are low and correlation is high, the model is **consistent with the simulator** on the data you evaluated; if not, you may need more or better data, or a different architecture/training setup.

## Where this is done in the codebase

- **Training and validation loss:** In `scripts/main.jl`, the model is trained on `WillisData` (states, actions, tspans, signals). The **validation loop** in `train_loop` (in `scripts/improved_model.jl`) already computes **MSE** between predicted and true (asymmetry) signals on a validation set. So you get a **validation MSE** every epoch; that is the first “is the model right?” check.
- **Dedicated evaluation script:** `scripts/evaluate_willis.jl` loads a trained model and saved Willis episodes, runs the model on the same (state, action, tspan) as in the data, and reports **MSE**, **relative L2 error**, and **correlation** (and optionally plots predicted vs actual). Use this to “check whether the model is right” on held-out or new episodes.

## Summary

| Question | Answer |
|----------|--------|
| What is the prediction model? | Neural surrogate `ScatteredEnergyModel` + `LatentWillisDynamics` that predicts Willis signal asymmetry from (state, action sequence, tspan). |
| What is it predicting? | The **Willis coupling signal** (asymmetry between left and right focal regions over time). |
| What is “right”? | Predictions match the signal produced by the full physics (`WillisEnv`). |
| How do you check? | Compare predicted vs actual signal (same inputs) using MSE, relative error, and correlation; use validation during training and/or `evaluate_willis.jl` on saved episodes. |

Using the evaluation script (see its header for paths and usage) gives you a direct way to **check whether the model is right** on any set of Willis episodes you have stored.
