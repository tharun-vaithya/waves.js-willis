# Willis pipeline audit: episode generation → training → prediction

This document summarizes the end-to-end check of the Willis asymmetry pipeline. The goal was to confirm that logic is consistent so that “prediction ≈ 0 while ground truth oscillates” is not caused by a bug in data or training.

---

## 1. Episode generation (`data.jl` + `WillisEnv` in `willis.jl`)

- **Loop:** For each step until terminated: sample `action`, push `state(env)`, push `action`, push `tspan` (for this step), call `env(action)`, then push `env.signal`.
- **State:** `state(env)` is the current wave (channels 7 and 19 = total fields for left and right sources) and design, **before** applying the action.
- **Signal:** After `env(action)`, the full-physics integrator runs for `integration_steps`; then `env.signal` is computed as scattered energy at two focal regions (left x=10, right x=-10). So `env.signal` has shape `(2, integration_steps+1)` with row 1 = left focal, row 2 = right focal.
- **Conclusion:** `signals[k]` is the (left, right) signal **resulting from** applying `actions[k]` when the env was in `states[k]`. Alignment is correct.

---

## 2. Left–right convention

- **Env:** `focal = cat(f1, f2, dims=3)` with `f1` at x=10 (left), `f2` at x=-10 (right). `env.signal[1,:]` = left, `env.signal[2,:]` = right.
- **State:** `wave_total` is built from `u_tot` channels 7 (left) and 19 (right); channels 1:3 = left, 4:6 = right.
- **Model:** `encode_wave` uses `wave_left = wave_total[:,:,1:3,:]`, `wave_right = wave_total[:,:,4:6,:]`. `decode_signal` uses `z[:,1:5,:,:]` for left and `z[:,6:10,:,:]` for right and returns `left_signal - right_signal`.
- **Training target:** `target[1,:] - target[2,:]` (left − right).
- **Conclusion:** Left/right and “asymmetry = left − right” are consistent everywhere.

---

## 3. `prepare_data` (willis.jl)

- For window `i` to `boundary = i + (horizon - 1)`:
  - `states[i]` = state at start of window.
  - `actions[i:boundary]` = horizon actions.
  - `tspans` = `hcat(episode.tspans[i:boundary]...)` → shape `(integration_steps+1, horizon)`.
  - `signals` = `hcat(episode.signals[i:boundary]...)` → shape `(2, horizon * (integration_steps+1))`.
- So each training sample is: from `state[i]`, apply actions in order; the concatenated (left, right) over the window is the target. Conclusion: alignment of state, actions, time, and signal is correct.

---

## 4. Training target `y` vs model output layout

- **Target:** From each `target` `(2, total_time_steps)` we form asymmetry `diff = target[1,:] - target[2,:]`, reshape to `(time_steps_per_seq, horizon)` with `time_steps_per_seq = integration_steps+1`, then `flatten_repeated_last_dim(signal_matrices)` so `y` has the same layout and length as the model output.
- **Model:** For each horizon step we run the latent integrator over `t[:, i, :]` (length `integration_steps+1`). Outputs are concatenated with `flatten_repeated_last_dim` on the 5D tensor, then `decode_signal` returns `(time_steps, batch)`.
- **Length:** Both sides use `flatten_repeated_last_dim`; the number of time points is `(integration_steps+1) + (integration_steps)*(horizon-1) = integration_steps*horizon + 1`, so shapes match.
- **Order:** The same “first column then flattened rest” convention is used for both the target matrices and the model’s 5D cat, so the time ordering of `y` and the model output are consistent.
- **Conclusion:** No layout or shape bug found; target and model output are aligned.

---

## 5. Sanity check added in training

- In `train_loop` (improved_model.jl), on the **first batch of the first epoch**, we now log:
  - `size(y)`
  - `mean(|y|)`
  - `max(|y|)`
- If you run training and see `mean(|y|)` and `max(|y|)` very small or zero, the issue is in data or env. If they are clearly non-zero (e.g. 1e-4–1e-3) but the model still predicts zero, the issue is optimization/architecture (e.g. collapse to zero, or scaling of gradients).

---

## 6. Summary and likely cause of “prediction ≈ 0”

- **Episode generation:** Correct: state → action → tspan → env(action) → signal; left/right and asymmetry convention consistent.
- **prepare_data:** Correct: window alignment and concatenation of signals match the horizon and time steps.
- **Training target:** Correct: asymmetry (left − right), reshape, and `flatten_repeated_last_dim` match the model’s time layout and length.
- **Model forward / decode_signal:** Correct: same left/right and asymmetry definition as env and target.

So the pipeline logic is consistent. The fact that the model predicts ~0 while ground truth oscillates is **not** explained by a bug in this cycle; it points to:

1. **Optimization:** Model may have collapsed to predicting zero (e.g. small asymmetry scale, or bad local minimum).
2. **Scaling:** Asymmetry is ~1e-4–1e-3; scaling the asymmetry target in the loss (e.g. multiply by a constant) might help gradients.
3. **Architecture / capacity:** Latent dynamics or decoder may be underfitting the asymmetry.

**Next steps:** Run training and check the new first-batch log. If `mean(|y|)` is non-zero, consider scaling the asymmetry in the loss or adjusting learning rate/architecture.
