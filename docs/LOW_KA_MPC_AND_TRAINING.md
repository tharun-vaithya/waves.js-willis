# Low Ka: Can It Capture the Difference Between MPC and Training?

Short answer: **yes**, low Ka can still capture the difference between MPC-optimized designs and the trained model, as long as (1) the simulation is long enough and (2) you train and run MPC on the same Ka.

---

## What the model and MPC use

- **Training target**: Willis **signal** (left and right focal scattered energy over time). The model is trained to predict **asymmetry** = left − right (see `improved_model.jl`: target is `target[1,:] .- target[2,:]`). Loss is MSE on that asymmetry.
- **MPC**: Uses the same model to score candidate actions; it **maximizes** total asymmetry over the horizon (`sum(pred_signal, dims=1)` in `mpc.jl`). So MPC picks the design the model says gives the highest asymmetry.
- **Ground truth**: The real Willis signal comes from the PDE: scattered energy `(u_tot - u_inc)^2` integrated over left and right focal regions (`willis.jl`). That signal is **design-dependent** at any Ka (scatterer positions change the interference pattern).

So the quantity that both training and MPC care about is **design-dependent** even at low Ka.

---

## Why low Ka can still show a gap

1. **Physics**: At low Ka the scattered field is weaker (long wavelength), but the **relative** difference between designs (good vs bad positions) is still there. So asymmetry still varies with design; MPC can still prefer some designs over others, and the model can learn that mapping.
2. **Temporal content**: With `integration_steps` set from `min_cycles` in `data.jl`, the episode spans several wave periods. So the signal has enough time steps and structure for the model to learn and for MPC to exploit.
3. **Same Ka everywhere**: You must **generate data**, **train**, and **run MPC** all at the same Ka (and same `freq`). Then the model is calibrated to that regime and MPC’s predictions are meaningful.

---

## Caveats at low Ka

- **Smaller signal magnitude**: Scattering is weaker, so |left − right| may be smaller. That can mean:
  - **Training**: Gradients can be smaller; you may need more epochs or a slightly higher learning rate. The first-batch log in training (`mean(|y|)`, `max(|y|)`) will show if targets are very small.
  - **MPC vs random**: The **gap** (MPC total asymmetry minus random policy total asymmetry) may be smaller in absolute terms, but the **relative** improvement (e.g. MPC / random) can still be clear.
- **Evaluation**: Use `evaluate_willis.jl` on low-Ka validation episodes to check prediction quality (MSE, correlation). If the model predicts well, MPC will reflect that.

---

## Quick check

After training on low-Ka data (e.g. Ka=0.05):

1. **Evaluate**: Run `evaluate_willis.jl` with the same dataset and model; check that predicted vs true asymmetry has reasonable MSE and correlation.
2. **Compare policies**: Run a few episodes with **MPC** and a few with **random** policy on the same env; compare total reward (sum of env.signal). If MPC consistently gives higher total signal, low Ka is capturing the difference.

So: **low Ka can capture the difference between MPC and train**, provided you use enough integration steps (already handled by `min_cycles` in `data.jl`), train and run MPC at that Ka, and optionally verify with the evaluation script and MPC-vs-random reward comparison.
