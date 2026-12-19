# Falsification Graveyard: Rejected Naive LR Scheduling & Continual Pretraining Designs

All quantitative failure modes below are deterministically reproduced by `sim.py` (multi-mode river-valley dynamics across `1T -> 2T -> 4T` extensions) and verified by `verify.py`.

## 1. Fixed-Horizon Cosine Re-Runs (`fixed_horizon_cosine`)
- **Failure Kind:** `overhead_exceeds_gain`
- **Strategy:** Train independent Cosine schedules from scratch whenever the token horizon expands (`1T`, then `2T`, then `4T`).
- **Breaks At:** Multi-stage continual pretraining ladders (`1T -> 2T -> 4T`): total compute reaches **`7.00T` tokens** vs `WSD-BranchOpt`'s **`4.30T` tokens** (**`2.70T` tokens wasted = `38.57%` excess compute**, `1.63x` more expensive), while also delivering worse terminal loss (`2.19322` vs `2.11700` at 4T) because Cosine decays LR too early during the main exploration phase.
- **Salvage:** Smooth terminal annealing in the final 10% of steps.
- **Closeness:** Competitive only for single-shot fixed-horizon runs where no future continuation is ever planned.

## 2. Cyclic Restart / Cosine Re-Warmup (`cyclic_restart`)
- **Failure Kind:** `counterexample`
- **Strategy:** Continue training from a fully decayed `1T` or `2T` Cosine checkpoint by re-warming the LR back up to $\eta_{\max}$ and decaying again (`4.00T` total tokens).
- **Breaks At:** Every continuation stage (`2T` and `4T`): re-heating from $\eta_{\min}$ to $\eta_{\max}$ injects valley-wall variance shock and representation drift while compounding lost cumulative LR area from prior cosine tails, degrading loss to **`2.35548` @ 2T** (`+0.113` nats worse than `WSD-BranchOpt`) and **`2.22048` @ 4T** (`+0.103` nats worse than `WSD-BranchOpt`, even worse than scratch Cosine's `2.19322`!).
- **Salvage:** Avoids full scratch token cost (`4.00T`).
- **Closeness:** Fixed completely by branching off an **un-decayed** stable plateau checkpoint (`WSD-BranchOpt`, `wsd_plateau_horizon_independence`).

## 3. Too-Short 1% Cooldown (`too_short_1pct_decay`, $\rho_{\text{decay}} = 0.01$)
- **Failure Kind:** `counterexample`
- **Strategy:** Maximize plateau length (`99%` of tokens) and anneal LR over only the final `1%` of steps to minimize branch cost (`4.03T` total).
- **Breaks At:** $\rho_{\text{decay}} = 1\%$: slow valley-wall curvature modes ($\lambda \in [0.006, 0.018]$) cannot relax within $0.01 T$ steps (`too_short_decay_residual_lower_bound`), leaving **`2.66x` higher valley-wall residual** (`0.07154` vs `0.02692` at 4T) and a permanent **`+0.037` nats** loss gap (`2.15407` vs `2.11700` at 4T).
- **Salvage:** Maximizes river-direction cumulative LR area (`river_loss = 0.43253`).
- **Closeness:** Requires $\rho_{\text{decay}} \in [0.10, 0.15]$ with `1 - sqrt` cooldown to fully anneal slow valley modes.

## 4. Over-Long 50% Decay (`rho_decay = 0.50`)
- **Failure Kind:** `regime_inversion`
- **Strategy:** Spend half of training (`50%` of tokens) decaying LR to minimize terminal variance.
- **Breaks At:** $\rho_{\text{decay}} = 50\%$ at 4T: suppresses cumulative LR area $S(T)$ along the slow river direction, increasing `river_loss` by **`+0.050` nats** (`0.49094` vs `0.44127` at `10%`), which overwhelms the small valley-variance savings (`0.01281` vs `0.02692`) and degrades total loss from **`2.11819`** to **`2.15375`** — while also destroying continual branching efficiency (`D1 + D2 = 1.5T` wasted!).
- **Salvage:** Ultra-low terminal valley variance (`0.01281`).
- **Closeness:** Keep $\rho_{\text{decay}} = 10\%$ (`1 - sqrt` shape) at the U-shaped bias-variance optimum.
