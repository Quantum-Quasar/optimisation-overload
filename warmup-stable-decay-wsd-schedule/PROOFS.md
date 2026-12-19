# Formal Proofs: `warmup-stable-decay-wsd-schedule`

All 9 theorems are machine-checked in pure Lean 4.36.0 (`Init` only, zero Mathlib, 0 `sorry`, 0 custom axioms) in `warmup-stable-decay-wsd-schedule/proofs.lean`.

## 1. Exact Multi-Horizon Compute Reuse Accounting
Consider $M = 4$ geometric downstream horizons $T, 2T, 4T, 8T$ (e.g., $200, 400, 800, 1600$ steps, analogous to 1T, 2T, 4T, 8T tokens):
- **Independent Cosine (`cosine_geom4_sum`):** Each horizon requires an independent run from step 0, totaling $T + 2T + 4T + 8T = 15T$ (`3000` steps at $T=200$).
- **WSD Checkpoint Branching (`wsdGeom4Compute`):** With cooldown fraction $\alpha = \text{num}/\text{den}$, a single shared stable trunk runs up to $(1-\alpha) \cdot 8T$, and each horizon $T_i$ branches off a cooldown tail of length $\alpha T_i$:
  $$C_{\text{WSD}}(T, \alpha) = (1 - \alpha) \cdot 8T + \alpha \cdot 15T = (8 + 7\alpha) T.$$
- **Verified Savings Bounds (`wsd_15pct_exact_at_200`, `wsd_15pct_saves_39pct`, `wsd_10pct_saves_42pct`, `wsd_dominates_cosine_general`):**
  - At $\alpha = 0.20$: $C_{\text{WSD}} = 9.4 T = 1880$ vs $3000$ (**37.33%** compute saved).
  - At $\alpha = 0.15$: $C_{\text{WSD}} = 9.05 T = 1810$ vs $3000$ (**39.67%** compute saved).
  - At $\alpha = 0.10$: $C_{\text{WSD}} = 8.7 T = 1740$ vs $3000$ (**42.00%** compute saved).
- **Monotonicity (`wsd_compute_monotone_in_decay`, `prefix_branch_monotone`):** Total branching compute increases monotonically with $\alpha$, and every earlier horizon $T_1 \le T_2$ branches from a prefix of the same stable trunk.

## 2. Why Constant LR Fails & Why Cooldown Beats Cosine
- **Positive Noise Floor (`constant_lr_noise_floor_pos`):** Keeping $\eta(t) = \eta_{\max} > 0$ with gradient noise variance $v > 0$ retains a strictly positive steady-state variance $\propto \eta_{\max} v > 0$, causing `Constant-LR-NoDecay` to stall at `1.825x` Cosine loss (`0.006258` vs `0.001862` at $T=1600$).
- **Higher Integrated Learning Rate:** WSD maintains $\eta_{\max}$ over $80\%\text{–}85\%$ of each horizon (integrating $\sim 0.87 \eta_{\max} T$ vs Cosine's $0.50 \eta_{\max} T$), accelerating decay of slow power-law eigenmodes before the $1-\sqrt{\tau}$ cooldown (and optional EMA) damps the noise floor.
