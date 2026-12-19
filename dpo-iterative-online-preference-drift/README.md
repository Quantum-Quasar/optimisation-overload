# `dpo-iterative-online-preference-drift`: Online Iterative DPO/IPO Regularization (`DriftGuard-IterDPO`)

Formal and empirical study of **multi-round online preference drift, Goodhart reward over-optimization, and likelihood displacement** across 8 online DPO/IPO rounds.

## Algorithm (`DriftGuard-IterDPO`)

`DriftGuard-IterDPO` stabilizes multi-round online preference optimization by combining four mechanisms anchored permanently to the initial reference policy $\pi_0$:
1. **Bounded IPO Quadratic Margin Loss:** $\mathcal{L}_{\text{IPO}}(\theta; \beta_t) = (\Delta_r(\theta) - \frac{1}{2\beta_t})^2$, preventing unbounded log-ratio divergence under Adam.
2. **Cumulative-KL Adaptive $\beta_t$ Controller:** Updates $\beta_{t+1} = \operatorname{clip}(\beta_t \exp(\eta_\beta (D_t - D_{\text{target}})/D_{\text{target}}),\, \beta_{\min},\, \beta_{\max})$ from exact cumulative KL $D_t = \operatorname{KL}(\pi_t \| \pi_0)$ alongside an explicit adaptive-$\beta$ KL regularizer.
3. **Asymmetric Positive-Likelihood Anchor:** $\lambda_{\text{anc}} \max(0, \log \pi_0(y_w) - \log \pi_\theta(y_w))^2$ eliminates negative likelihood displacement on preferred responses.
4. **Reference-Support Trust-Region Weighting:** Down-weights out-of-distribution low-$\pi_0$ proxy-hacking winners via $w_{\text{tr}}(y_w) = \operatorname{clip}((\pi_0(y_w)/\bar{\pi}_0)^2, 0.02, 1.0)$.

## Lean 4 Formal Theorem Inventory (`proofs.lean`)

**11 machine-checked theorems** in pure Lean 4 core (`Init` only — zero `Mathlib`, zero `sorry`, zero custom axioms):
1. `dpo_implicit_reward_margin_identity`: Exact partition-function cancellation in $r_\theta(y_w) - r_\theta(y_l)$
2. `dpo_margin_shift_invariance`: Exact invariance of DPO margin under constant prompt-logit shifts
3. `multi_round_kl_drift_upper_bound`: Cumulative $T$-round KL drift upper bound $\le T \cdot \delta_{\max}$
4. `unregularized_reset_drift_lower_bound`: Linear drift lower bound $\ge T \cdot \delta_{\min}$ under per-round reference reset
5. `likelihood_displacement_monotonicity`: Proof that unanchored DPO increases margin while strictly decreasing $\log \pi_\theta(y_w)$
6. `positive_anchor_prevents_displacement`: Proof that positive-likelihood anchoring preserves margin gain with $\Delta \log \pi_\theta(y_w) \ge 0$
7. `ipo_target_margin_antitone_in_beta`: Strict antitonicity of IPO target margin $1 / (2 \beta)$ in $\beta$
8. `adaptive_beta_clip_stability`: Clamped adaptive $\beta_t \in [\beta_{\min}, \beta_{\max}]$ stability invariant
9. `adaptive_beta_monotone_in_overshoot`: Monotone tightening of clipped $\beta_t$ under KL overshoot
10. `goodhart_overoptimization_collapse`: Quadratic KL-drift Goodhart collapse crossover ($g < h k \implies g k < h k^2$)
11. `goodhart_guarded_positive_oracle_gain`: Guarded drift ($2 h k \le g$) guarantees positive net oracle reward gain

## Verified 8-Round Metrics (`sim.py`, 24 Prompts × 32 Actions, Adam `lr=0.06`)

| Method | Final True Oracle Reward | Final Proxy Reward | Final $\operatorname{KL}(\pi_8 \| \pi_0)$ | Max KL | Preferred $\Delta \log \pi(y_w)$ | Hack Mass |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Offline DPO ($\beta=0.20$) | `0.970` | `1.417` | `2.020` | `2.020` | `-4.055` | `6.7%` |
| Unregularized Iter-DPO (Ref-Reset) | `-0.048` | `3.771` | `4.024` | `4.024` | `-3.906` | `54.9%` |
| Fixed-Low-Beta DPO ($\beta=0.02$) | `0.641` | `3.215` | `3.846` | `3.846` | `-3.810` | `37.1%` |
| **`DriftGuard-IterDPO`** | **`0.992`** | `1.793` | **`0.976`** | **`1.471`** | **`+0.959`** | **`11.7%`** |

Exact numerical parity: DPO margin identity error **`5.55e-17`**, logit-shift invariance error **`2.22e-16`**.

## Reproduction Commands

```bash
cd dpo-iterative-online-preference-drift
python3 verify.py
python3 -m pytest -q
/home/spark/.elan/bin/lean proofs.lean
```
