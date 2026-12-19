# Ledger: Online Non-Stationary Multi-Domain Pretraining Data-Mixing Bandits
- **Directory:** `curriculum-data-mixing-online-bandit/`
- **Audit Section(s):** Wave 32 — Online Non-Stationary Data-Mixing Bandits
- **Verification Contract:** `python3 curriculum-data-mixing-online-bandit/verify.py` (`PASS`) + `/usr/bin/lean curriculum-data-mixing-online-bandit/proofs.lean` (`PASS`, 9 theorems, 0 `sorry`) + `pytest -q curriculum-data-mixing-online-bandit/` (`PASS`, 5 tests)
- **Last Updated:** Wave 32 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Discounted-EXP3-MirrorDescent`** ($\gamma=0.88$ Entropic Mirror Descent + $w_{\min}=0.03$) | `[PROMISING]` | Dynamic regret **`9.38`** (**6.98x** lower than Stationary EXP3 `65.51`, **9.84x** vs Static Uniform `92.30`, **11.33x** vs Static DoReMi `106.27`); Phase-2 regret **`6.91`** (**7.28x** lower); `3.34%` min share. | Exact simplex parity (`<1e-12`); deterministic paired-noise sim + Lean 4 theorems 1, 2, 8, 9. | Requires tuning $\gamma$ to shift timescale ($\gamma \approx 0.85\text{–}0.95$) and $w_{\min} > 0$. |
| **`SlidingWindow-UCB-ScalingMix`** ($W=24$ Sliding-Window UCB + Entropic Projection) | `[PROMISING]` | Dynamic regret **`10.72`** (**6.11x** lower than Stationary EXP3, **8.61x** vs Static Uniform); Phase-2 regret **`9.39`** (**5.36x** lower); `3.20%` min share; `2.69` worst-domain loss. | Exact finite-memory forgetting proof in Lean 4 (Theorem 5); deterministic paired-noise sim. | Window $W$ trades off variance (small $W$) vs post-shift adaptation lag (large $W$). |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | 9 theorems verified with 0 `sorry`, 0 custom axioms, 0 warnings (`Init` only). | Machine-checked exact `Nat` arithmetic. | Covers simplex conservation, starvation prevention, power-law decay, forgetting, and regret bounds. |
| **`Stationary-Undiscounted-EXP3`** (Dead End D1: Undiscounted Cumulative + $1/\sqrt{t}$ Decay) | `[NOT PROMISING]` | Dynamic regret `65.51` (**6.98x worse**); Phase-2 regret `50.28` (**7.28x worse** than Discounted Mirror Descent). | Deterministic paired-noise sim + Lean 4 Theorem 6. | Breaks because undiscounted Phase-1 cumulative scores dominate post-shift updates. |
| **`Greedy-Argmax-ZeroExplore`** (Dead End D2: Pure Greedy Argmax, $w_{\min}=0$) | `[NOT PROMISING]` | Starves domains to **0.056%** share; dynamic regret `78.07` (**8.32x worse**); Phase-2 regret `84.08` (**12.17x worse**); worst-domain loss blows up to **`3.75`** (vs `2.67`). | Deterministic paired-noise sim + Lean 4 Theorem 7. | Breaks under bandit feedback: zero-weight arms never produce observations after Phase 1. |

## Reusable Verified Primitives (For Other Problems)
- **`Floor-Constrained Entropic Simplex Projection`** (`project_simplex_with_floor` in `curriculum-data-mixing-online-bandit/simulator.py` & `simplex_floor_mass_conservation`, `exploration_floor_prevents_starvation` in `proofs.lean`): Guarantees $\sum w_k = 1$ and $w_k \ge w_{\min} > 0$ with zero starvation.
- **`Finite-Memory Sliding-Window Forgetting Bound`** (`sliding_window_forgets_stale_history` in `proofs.lean`): Exact $W$-step forgetting guarantee for any non-stationary online controller.
- **`Discounted Geometric Contraction Lemma`** (`discounted_decay_strictly_shrinks` in `proofs.lean`): Exact integer proof that $\gamma < 1$ strictly decays stale reward mass.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `regime_inversion`
  - **`strategy`:** `Stationary-Undiscounted-EXP3` — accumulate undiscounted per-domain marginal rewards across all steps with $1/\sqrt{t}$ decaying mirror-descent step size.
  - **`breaks_at`:** Mid-training curriculum shift at $t = 100$ (Web saturates from `0.88 -> 0.14`, Math surges from `0.22 -> 0.94`): 100 steps of stale Phase-1 Web mass pin the mix to stale weights, producing `50.28` Phase-2 regret (**7.28x worse** than Discounted Mirror Descent).
  - **`salvage`:** Replacing cumulative sums with exponential discounting ($\gamma = 0.88$) or a finite sliding window ($W = 24$) cuts Phase-2 regret from `50.28` to `6.91`–`9.39`.
  - **`closeness`:** Only optimal in strictly stationary environments ($V_T = 0$) where domain marginal gains never cross over.

- **`kind`:** `counterexample`
  - **`strategy`:** `Greedy-Argmax-ZeroExplore` — allocate 100% of tokens to $\arg\max_k \hat{r}_k$ with zero exploration floor ($w_{\min} = 0$).
  - **`breaks_at`:** Step $t = 1$ onward under bandit feedback: locking onto Phase-1 leader (Web) sets $w_k = 0$ for Math/Code, yielding 0 observations when Phase 2 arrives; min token share collapses to `0.056%`, Phase-2 regret explodes to `84.08` (**12.17x worse**), and worst-domain loss rises to `3.75`.
  - **`salvage`:** Enforcing even a small exploration floor ($w_{\min} = 0.03$) eliminates starvation and enables immediate shift detection.
  - **`closeness`:** Only works under full-information (non-bandit) oracle feedback where all $K$ domains are evaluated on a separate probe set every step.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Online adaptive $\gamma(t)$ / window $W(t)$ controlled by Page-Hinkley change-point detection on validation loss slopes.
- [ ] Jointly optimizing data-mixing weights with learning-rate cooldown schedules in late-stage pretraining.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 32 / Online Data Mixing:** `[Empirical Note — Promising]` `Discounted-EXP3-MirrorDescent` and `SlidingWindow-UCB-ScalingMix` (`curriculum-data-mixing-online-bandit/`) slash non-stationary dynamic regret **6.11x–6.98x** vs stationary EXP3 (`9.38`/`10.72` vs `65.51`) and **9.84x–11.33x** vs static Uniform/DoReMi mixes while guaranteeing zero domain starvation ($\ge 3.2\%$ min share), backed by 9 Lean 4.36.0 theorems.
- **Wave 32 / Online Data Mixing:** `[Empirical Note — Not Promising / Falsified]` Stationary undiscounted EXP3 suffers 7.28x higher post-shift regret (`50.28` vs `6.91`), and zero-exploration greedy argmax collapses non-leader domains to `0.056%` share (`3.75` worst-domain loss).
