# Falsification Graveyard: Rejected Naive Designs for Online Iterative DPO

All rejected designs below were evaluated over 8 online preference-optimization rounds (`sim.py`, 24 prompts × 32 responses, identical Adam `lr = 0.06`, 25 steps/round) under a realistic Goodhart proxy-vs-oracle reward gap.

## 1. Unregularized Iterative DPO with Per-Round Reference Reset (`pi_ref <- pi_{t-1}`)
- **`kind`:** `regime_inversion`
- **`strategy`:** Resample preference pairs online from $\pi_{t-1}$ each round and reset the DPO reference model $\pi_{\text{ref}}^{(t)} \leftarrow \pi_{t-1}$ ($\beta = 0.10$) without anchoring to $\pi_0$.
- **`breaks_at`:** Across 8 rounds, per-round KL increments compound into **`4.024 nats`** cumulative KL from $\pi_0$ (`4.12×` higher than `DriftGuard-IterDPO`). Proxy reward rockets to **`3.771`**, while Goodhart reward-hacking mass reaches **`54.9%`** and **true oracle reward collapses to `-0.048`** (below the unaligned baseline!). Preferred likelihood displacement drops to **`-3.906`**.
- **`salvage`:** Online resampling itself is valuable for discovering high-oracle responses; keeping a permanent $\pi_0$ anchor (`DriftGuard-IterDPO`) prevents compounding drift while preserving online exploration.
- **`closeness`:** Viable only for $T \le 2$ rounds or when the preference labeler is an exact noise-free oracle ($\hat{r} \equiv r^*$).

## 2. Fixed-Low-Beta Unbounded Online DPO (`beta = 0.02`, Anchored to `pi_0`)
- **`kind`:** `known_barrier`
- **`strategy`:** Anchor to $\pi_0$ across all 8 rounds, but use standard unbounded DPO loss $-\log\sigma(\beta \Delta_r)$ with a small fixed $\beta = 0.02$ under Adam.
- **`breaks_at`:** Because Adam normalizes gradient magnitude, shrinking $\beta$ does not shrink step size — it only widens the margin before sigmoid saturation by `10×`. Cumulative KL explodes to **`3.846 nats`**, hacking mass reaches **`37.1%`**, preferred likelihood displacement falls to **`-3.810`**, and true oracle reward degrades **`-35.4%`** below `DriftGuard-IterDPO` (`0.641` vs `0.992`).
- **`salvage`:** Replacing unbounded log-sigmoid DPO with bounded quadratic IPO margin $\frac{1}{2 \beta_t}$ + adaptive $\beta_t$ caps margin growth automatically under Adam.
- **`closeness`:** Requires early stopping at round 1–2 or increasing $\beta \ge 0.30$ (which then under-explores without adaptive scheduling).

## 3. Offline DPO on Static Round-0 Dataset (`beta = 0.20`, Unanchored Likelihood)
- **`kind`:** `false_step`
- **`strategy`:** Avoid online drift completely by training 8 epochs of standard DPO ($\beta = 0.20$) on static preference pairs sampled once from $\pi_0$.
- **`breaks_at`:** Even without online resampling, unanchored DPO pushes rejected logits down faster than it lifts preferred logits (`likelihood_displacement_monotonicity` in `proofs.lean`), driving preferred likelihood displacement to **`-4.055`** and KL drift to **`2.020 nats`** (`2.07×` higher than `DriftGuard-IterDPO`) while capping true oracle reward at `0.970` (unable to explore online high-oracle responses).
- **`salvage`:** Static $\pi_0$ samples remain useful for round-1 warmup; adding the positive-likelihood anchor $\lambda_{\text{anc}} \max(0, \log \pi_0(y_w) - \log \pi_\theta(y_w))^2$ flips displacement from `-4.055` to **`+0.959`**.
- **`closeness`:** Only competitive when the initial SFT policy $\pi_0$ already places high probability mass on all optimal responses.

## 4. Unweighted Online IPO Without Reference-Support Trust Region (`init_beta = 0.22`)
- **`kind`:** `false_step`
- **`strategy`:** Use IPO + adaptive $\beta_t$ + positive-likelihood anchor, but weight all online-sampled preference pairs equally (including low-$\pi_0$ OOD proxy winners).
- **`breaks_at`:** When $\beta_0 = 0.22$, round-1 IPO amplifies low-$\pi_0$ Goodhart traps before adaptive $\beta_t$ tightens, pushing hacking mass to **`20.7%`** and dropping final true oracle reward to **`0.604`** (`-39.1%` vs full `DriftGuard-IterDPO`), even though cumulative KL stays bounded at `1.007 nats`.
- **`salvage`:** Adding reference-support trust-region weighting $w_{\text{tr}}(y_w) = \operatorname{clip}((\pi_0(y_w) / \bar{\pi}_0)^2, 0.02, 1.0)$ cuts hacking mass nearly in half (`20.7% -> 11.7%`) and lifts true oracle reward to **`0.992`**.
- **`closeness`:** Works without trust-region weighting only when $\beta_0 \ge 0.50$ (which slows online reward discovery).
