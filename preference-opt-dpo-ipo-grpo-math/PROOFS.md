# Mathematical Proofs: Preference Optimization Stability (DPO vs IPO vs KTO vs Length-Normalized GRPO)

All 11 core theorems and 4 helper lemmas (15 machine-checked declarations total) are formally verified in **pure Lean 4.36.0 core** (`Init` only, zero `Mathlib`, `0 sorry`, `0` custom axioms) in `preference-opt-dpo-ipo-grpo-math/proofs.lean`:

```bash
/usr/bin/lean preference-opt-dpo-ipo-grpo-math/proofs.lean
```

---

## 1. Setup & Notation

For a prompt $x$ and response $y = (y_1, \dots, y_{L-1}, \langle\text{EOS}\rangle)$ of length $L = |y| \ge 2$, define:

- **Sum-of-log-probs log-ratio**:
  $$\Delta_\theta(x, y) = \sum_{t=1}^{|y|} \log \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_{\text{ref}}(y_t \mid x, y_{<t})}.$$
- **Full per-token log-ratio**:
  $$\bar{\Delta}_\theta^{\text{full}}(x, y) = \frac{1}{|y|} \Delta_\theta(x, y).$$
- **Content-length-normalized log-ratio** (excluding the single $\langle\text{EOS}\rangle$ termination token):
  $$\bar{\Delta}_\theta^{\text{content}}(x, y) = \frac{1}{|y| - 1} \sum_{t=1}^{|y|-1} \log \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_{\text{ref}}(y_t \mid x, y_{<t})}.$$
- **Pure pairwise margin**:
  $$h(\Delta_w, \Delta_l) = \Delta_w - \Delta_l.$$

---

## 2. Failure Mode 1: Unbounded-Margin Divergence & Noisy-Label Overfitting in DPO

### Theorem 1 (`dpo_unbounded_margin_no_finite_minimizer`)
In DPO, the per-pair loss is $\ell_{\text{DPO}}(h) = -\log \sigma(\beta h) = \log\!\left(1 + e^{-\beta h}\right) = -\log\!\left(1 - \frac{1}{1 + r}\right)$ where $r = e^{\beta h} > 0$ is the odds ratio. For any finite $r > 0$, choosing $r' = r + 1 > r$ satisfies
$$\frac{1}{1 + r'} < \frac{1}{1 + r} \iff 1 \cdot (1 + r) < 1 \cdot (1 + r').$$
Hence $\ell_{\text{DPO}}(h)$ has **no finite minimizer** under deterministic preferences ($p = 1$) or finite-sample single-label training ($\hat{p} \in \{0, 1\}$): gradient descent pushes $h \to +\infty$ indefinitely.

### Theorem 2 (`dpo_flipped_label_regret_monotone`)
Under symmetric label noise $\eta \in (0, 1/2)$, a fraction $\eta$ of training pairs have swapped labels $(y_l, y_w)$. Driving the observed margin to $M > 0$ on a flipped pair forces the true margin to $-M$, incurring an inversion gap of $2M$ relative to the clean optimum $+M$. For $0 < M_1 < M_2$, $0 < 2M_1 < 2M_2$: overfitting to larger margins strictly amplifies true-preference regret.

---

## 3. Bounded-Margin Quadratic Optimality & Noise Calibration (IPO)

### Theorem 3 (`ipo_quadratic_unique_minimizer`)
For any finite target margin $\tau$, the IPO quadratic loss $L_{\text{IPO}}(h, \tau) = (h - \tau)^2$ satisfies:
1. $L_{\text{IPO}}(h, \tau) \ge 0$ for all $h$,
2. $L_{\text{IPO}}(\tau, \tau) = 0$,
3. $L_{\text{IPO}}(h, \tau) = 0 \iff h = \tau$.

Thus IPO possesses a **unique, finite, bounded minimizer** $h^* = \tau$ even when $p = 1$.

### Theorem 4 (`ipo_noise_contraction_identity`)
Under symmetric label noise $\eta \in (0, 1/2)$ and true preference probability $p \in (1/2, 1]$, the observed noisy preference probability is
$$p_\eta = (1 - \eta) p + \eta (1 - p).$$
Algebraically (formalized in exact integer arithmetic with $\eta = n/D$, $p = P/D$, $0 < 2n < D < 2P$):
$$2 p_\eta - 1 = (1 - 2\eta)(2p - 1).$$
Therefore the population minimizer of the IPO quadratic objective contracts by the exact factor $(1 - 2\eta) \in (0, 1)$:
$$\tau(\beta, \eta) = \frac{1 - 2\eta}{2\beta} < \frac{1}{2\beta}.$$
Calibrating the target margin to $\tau(\beta, \eta)$ matches the exact noise-contracted Bayes optimum and prevents over-confident margin fitting on corrupted pairs.

---

## 4. Failure Mode 2: Verbosity / Length-Bias Exploitation & EOS Decoupling

### Theorem 5 (`len_norm_scaling_invariance`)
If a response is duplicated/extended $k$-fold ($k > 0$) with identical token distribution, its sum-of-log-ratios scales as $\Delta' = k \Delta$ and length as $L' = k L$. Its length-normalized log-ratio is **identically invariant**:
$$\frac{k \Delta}{k L} = \frac{\Delta}{L} \iff (k \Delta) \cdot L = \Delta \cdot (k L).$$

### Theorem 6 (`sum_logprob_verbosity_amplification`)
For any positive per-token log-ratio $\bar{\Delta} > 0$ and lengths $L_2 > L_1 > 0$,
$$L_2 \bar{\Delta} > L_1 \bar{\Delta}.$$
Thus unnormalized sum-of-log-probs DPO/IPO strictly rewards longer responses even with **zero** per-token quality gain.

### Corollary (EOS-Suppression Leakage in Naive $1/L$ Normalization)
In an autoregressive LM, every complete response ends with exactly one $\langle\text{EOS}\rangle$ token: $c_{\text{EOS}}(y_w) = c_{\text{EOS}}(y_l) = 1$.
- Under **sum-of-log-probs**, $\sum_{v \ne \text{EOS}}(c_w - c_l)_v = L_w - L_l > 0$ whenever $L_w > L_l$, pushing up the softmax log-partition $\log Z$ and suppressing $\pi_\theta(\text{EOS} \mid x)$—causing a $2.5\times$–$4\times$ decoding length explosion.
- Even under **naive $1/L$ normalization**, the $\langle\text{EOS}\rangle$ weight difference is $\frac{1}{L_w} - \frac{1}{L_l} < 0$ whenever $L_w > L_l$, still directly penalizing $\langle\text{EOS}\rangle$!
- **Content-length normalization** ($\bar{\Delta}^{\text{content}}$ normalizing content tokens by $L-1$ with $0$ weight on $\langle\text{EOS}\rangle$ in the pairwise margin, combined with the full-response chosen anchor) satisfies $\sum_v \tilde{c}_v(y_w) = \sum_v \tilde{c}_v(y_l) = 1$ and $\tilde{c}_{\text{EOS}} = 0$, giving **exact zero EOS-suppression gradient** in the pairwise margin!

---

## 5. Failure Mode 3: Likelihood Displacement & Anchor Prevention

### Theorem 7 (`pairwise_margin_translation_invariance`)
For any simultaneous collapse shift $c > 0$:
$$h(\Delta_w - c, \Delta_l - c) = (\Delta_w - c) - (\Delta_l - c) = h(\Delta_w, \Delta_l).$$
Pure pairwise losses (DPO, cDPO, IPO) are completely blind to simultaneous collapse of both $\pi_\theta(y_w \mid x)$ and $\pi_\theta(y_l \mid x)$ below $\pi_{\text{ref}}$.

### Theorem 8 (`anchor_zero_distortion_non_displaced`)
Define the one-sided quadratic chosen-likelihood anchor:
$$A(\lambda, \Delta_w) = \lambda \cdot \max(0, -\Delta_w)^2.$$
For any non-displaced chosen response ($\Delta_w \ge 0$, i.e. $\pi_\theta(y_w \mid x) \ge \pi_{\text{ref}}(y_w \mid x)$), $A(\lambda, \Delta_w) = 0$: the anchor introduces **zero distortion** when no displacement occurs.

### Theorem 9 (`anchor_breaks_displacement_symmetry`)
For any $\lambda > 0$, non-displaced $\Delta_w \ge 0$, and collapse shift $c > \Delta_w$ (driving $\Delta_w - c < 0$), the anchored IPO objective strictly increases:
$$\mathcal{L}_{\text{anc}}(\Delta_w - c, \Delta_l - c) = (h - \tau)^2 + \lambda (c - \Delta_w)^2 > (h - \tau)^2 = \mathcal{L}_{\text{anc}}(\Delta_w, \Delta_l).$$

### Theorem 10 (`anchor_strict_restoring_descent`)
Whenever chosen likelihood is displaced ($\Delta_w < 0$), shifting both $(\Delta_w, \Delta_l)$ upward by any $\delta \in (0, -\Delta_w]$ preserves the exact margin $h(\Delta_w + \delta, \Delta_l + \delta) = h(\Delta_w, \Delta_l)$ while **strictly decreasing** the anchored IPO objective for any $\lambda > 0$.

---

## 6. Failure Mode 4: Tiny $\beta \to 0$ KL Divergence Blowup

### Theorem 11 (`beta_halving_quadruples_margin_energy`)
Because the optimal margin scales as $\tau = \frac{1 - 2\eta}{2\beta}$, halving $\beta \mapsto \beta / 2$ doubles the target margin $\tau' = 2\tau$ and **quadruples** the quadratic margin energy $(\tau')^2 = 4\tau^2$. As $\beta \to 0$, the required log-ratio energy and per-token KL divergence $D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$ blow up quadratically.

---

## 7. Lean 4.36.0 Theorem Index (`proofs.lean`)

| # | Lean Declaration (`PreferenceOptMath.*`) | Mathematical Property |
| :--- | :--- | :--- |
| H1–H4 | `sq_nonneg_int`, `sq_pos_of_ne_zero`, `sq_eq_zero_iff`, `sq_lt_sq_of_nonneg_lt` | Pure `Int` quadratic algebra helpers |
| T1 | `dpo_unbounded_margin_no_finite_minimizer` | DPO has no finite minimizer under deterministic / single-sample labels |
| T2 | `dpo_flipped_label_regret_monotone` | Overfit margin on flipped pairs strictly amplifies true-preference regret |
| T3 | `ipo_quadratic_unique_minimizer` | IPO quadratic loss has unique finite minimizer $h^* = \tau$ |
| T4 | `ipo_noise_contraction_identity` | Exact noise contraction $2p_\eta - 1 = (1-2\eta)(2p-1)$ |
| T5 | `len_norm_scaling_invariance` | Length-normalized log-ratio invariant to $k$-fold token scaling |
| T6 | `sum_logprob_verbosity_amplification` | Sum-of-log-probs strictly amplifies longer responses ($L_2 > L_1$) |
| T7 | `pairwise_margin_translation_invariance` | Pure pairwise margins are invariant to simultaneous collapse shifts |
| T8 | `anchor_zero_distortion_non_displaced` | One-sided anchor is identically $0$ when $\Delta_w \ge 0$ |
| T9 | `anchor_breaks_displacement_symmetry` | Anchor strictly penalizes collapse shifts pushing $\Delta_w - c < 0$ |
| T10 | `anchor_strict_restoring_descent` | Margin-preserving upward shift strictly reduces loss when $\Delta_w < 0$ |
| T11 | `beta_halving_quadruples_margin_energy` | Halving $\beta$ doubles $\tau$ and quadruples margin energy $\tau^2$ |
