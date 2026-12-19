# Mathematical Proofs: GRPO Group-Relative Advantage Normalization & Dr.GRPO Length-Bias Elimination

## 1. Exact Per-Token Length Bias in Vanilla GRPO
Vanilla GRPO defines the per-group policy gradient surrogate as:
$$L_{\text{GRPO}}(\theta) = -\frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \frac{r_i - \bar{r}_G}{\sigma_G + \epsilon} \log \pi_\theta(o_{i,t} \mid q, o_{i,<t})$$

For any two wrong responses $o_{\text{short}}, o_{\text{long}}$ in the same group with $r = 0 < \bar{r}_G$ and $|o_{\text{short}}| < |o_{\text{long}}|$, the per-token penalty magnitude satisfies:
$$\frac{|\hat{A}|}{|o_{\text{long}}|} < \frac{|\hat{A}|}{|o_{\text{short}}|} \iff |\hat{A}| \cdot |o_{\text{short}}| < |\hat{A}| \cdot |o_{\text{long}}|$$
(Machine-checked in `proofs.lean`: `grpo_wrong_trace_length_bias`). Consequently, vanilla GRPO systematically under-penalizes verbose wrong responses, inducing monotonic wrong-trace length inflation ("rambling").

## 2. Question-Difficulty Variance Inflation ($1 / \sigma_G$)
For binary verifiable rewards $r_i \sim \text{Bernoulli}(p)$, the population standard deviation is $\sigma(p) = \sqrt{p(1-p)}$, maximized at $p = 0.5$ where $\sigma^2(0.5) = 0.25$ (`bernoulli_var_max_at_half`). At extreme difficulty strata ($p = 0.1$ or $p = 0.9$), $\sigma^2(0.1) = 0.09$, so dividing by $\sigma_G$ amplifies gradient variance by $\frac{0.25}{0.09} \approx 2.78\times$ (`extreme_difficulty_variance_inflation`), destabilizing updates on easy and ultra-hard questions.

## 3. Dr.GRPO Unbiased Estimator & Zero-Variance Group Skipping
Replacing $1/|o_i|$ with constant $1/L_{\max}$ and removing $1/\sigma_G$ gives:
$$\hat{g}_{\text{DrGRPO}} = \frac{1}{G \cdot L_{\max}} \sum_{i=1}^G (r_i - \bar{r}_G) \sum_{t=1}^{|o_i|} \nabla_\theta \log \pi_\theta(o_{i,t})$$
- **Zero Length Asymmetry:** Every wrong token receives identical weight $-\bar{r}_G / (G L_{\max})$ regardless of $|o_i|$ (`drgrpo_constant_norm_length_invariance`).
- **Balanced Centered Advantages:** $\sum_{i=1}^G (r_i - \bar{r}_G) = 0$ identically (`centered_binary_advantage_balanced`).
- **Exact Zero-Variance Skipping:** Whenever all $G$ responses share reward $r$, $r_i - \bar{r}_G = 0$ identically (`zero_var_group_zero_advantage`), so skipping backward passes on these groups incurs **zero** gradient error while strictly reducing backward-pass token FLOPs (`zero_var_skip_strictly_saves_tokens`).
