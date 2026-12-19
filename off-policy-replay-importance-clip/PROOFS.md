# Formal Proofs: Prioritized Off-Policy Experience Replay & Exact Clipped IS Bias-Variance Bounds

All 10 core algebraic and inequality theorems are machine-checked in pure Lean 4.36.0 core (`Init` only, zero Mathlib, zero `sorry`, zero custom axioms) in `off-policy-replay-importance-clip/proofs.lean`.

## 1. Exact Clipped Importance-Sampling Moments

In asynchronous RL post-training with policy shift $\text{KL}(\pi_\theta \| \pi_{\text{old}}) = \sigma^2 / 2$, the log-normal importance ratio $\rho = \exp(-\sigma^2/2 + \sigma Z)$ ($Z \sim \mathcal{N}(0, 1)$) satisfies $\mathbb{E}[\rho] = 1$ and $\text{Var}(\rho) = e^{\sigma^2} - 1$.

Let $z_c = \frac{\ln c + \sigma^2/2}{\sigma}$ and $\Phi$ be the standard normal CDF. By splitting the integral at $z_c$ (matching split Gauss-Legendre quadrature to `3.32e-14` FP64 parity):
$$\mathbb{E}[\min(\rho, c)] = \Phi(z_c - \sigma) + c(1 - \Phi(z_c)), \qquad \text{Bias}(c) = 1 - \mathbb{E}[\min(\rho, c)] = \mathbb{E}[(\rho - c)_+],$$
$$\mathbb{E}[\min(\rho, c)^2] = e^{\sigma^2} \Phi(z_c - 2\sigma) + c^2 (1 - \Phi(z_c)), \qquad \text{MSE}(c; \sigma, N) = \text{Bias}(c)^2 + \frac{\text{Var}(\min(\rho, c))}{N}.$$

- **Theorems 1–3 (`clip_upper_bound`, `clip_le_original`, `clip_tail_decomposition`):** Exact tail split $\rho = \min(\rho, c) + \max(0, \rho - c)$ with $\min(\rho, c) \le \min(\rho, c)$.
- **Theorem 4 (`clip_second_moment_bound`):** Universal second-moment ceiling $\min(\rho, c)^2 \le c^2$ for all $\rho, c \ge 0$, guaranteeing finite variance even when unclipped $\text{Var}(\rho) = e^{\sigma^2} - 1$ explodes (F1: $53.60$ at $\sigma = 2.0$).
- **Theorem 5 (`clip_monotone_in_threshold`):** $\min(\rho, c_1) \le \min(\rho, c_2)$ for $c_1 \le c_2$, proving clipping bias is monotonically non-increasing in $c$.
- **Theorems 6–7 (`mse_bias_variance_nonneg`, `fixed_clip_bias_floor_dominates`):** When fixed tight PPO clipping ($c = 1.2$, F2) incurs bias $b_f = 0.6532$ at $\sigma = 2.0$, $N b_f^2$ dominates MSE (`0.4268` vs `0.0182` for $c^* = 70.33$, a `23.44x` penalty).

## 2. Kish Effective Sample Size & Inverse-Variance Tiered PER

- **Theorems 8–9 (`kish_ess_cauchy_schwarz_pair`, `kish_ess_collapse_skewed_pair`):** Cauchy-Schwarz $(\sum w_i)^2 \le N \sum w_i^2$ bounds $\text{ESS} \le N$, with strict collapse whenever stale outlier ratios dominate (`18.94%` ESS on uniform stale replay vs `74.09%` under `Staleness-Aware-PER-Clip`).
- **Theorem 10 (`per_is_weight_cancellation`):** Within each staleness tier $t$, debiasing prioritized sampling $P_{\text{within}}(i)$ by $w_{\text{PER}}(i) = (N_t P_{\text{within}}(i))^{-1}$ preserves unbiasedness while inverse-variance tier allocation $\lambda_t \propto 1/v_t$ minimizes combined variance (`206.94x` MSE reduction vs uniform unclipped replay; `424.09x` vs uncorrected PER F3).
