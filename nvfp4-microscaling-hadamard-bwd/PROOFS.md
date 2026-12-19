# Mathematical Proofs: NVFP4 E2M1 Microscaling + Randomized Hadamard Backward Pass

All 10 core theorems are machine-checked in pure Lean 4.36.0 (`proofs.lean`, `Init` only, 0 `sorry`, 0 custom axioms).

## 1. Bit-Budget & Compression Ratios
- **NVFP4 (block=16, E2M1 + FP8 E4M3 scale):** $16 \times 4 + 8 = 72$ bits per 16 elements ($4.5$ bits/elem).
- **Compression vs BF16:** $256 / 72 = 32 / 9 \approx 3.556\times$ (`nvfp4_bf16_exact_ratio`, `nvfp4_vs_bf16_compression_bound`).
- **Overhead vs MXFP4 (block=32, UE8M0):** $144 - 136 = 8$ bits per 32 elements ($+5.88\%$), buying 3 mantissa bits in the block scale (`nvfp4_vs_mxfp4_32elem_overhead`).

## 2. Unbiased Stochastic Rounding & Tight Variance Bound
For $x \in [q_0, q_1]$ on the E2M1 grid $\{0, 0.5, 1, 1.5, 2, 3, 4, 6\}$, stochastic rounding sets $Q_{\text{SR}}(x) = q_1$ with probability $p = \frac{x - q_0}{q_1 - q_0}$ and $q_0$ with probability $1 - p$.
- **Exact Unbiasedness (`sr_exact_unbiasedness`):**
  $$(q_1 - x) q_0 + (x - q_0) q_1 = (q_1 - q_0) x \implies \mathbb{E}[Q_{\text{SR}}(x)] = x.$$
- **Variance Bound (`sr_variance_upper_bound`):**
  $$\text{Var}(Q_{\text{SR}}(x)) = (x - q_0)(q_1 - x) \le \frac{(q_1 - q_0)^2}{4}$$
  because $(q_1 - q_0)^2 - 4(x - q_0)(q_1 - x) = (q_1 + q_0 - 2x)^2 \ge 0$.
- **Multi-Step Gradient Accumulation:** Over $T$ micro-batches, independent SR errors average out as $\text{MSE}_T = \frac{1}{T}\text{Var}$, whereas deterministic RTN bias $b^2 > 0$ never decays (`rtn_zero_absorption_vs_sr`).

## 3. Orthogonal RHT-16 Invariance & Outlier Crest-Factor Reduction
Let $R = \frac{1}{4} H_{16} \text{diag}(\sigma)$ with $\sigma_i \in \{\pm 1\}$. Since $H_{16} H_{16}^T = 16 I_{16}$, $R R^T = I_{16}$, so $(X R)(R^T dY) = X dY$ identically.
- For a 1-sparse activation outlier $v = (4a, 0, \dots, 0)$ with energy $16a^2$, $\|v\|_\infty^2 = 16a^2$ whereas $\|R v\|_\infty^2 = a^2$ (`hadamard16_spike_max_sq_reduction`), shrinking block scale by $4\times$ and per-coordinate variance ceiling by $16\times$.
- Conversely, UE8M0 power-of-2 scales inflate the quantization step by up to $2\times$ just above powers of 2, inflating worst-case variance by $4\times$ (`ue8m0_worst_case_variance_inflation`).
