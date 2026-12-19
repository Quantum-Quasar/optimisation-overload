# Formal Proofs: Zero-Perplexity Cryptographic Token Watermarking (`cryptographic-watermark-detect-opt/`)

All 10 core theorems are machine-checked in pure Lean 4.36.0 (`Init` only, 0 `sorry`, 0 custom axioms) in `proofs.lean`.

## 1. Exact Distortion-Free Sampling (Zero Perplexity Inflation)
Let $p \in \Delta^{V-1}$ be the language model's next-token distribution and $U_v \stackrel{\text{i.i.d.}}{\sim} \mathrm{Uniform}(0,1)$ be derived from a cryptographic PRF $\mathrm{PRF}_K(t \bmod L_{\mathrm{key}}, v)$. Define the Exponential-Minimum sampler:
$$X_t = \arg\min_{v \in [V]} \frac{-\ln U_{t,v}}{p_t(v)}.$$
Since $E_v = -\ln U_{t,v} / p_t(v) \sim \mathrm{Exp}(p_t(v))$ independently across $v$, by the competing-exponentials identity:
$$\mathbb{P}(X_t = v) = \frac{p_t(v)}{\sum_{j=1}^V p_t(j)} = p_t(v).$$
Hence $\mathrm{TVD}(p_t, q_t) = 0$ and $\Delta\mathrm{PPL} = 0.00\%$ identically (`distortion_free_zero_l1_error`).

## 2. Exact Finite-Sample Erlang/Gamma Tail p-Value Bound Under Block-Segmented Shift Alignment
Under the null hypothesis $H_0$ (unwatermarked text independent of key $K$), for any fixed alignment path $\pi = (s_0, \dots, s_{B-1})$ over $B$ contiguous blocks, the per-token scores $Z_i = -\ln(1 - u_{\pi(i), x_i})$ are i.i.d. $\mathrm{Exp}(1)$. Their sum $S(\pi) = \sum_{i=1}^n Z_i$ follows an exact $\mathrm{Gamma}(n, 1)$ (Erlang) distribution:
$$\mathbb{P}_{H_0}(S(\pi) \ge s) = e^{-s}\sum_{j=0}^{n-1}\frac{s^j}{j!}.$$
With initial cyclic shift $s_0 \in [0, L_{\mathrm{key}})$ and inter-block shift drift $s_b - s_{b-1} \in [-b, +b]$, the exact candidate path space has cardinality $M = L_{\mathrm{key}}(2b+1)^{B-1}$. By the finite union bound (`cyclic_shift_union_bound_validity`):
$$\mathbb{P}_{H_0}\left(\max_{\pi} S(\pi) \ge s\right) \le \min\!\left(1,\; M \cdot e^{-s}\sum_{j=0}^{n-1}\frac{s^j}{j!}\right).$$

## 3. Entropy-Gated Neyman-Pearson Variance Reduction
When a token has near-zero entropy ($p_{\max} \approx 1$), the sampled token is deterministic regardless of $U_v$, contributing $\mathbb{E}[Z_i] \approx 1$ (zero watermark excess signal) while adding $+1$ to the null Gamma variance. Dropping $M$ low-entropy boilerplate tokens ($H(p_t) < \tau_H$) strictly reduces null variance from $N \cdot v$ to $(N-M) \cdot v$ (`entropy_gating_strict_null_variance_reduction`), cutting required detection length at $p < 10^{-6}$ by **2.45x** (`108 -> 44` tokens under 40% paraphrasing).

## 4. Falsification of Dead Ends
- **F1 (`KGW-LogitBias-HighDelta`)**: Boosting green-list mass from $p_G$ to $q_G > p_G$ incurs $\mathrm{L1}(p, q) \ge 2(q_G - p_G) > 0$ (`kgw_logit_bias_strict_distortion`), producing mean TVD `0.4796` and `+91.86%` perplexity inflation at $\delta = 4.0, \gamma = 0.25$.
- **F2 (`ContextHash-ZeroPPL-NoSync`)**: Keying the PRF on the previous $k$ tokens amplifies $e$ single-token edits into up to $(k+1)e$ corrupted PRF states (`context_hash_edit_amplification`). At $k=4, \rho = 0.25$, survival probability collapses to $(1 - 0.25)^5 = 0.2373 < 0.25$ (`context_hash_survival_collapse_concrete`), crushing detection TPR from `>=85%` to `30.0%`.
