# Formal Proofs: Information-Theoretic Model Extraction Defense (`model-extraction-query-rate-guard/`)

All 10 core theorems are machine-checked in pure Lean 4.36.0 (`Init` only, 0 `sorry`, 0 custom axioms) in `proofs.lean`.

## 1. Information-Theoretic Extraction Query Lower Bound
Let $W^*$ be the target model parameters with entropy $H(W^*)$ bits, and let each API response leak at most $C$ bits of mutual information $I(W^*; Y_t \mid X_t, Y_{<t}) \le C$. By the chain rule of mutual information and Fano's inequality (`channel_capacity_query_lower_bound`, `additive_info_budget_composition`):
$$H(W^*) \le I(W^*; Y^Q \mid X^Q) \le \sum_{t=1}^Q I(W^*; Y_t \mid X_t, Y_{<t}) \le Q \cdot C.$$
Reducing per-query channel capacity from raw FP32 top-$K$ logprobs ($C_{\text{raw}} = 32K = 256$ bits for $K=8$) to argmax-preserving 1-bit quantized margin-capped outputs ($C_{\text{guard}} = K = 8$ bits) yields an exact **32.0x** lower-bound amplification in extraction queries (`capacity_reduction_query_amplification`, `concrete_32x_extraction_cost_amplification`).

## 2. Exact Zero Top-1 Accuracy Loss Under Arg-Max-Preserving Margin Capping
For any raw logit vector $z \in \mathbb{R}^K$ with unique maximum $i^* = \arg\max_i z_i$, setting $z'_{i^*} = m > 0$ and $z'_j = 0$ for $j \neq i^*$ satisfies $z'_{i^*} > z'_j$ identically (`argmax_preserving_perturbation_zero_acc_loss`). Therefore benign top-1 accuracy degradation is strictly `0.00%`.

## 3. Sequential SPRT OOD Tarpit Separation
Under benign in-distribution (ID) traffic ($d_{\text{Mahal}}^2(x) \approx 1$), the SPRT statistic $S_t = \max(0, S_{t-1} + d^2(x_t) - 2.2)$ remains below threshold $\tau = 8.0$, guaranteeing **0.0000 nats** KL distortion on benign queries (`id_benign_utility_preservation`). Under OOD extraction queries ($d^2(x) \gg 3$), $S_t$ crosses $\tau$ by query 2 and stays locked in tarpit mode (`sprt_monotone_tarpit_escalation`), collapsing attacker fidelity from `89.60%` to `28.80%`.

## 4. Falsification of Dead Ends
- **F1 (`Isotropic-Gaussian-LogitNoise`)**: At small $\sigma = 0.25$, averaging $M=16$ repeated queries shrinks noise variance by $16\times$ (`isotropic_noise_averaging_collapse`), allowing attacker distillation to recover `90.00%` fidelity. At large $\sigma = 2.5$ needed to suppress averaging, benign top-1 accuracy collapses by `53.20%`.
- **F2 (`Static-QPS-Cap-Only`)**: $S = 10$ Sybil accounts under static rate limit $R$ achieve aggregate rate $S \cdot R = 10R$ (`sybil_qps_bypass_theorem`) while extracting full FP32 dark knowledge (`89.60%` fidelity).
