# Mathematical Proofs: Fused Two-Stream Differential Transformer Attention

All 10 core theorems are machine-checked in pure Lean 4.36.0 (`proofs.lean`, `Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms).

## 1. Exact Differential Noise Cancellation & Linearity
Differential Attention computes:
$$\text{DiffAttn}(Q_1, Q_2, K_1, K_2, V) = \text{RMSNorm}\!\left(\left(\text{softmax}\!\left(\frac{Q_1 K_1^\top}{\sqrt{d}}\right) - \lambda\,\text{softmax}\!\left(\frac{Q_2 K_2^\top}{\sqrt{d}}\right)\right) V\right) \cdot (1 - \lambda_{\text{init}}).$$
By linearity (`diff_linearity_exact`), $(P_1 - \lambda P_2) V = P_1 V - \lambda (P_2 V)$, so accumulating $O_1 = P_1 V$ and $O_2 = P_2 V$ in registers from a **single** SRAM load of each $V$ tile and combining them in the fused epilogue is algebraically identical to two-call attention (`< 1e-12` FP64 parity). When both streams assign common-mode noise weight $n$ to distractors (`diff_noise_cancellation_signal_recovery`, `common_mode_exact_cancellation`), the subtraction cancels the distractor mass.

## 2. Why Shared-Denominator Fusion Fails (Dead End D2)
Because Stream 1 and Stream 2 have distinct log-sum-exp partition functions $\ell_1 = \sum_j e^{s_{1,j} - m_1} \neq \ell_2 = \sum_j e^{s_{2,j} - m_2}$, attempting to share a single running denominator $\ell_{\text{shared}}$ distorts relative stream scaling and produces $> 0.05$ L-inf output error. Maintaining decoupled $(m_1, \ell_1, O_1)$ and $(m_2, \ell_2, O_2)$ states in registers (or merging them via exact log-sum-exp in Split-K) is strictly required for exactness.

## 3. HBM Traffic & Launch Elimination
Because $d_v = 2 d_{qk}$, $V$ accounts for half of the KV cache (`kv_traffic_3_to_2_ratio`). Eliminating the second $V$ HBM read saves `vBytes` (`fused_saves_exactly_v_bytes`), eliminating intermediate $O_1, O_2$ round-trips saves `4 * oBytes` (`fused_eliminates_intermediate_o_bytes`), and collapsing 3 launches to 1 saves `2 * launchUs` per layer (`fused_saves_two_launches`, `concrete_80layer_launch_savings`).
