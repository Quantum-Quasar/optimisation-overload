# Ledger: Exact Infinite-Width ($\mu$P) Asymmetric LR Scaling for LoRA/DoRA
- **Directory:** `lora-plus-asymmetric-lr-scaling/`
- **Audit Section(s):** Wave 55 — Exact Infinite-Width ($\mu$P) Asymmetric Learning-Rate Ratio Optimization for LoRA/DoRA
- **Verification Contract:** `python3 lora-plus-asymmetric-lr-scaling/verify.py` (`PASS`)
- **Last Updated:** Wave 55 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Algo 1: `MuP-Asym-LoRA+`** | `[PROMISING]` | Width-invariant **`32`** steps at $n=512$ (**`2.53x`** faster than F1), **`0.0014`** final loss (`-99.45%`), **`0 B`** extra memory | Exact FP64 + Lean 4 (`mup_width_invariant_eta_b`) | Maintains $\eta_B = \Theta(1), \eta_A = \Theta(1/n)$ across widths $n \in \{64..512\}$ |
| **Algo 2: `Spectral-DoRA-MuP`** | `[PROMISING]` | Width-invariant **`41`** steps at $n=512$ (**`1.98x`** faster than F1), **`0.0113`** final loss (`-95.56%`), **`0 B`** extra memory | Exact FP64 $O(nrB)$ chain rule + Lean 4 | Extends $\mu$P asymmetric ratio to DoRA directional-magnitude decomposition |
| **F1: `Symmetric-LoRA-EqualLR`** | `[NOT PROMISING]` | Degrades with width (`41 -> 55 -> 65 -> >80` steps); fails target at $n=512$ (`0.2544` final loss) | Exact FP64 | Equal $\eta_A = \eta_B = \Theta(1/n)$ starves $B$ feature updates as $n$ grows |
| **F2: `Inverted-Ratio-LoRA`** | `[NOT PROMISING]` | Fails at all widths; **`2.9563`** final loss at $n=512$ (**`2111x`** worse than Algo 1) | Exact FP64 + Lean 4 (`inverted_ratio_starves_b`) | $\eta_A \gg \eta_B$ ($\lambda = 1/16$) freezes $B$ near zero while $A$ drifts |
| **F3: `Unbounded-Ratio-Divergence`** | `[NOT PROMISING]` | Diverges at every width $n \in \{64..512\}$ (`261.41` loss at $n=512$) | Exact FP64 + Lean 4 (`curvature_stability_violation`) | Uncapped $\lambda = 256 \cdot n/n_{\text{ref}}$ breaches curvature stability ceiling |

## Reusable Verified Primitives (For Other Problems)
- **`MuPAsymRatioSchedule`**: Width-scaled $\lambda(n) = \lambda_0 (n / n_{\text{ref}})$ keeping $\eta_B = \Theta(1)$ and $\eta_A = \eta_B / \lambda(n)$ with 0 extra optimizer state (`lora-plus-asymmetric-lr-scaling/simulator.py:run_lora_method`, proved in `proofs.lean:mup_width_invariant_eta_b`, `zero_extra_optimizer_state`).
- **`FastDoRAColumnNormChainRule`**: Computes exact DoRA column norms and radial-projection gradients in $O(nrB)$ without materializing $n \times n$ dense weights (`simulator.py:run_lora_method`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `regime_inversion`
  - **`strategy`:** F1 — Standard symmetric LoRA ($\lambda = 1$, $\eta_A = \eta_B = \Theta(1/n)$).
  - **`breaks_at`:** Layer width $n \ge 256$: steps to target $L \le 0.25$ grow from `41` ($n=64$) to `65` ($n=256$) and fail (`>80` steps, `0.2544` loss) at $n=512$.
  - **`salvage`:** Standard $A \sim \mathcal{N}(0, 1/n), B = 0$ initialization and AdamW state layout are directly reused by Algo 1.
  - **`closeness`:** Only competitive on very narrow adapters ($n \le 64$) where $\lambda^*(n) \approx 1\text{--}2$.
- **`kind`:** `counterexample`
  - **`strategy`:** F2 — Inverted asymmetric ratio ($\lambda = 1/16$, updating $A$ 16x faster than $B$).
  - **`breaks_at`:** Every tested width $n \in \{64, 128, 256, 512\}$: fails to reach target loss (`0.5715` at $n=64$, `2.9563` at $n=512$).
  - **`salvage`:** Confirms directionality of the $\mu$P asymmetry ($\eta_B > \eta_A$, never $\eta_A > \eta_B$).
  - **`closeness`:** Only viable if initialization were swapped ($A = 0, B \sim \mathcal{N}(0, 1/r)$), which reverses the $\mu$P roles of $A$ and $B$.
- **`kind`:** `false_step`
  - **`strategy`:** F3 — Unbounded $\mu$P ratio multiplier ($\lambda = 256 \cdot n/n_{\text{ref}}$) without curvature cap.
  - **`breaks_at`:** Immediately breaches $\eta_B L \le 2$ stability bound at step 1 across all widths (`312.48` at $n=64$, `261.41` at $n=512$, `diverged=True`).
  - **`salvage`:** Demonstrates exact upper stability wall for $\eta_B$ tuning.
  - **`closeness`:** Requires capping $\eta_B \le \eta_{B,\max}$ (e.g., `0.045`–`0.065`) as in Algo 1 and Algo 2.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `MuP-Asym-LoRA+` to multi-layer transformer residual streams with layer-wise spectral norm scaling.
- [ ] Compose with FP4/FP8 quantized base weights (QLoRA+) to verify $\mu$P ratio invariance under quantization noise.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 55 (LoRA+ $\mu$P Asymmetric LR Scaling):** `[Empirical Note — Promising]` `MuP-Asym-LoRA+` and `Spectral-DoRA-MuP` achieve width-invariant convergence across $n=64\dots512$ (`2.53x` and `1.98x` step speedups over symmetric LoRA at $n=512$, `99.45%` and `95.56%` lower final loss) with `0 B` extra optimizer memory, falsifying symmetric equal-LR LoRA, inverted ratios, and uncapped $\lambda$ (`lora-plus-asymmetric-lr-scaling/`, 9 Lean 4.36.0 theorems).
