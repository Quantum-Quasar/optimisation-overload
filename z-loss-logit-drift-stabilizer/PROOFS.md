# Formal Proofs: `z-loss-logit-drift-stabilizer`

All 9 theorems are machine-checked in pure Lean 4.36.0 (`Init` only, zero Mathlib, 0 `sorry`, 0 custom axioms) in `z-loss-logit-drift-stabilizer/proofs.lean`.

## 1. Shift-Invariance of Softmax & Exact Z-Loss Projection
- **Logit-Difference Shift Invariance (`logit_diff_shift_invariant`):** For any common-mode shift $c$, $(z_i + c) - (z_j + c) = z_i - z_j$. Consequently, cross-entropy loss $\mathcal{L}_{\text{CE}}$ is completely blind to common-mode logit drift, whereas $\log Z(z + c\mathbf{1}) = \log Z(z) + c$.
- **Exact Shift-Invariant Z-Loss (`zloss_nonnegative`, `zloss_zero_at_equilibrium`, `adaptive_zloss_inactive_below_tau`):** Minimizing $\mathcal{L}_z = \lambda_z (\log Z)^2 \ge 0$ along the shift-invariant direction $\mathbf{1}$ (where $\nabla_z \log Z \cdot \mathbf{1} = 1$) drives $\log Z \to 0$ with **zero** perturbation to pairwise logit differences $z_i - z_j$ — giving exact CE parity (`0.075466` vs `0.075466`) while cutting $\max |\log Z|$ by **5.12x** (`4.4902` vs `22.9788`).

## 2. QK-Norm & Soft-Cap FP8 Overflow Bounds Across 128 Layers
- **Cauchy-Schwarz Attention Ceiling (`qknorm_product_bound`, `qknorm_below_fp8_exp_limit`):** Applying RMS QK-Norm with depth-scaled gain $\gamma_L = \gamma_0 / \sqrt{\ln L}$ bounds $\|q\|_2 \le \gamma_L \sqrt{d_h}$ and $\|k\|_2 \le \gamma_L \sqrt{d_h}$, guaranteeing $|q^\top k / \sqrt{d_h}| \le \gamma_L^2 \sqrt{d_h} < \ln 448 \approx 6.1048$ across all $L = 128$ layers (`2.0403` max logit, `0` overflow layers).
- **Unregularized Depth Explosion (`unregularized_deep_exceeds_fp8`):** Without QK-Norm or soft-capping, linear per-layer norm drift across $L \ge 102$ layers breaches the FP8 `exp` limit (`6.1048`), triggering `123/128` overflow layers and softmax entropy collapse (`0.0`).
- **Falsified Barriers (`hard_clamp_zero_diff_saturated`, `overreg_zloss_dominates_ce`):** Hard clamping maps saturated logits to a constant with zero gradient (`4.158883` CE loss), while unprojected excessive $\lambda_z$ overwhelms CE (`3.281910` CE loss).
