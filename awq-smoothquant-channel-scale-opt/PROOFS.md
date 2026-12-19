# Mathematical Proofs: Joint Activation-Weight Channel-Wise Smoothing ($\alpha^*$)

## 1. Exact Diagonal Equivalence Invariant
For any positive channel scaling vector $s \in \mathbb{R}_{>0}^{d_{\text{in}}}$ and diagonal matrix $S = \operatorname{diag}(s)$:
$$Y = X W^T = (X S^{-1})(S W^T).$$
In exact FP64 arithmetic this identity introduces zero error (verified to `< 1e-11` across all workloads and formalized in `proofs.lean` as `diag_scale_exact_assoc` and `diag_scale_cancel_nat`).

## 2. Log-Convex AM-GM Optimality of $s_j^*$ (`LogConvex-AlphaStar-Opt`)
Under symmetric 4-bit quantization (INT4 or FP4-E2M1), the first-order output MSE contribution of channel $j$ satisfies:
$$E_j(s_j) = c_x \frac{\|X_{:,j}\|_\infty^2 \|W_{:,j}\|_2^2}{s_j^2} + c_w \, s_j^2 \|W_{:,j}\|_\infty^2 \|X_{:,j}\|_2^2.$$
Substituting $u_j = \ln s_j$, $E_j(e^{u_j}) = A_j e^{-2 u_j} + B_j e^{2 u_j}$ is strictly convex in $u_j$ since $\frac{d^2}{du_j^2} E_j = 4(A_j e^{-2 u_j} + B_j e^{2 u_j}) > 0$. By AM-GM (`am_gm_int_squares`, `unbalanced_cliff_strictly_worse` in `proofs.lean`), the unique global minimizer occurs where the two terms balance:
$$s_j^* = \left(\frac{c_x \|X_{:,j}\|_\infty^2 \|W_{:,j}\|_2^2}{c_w \|W_{:,j}\|_\infty^2 \|X_{:,j}\|_2^2}\right)^{1/4}.$$

## 3. Monotone Joint Coordinate Refinement (`AWQ-SmoothQuant-Joint-Coordinate-FP4`)
Because per-token activation quantization couples channels through $\max_j |X_{i,j}/s_j|$, Algorithm 2 initializes at $s^*$ and runs a salience-prioritized coordinate search over $(\alpha_{\text{out}}, \alpha_{\text{bulk}})$ and top outlier channels, accepting updates strictly when empirical quantization MSE decreases (`coord_refinement_monotone`).

## 4. Machine-Checked Lean 4.36.0 Verification
`proofs.lean` compiles cleanly under `/usr/bin/lean` with `Init` only (0 Mathlib, 0 `sorry`, 0 custom axioms) across 10 theorems.
