# Optimization Graveyard: SOAP / Shampoo Eigenbasis Preconditioning

Dead-end and `[NOT PROMISING]` approaches documented with exact failure mechanisms and `breaks_at` thresholds.

## 1. `[NOT PROMISING]` Coordinate-Wise Diagonal AdamW on Rotated Ill-Conditioned Curvature
- **Mechanism:** Standard AdamW approximates the second-moment matrix using only coordinate-wise diagonal entries $\text{diag}(G \odot G)$. When the true Hessian $H = (U_R \Lambda_R U_R^T) \otimes (U_L \Lambda_L U_L^T)$ is rotated off the canonical axes by dense orthogonal bases $U_L, U_R$, every diagonal entry averages across all eigenvalues ($\approx \text{tr}(\Lambda_L)\text{tr}(\Lambda_R) / (mn)$), erasing directional curvature information.
- **`breaks_at`:** Rotated Kronecker curvature with $\kappa = \kappa_L \kappa_R \ge 10^4$ (e.g., $\kappa_L = \kappa_R = 200 \Rightarrow \kappa = 4 \times 10^4$): on `64x64` rotated quadratics AdamW requires `152` iterations vs SOAP's `69` (`2.20×` slower convergence) and stalls at `10.3×` higher final loss; on `64x64` rotated 2-layer MLPs ($\kappa_X = 200$) AdamW stalls at `9.34×` higher final loss (`3.74e-3` vs `4.00e-4`).

## 2. `[NOT PROMISING]` Full-Hessian / Full-Matrix AdaGrad Preconditioner
- **Mechanism:** Storing and inverting the full $(mn) \times (mn)$ second-moment matrix captures exact cross-coordinate curvature but scales quartically in layer width: $O(m^2 n^2)$ memory and $O(m^3 n^3)$ eigendecomposition FLOPs.
- **`breaks_at`:** Any practical neural network layer ($d \ge 256$):
  - `64x64` layer: $64^4 = 16{,}777{,}216$ entries (`64 MiB` FP32) vs $2 \times 64^2 = 8{,}192$ (`32 KiB`) for Kronecker factors (`2,048×` bloat).
  - `128x128` layer: $128^4 = 268{,}435{,}456$ entries (`1.0 GiB` FP32) per single weight matrix vs `128 KiB` (`8,192×` bloat).
  - `1024x1024` MLP layer: $1024^4 \times 4\text{ B} = 4\text{ TiB}$ per layer — immediate OOM on any GPU/node.

## 3. `[NOT PROMISING]` Naive Per-Step Shampoo (`eigh` Every Step, `T = 1`)
- **Mechanism:** Computing full symmetric tridiagonalization + QR eigendecomposition (`eigh`) of $L_t \in \mathbb{R}^{m \times m}$ and $R_t \in \mathbb{R}^{n \times n}$ at every optimizer step costs $\approx 9(m^3 + n^3)$ FLOPs per step and serializes GPU execution on small/medium dense eigensolvers.
- **`breaks_at`:** Refresh period `T = 1` on `64x64`–`128x128` layers:
  - `64x64` quadratic (`200` steps): `400` `eigh` calls, `0.1912s` vs SOAP-T10's `0.0342s` (**5.59× wall-clock slowdown**).
  - `64x64` 2-layer MLP (`160` steps): `640` `eigh` calls, `0.4754s` vs SOAP-T10's `0.0937s` (**5.07× wall-clock slowdown**).
  - `128x128` 2-layer MLP (`120` steps): `480` `eigh` calls, `0.8730s` vs SOAP-T10's `0.2974s` (**2.94× wall-clock slowdown**).

## 4. `[NOT PROMISING]` Unaligned QR Basis Refresh (Omitting Moment Permutation / Transport)
- **Mechanism:** Refreshing $Q_L, Q_R$ via QR subspace iteration without (a) permuting Adam's eigenbasis second-moment tensor $v_t$ by the same column-norm ordering used in QR and (b) transporting the eigenbasis first moment $m_{\text{rot}}$ via $T_L m_{\text{rot}} T_R^T$ ($T = Q_{\text{new}}^T Q_{\text{old}}$) causes eigenvector swaps to pair stale variance estimates with the wrong curvature directions.
- **`breaks_at`:** Any non-stationary curvature regime where adjacent eigenvalues cross during training; causes step-size spikes and loss oscillation immediately after refresh steps.
