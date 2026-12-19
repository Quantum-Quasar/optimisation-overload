# SOAP: Shampoo-Eigenbasis Adam with Amortized QR/Power-Iteration Preconditioner

Frontier algorithmic optimization lab implementing **SOAP** (Shampoo-Eigenbasis Adam, Vyas et al., 2024) with amortized QR subspace-iteration eigenbasis refreshes, verified with **16 pure Lean 4 (`Init`-only) formal theorems** and deterministic benchmarks against AdamW and Naive Per-Step Shampoo.

## Core Algebra

For a 2D weight matrix $W \in \mathbb{R}^{m \times n}$ with gradient $G_t \in \mathbb{R}^{m \times n}$:

1. **Kronecker Second-Moment Accumulators** ($O(m^2 + n^2)$ memory instead of $O(m^2 n^2)$ full Hessian):
   $$L_t = \beta_s L_{t-1} + (1 - \beta_s) G_t G_t^T, \qquad R_t = \beta_s R_{t-1} + (1 - \beta_s) G_t^T G_t.$$
2. **Amortized QR Subspace-Iteration Eigenbasis Refresh** (every $T$ steps, zero `eigh` after step 1):
   $$Z_L = L_t Q_L, \quad \pi_L = \operatorname{argsort}(\|Z_L[:, j]\|_2, \text{desc}), \quad Q_L^{\text{new}} = \operatorname{qr}(Z_L[:, \pi_L]).$$
   Adam's eigenbasis second moment $v_t$ is permuted by $\pi_L, \pi_R$, and the eigenbasis momentum $m_{\text{rot}}$ is transported exactly via $(Q_L^{\text{new}})^T Q_L^{\text{old}} m_{\text{rot}} (Q_R^{\text{old}})^T Q_R^{\text{new}}$.
3. **Diagonal Adam in Shampoo's Eigenbasis**:
   $$G'_t = Q_L^T G_t Q_R, \qquad U'_t = \frac{\hat{m}'_t}{\sqrt{\hat{v}'_t} + \epsilon}, \qquad W_{t+1} = W_t - \eta \, Q_L U'_t Q_R^T.$$
   Because $Q_L, Q_R$ are orthogonal, $\|G'_t\|_F = \|G_t\|_F$, and diagonal preconditioning in $(Q_L, Q_R)$ is algebraically identical to symmetric positive semi-definite Kronecker-rotated preconditioning $(Q_L D_L Q_L^T) G (Q_R D_R Q_R^T)$.

## Lean 4 Formal Verification (`proofs.lean`)

16 public theorems compiled with pure Lean 4 `Init` (**0 `Mathlib`**, **0 `sorry`**, **0 custom `axiom`**):
- **Memory Collapse (Theorems 1–3):** `kronecker_memory_collapse` ($m^2 + n^2 < (mn)^2$), `kronecker_memory_ratio_bound`, `kronecker_memory_collapse_32x`.
- **Frobenius Rotation Invariance (Theorems 4–7):** `frobSq_eq_trace_tA_A`, `trace_mul_comm`, `kronecker_rotation_frobSq_invariance` ($\|Q_L^T G Q_R\|_F^2 = \|G\|_F^2$), `frobSq_nonneg`.
- **Eigenbasis Adam $\equiv$ Rotated Preconditioning (Theorems 8–12):** `soap_eigenbasis_adam_equiv_precond`, `soap_two_sided_kronecker_equiv`, `soap_precond_symmetric`, `soap_precond_psd` ($x^T (Q D Q^T) x \ge 0$), `soap_reduces_to_adam_at_identity`.
- **Amortized FLOP Collapse & QR Dominance (Theorems 13–16):** `amortized_eigensolver_cost_collapse`, `amortized_strict_cost_reduction`, `qr_power_iter_beats_full_eigh`, `soap_total_window_cost_beats_shampoo`.

## Benchmarks (`sim.py`, single-threaded BLAS)

### Algebraic & QR Subspace Checks
- Frobenius invariance error: `7.105e-15`
- Kronecker preconditioning equivalence error: `6.661e-15`
- QR subspace convergence (`d=32`, 40 iters): `eigval_rel_err = 5.304e-06`, `off_diag_ratio = 3.415e-04`, `ortho_err = 8.882e-16`

### Rotated Ill-Conditioned Quadratic ($\kappa = 4 \times 10^4$) & 2-Layer MLP ($\kappa_X = 200$)

| Task | Optimizer | Iters to Target | Final Rel Loss | Wall Time (s) | `eigh` Calls | QR Refreshes | Speedup vs Shampoo |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Quadratic `64x64` | AdamW | 152 | `5.54e-4` | 0.0103 | 0 | 0 | — |
| Quadratic `64x64` | Shampoo-PerStep | 56 | `1.24e-6` | 0.1912 | 400 | 0 | 1.00× |
| Quadratic `64x64` | **SOAP-T10** | **69** (`2.20×` vs AdamW) | **`5.36e-5`** (`10.3×` lower) | **0.0342** | **2** | 40 | **5.59×** |
| Quadratic `128x128` | AdamW | 118 | `5.21e-4` | 0.0484 | 0 | 0 | — |
| Quadratic `128x128` | Shampoo-PerStep | 55 | `1.73e-7` | 0.7884 | 320 | 0 | 1.00× |
| Quadratic `128x128` | **SOAP-T10** | **69** (`1.71×` vs AdamW) | **`1.26e-4`** (`4.13×` lower) | **0.3724** | **2** | 32 | **2.12×** |
| 2-Layer MLP `64x64` | AdamW | 116 | `3.74e-3` | 0.0630 | 0 | 0 | — |
| 2-Layer MLP `64x64` | Shampoo-PerStep | 67 | `2.26e-3` | 0.4754 | 640 | 0 | 1.00× |
| 2-Layer MLP `64x64` | **SOAP-T10** | **55** (`2.11×` vs AdamW) | **`4.00e-4`** (`9.34×` lower) | **0.0937** | **4** | 64 | **5.07×** |
| 2-Layer MLP `128x128` | AdamW | 58 | `1.60e-3` | 0.1548 | 0 | 0 | — |
| 2-Layer MLP `128x128` | Shampoo-PerStep | 44 | `1.06e-3` | 0.8730 | 480 | 0 | 1.00× |
| 2-Layer MLP `128x128` | **SOAP-T10** | **40** (`1.45×` vs AdamW) | **`1.52e-4`** (`10.5×` lower) | **0.2974** | **4** | 48 | **2.94×** |

## Reproduction

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
```
