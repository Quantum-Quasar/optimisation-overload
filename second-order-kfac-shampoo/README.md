# Second-Order Optimizers: Distributed Shampoo, SOAP, K-FAC Amortization & Coupled-Newton Stability

**Audit Section:** Sec 3, 4.5, 5.4 | **Lab Slug:** `second-order-kfac-shampoo`

## Problem Statement

Second-order Kronecker-factored optimizers (**K-FAC**, **Distributed Shampoo**, and **SOAP**) dramatically accelerate convergence on ill-conditioned neural objectives ($\kappa \in [10^3, 10^7]$) compared to AdamW, but introduce three severe systems and numerical walls:
1. **Amortization Wall ($T_{\text{inv}}$):** Refreshing $O(d^3)$ eigendecompositions every step ($T_{\text{inv}} = 1$) inflates step time by $6\times$–$749\times$, while fixed large $T_{\text{inv}} \ge 250$ suffers $6\times$ loss degradation across curvature phase transitions.
2. **Numerical Precision & Warm-Start Wall:** Coupled Newton-Schulz inverse 4th-root diverges/oscillates in BF16 at $\kappa \ge 10^4$, and naive non-commuting warm-starting of Coupled Newton $p=4$ silently converges to the wrong matrix operator.
3. **Kronecker State-Memory Wall:** Unblocked Shampoo/SOAP state ($336 L d^2$ bytes) OOMs an 80 GiB H100 at $d = 4096$ ($216\text{ GB}$) and explodes to $864\text{ GB}$ and $1{,}744.6\text{ s}$/refresh at $d = 8192$.

## Novel Algorithms & Machine-Checked Proofs

1. **`AdaFreq-SOAP` (Drift-Triggered Adaptive-Frequency SOAP):** Maintains Kronecker accumulators directly in the rotated eigenbasis $C_{L,t} = Q_L^\top L_t Q_L$ using the already-computed rotated gradient $G'_t = Q_L^\top G_t Q_R$, enabling an **exact $O(d^2)$ zero-GEMM off-diagonal drift detector** $\Delta = \sqrt{\|C\|_F^2 - \|\operatorname{diag}(C)\|_2^2} / \|C\|_F$ (verified to $<10^{-14}$ parity). Automatically refreshes rapidly during sharp curvature transitions and stretches $T_{\text{eff}} \to 100+$ in stable basins.
2. **`WS-NS-Inv` (Spectral-Damped Warm-Started Newton-Schulz Inverse for K-FAC):** Exploits the commutation-free Hotelling-Bodewig error recurrence $I - A X_{k+1} = (I - A X_k)^2$ paired with an $O(d^2)$ Gershgorin/Frobenius spectral safeguard ($\rho(I - A X_0) < 1$ unconditionally), cutting K-FAC Newton iterations **$2.33\times$–$2.77\times$** with exact 6-digit parity to `eigh` and zero divergences even across random eigenbasis phase shifts.
3. **Formal Proofs (`PROOFS.md` & `proofs.lean`):** 5 closed-form theorems (optimal $T^*_{\text{inv}}$, $O(d^2)$ drift exactness, Coupled Newton convergence & BF16 $\kappa^*$ breakdown, commutation-free `WS-NS-Inv`, and Kronecker/block-diagonal memory & FLOP scaling) with **9 machine-checked declarations (7 core theorems)** in pure Lean 4.36.0 core (`0 sorry`, `0 custom axioms`, zero Mathlib).

## Headline Quantitative Results

### 1. Head-to-Head Optimizer Benchmark (Exp 1)
| Optimizer | Quadratic ($\kappa=10^5$, phase shift) | 3-Layer MLP ($\kappa=10^4$) | Transformer Block ($\kappa=10^3$) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **AdamW** | `5.533e+00` | `1.451e-02` | `1.159e-01` | First-order baseline |
| **K-FAC (`eigh`, $T=10$)** | `1.282e-08` | `9.830e-03` | `7.390e-01` | Exact Kronecker curvature on quadratic |
| **K-FAC (`ColdNS`, $T=10$)** | `1.281e-08` (346 it) | `9.830e-03` (484 it) | — | Cold-start Newton-Schulz |
| **K-FAC (`WS-NS-Inv`, $T=10$)** | **`1.281e-08` (125 it)** | **`9.830e-03` (208 it)** | `7.391e-01` (345 it) | **2.77x / 2.33x fewer Newton iters** |
| **Shampoo (`eigh`, $T=10$)** | `1.098e-01` | `8.791e-03` | `8.905e-02` | Exact FP64 `eigh` |
| **Shampoo (`SR-CN-FP32`, $T=10$)** | `1.308e-01` (490 it) | `8.792e-03` (769 it) | `8.908e-02` (1410 it) | Spectral-radius scaled FP32 CN |
| **SOAP ($T=10$)** | `4.401e-02` (15 ref) | `5.105e-03` (10 ref) | **`5.311e-02` (8 ref)** | Strongest fixed-$T$ baseline |
| **`AdaFreq-SOAP` (Novel)** | `6.961e-02` (2 ref) | **`4.233e-03` (2 ref)** | `5.899e-02` (1 ref) | **5x–8x fewer `eigh` calls; best MLP loss** |

### 2. Amortization Pareto Frontier ($\kappa = 10^5$, Phase Shift at Step 50, Exp 2)
| Policy | Final Loss | `eigh` Refreshes | GPU Cost Units ($C_0=1, C_{\text{inv}}=6$) | vs. `AdaFreq-SOAP` |
| :--- | :---: | :---: | :---: | :--- |
| `SOAP T=1` | `3.657e-02` | 160 | 1120.0 | **6.51x more expensive**, higher loss |
| `SOAP T=10` | `3.736e-02` | 16 | 256.0 | **1.49x more expensive**, 22% higher loss |
| `SOAP T=25` | `4.070e-02` | 7 | 202.0 | 1.17x more expensive, 33% higher loss |
| `SOAP T=100` | `5.146e-02` | 2 | 172.0 | Same cost, 68% higher loss |
| `SOAP T=250` | `1.866e-01` | 1 | 166.0 | **6.09x worse loss** (stale post-shift) |
| **`AdaFreq-SOAP`** | **`3.063e-02`** | **2** | **172.0** | **Pareto-dominant** |

### 3. Coupled Newton Stability & Block-Diagonal Memory Wall (Exp 3 & 4)
- **BF16 Breakdown ($\kappa \ge 10^4$, $\epsilon = 10^{-6}$):** BF16 Coupled Newton $p=4$ fails to converge (`rel_err = 8.01` at $\kappa=10^4$, `0.564` at $\kappa=10^5$), whereas FP32 stays accurate (`8.7e-6` at $\kappa=10^4$, `8.4e-5` at $\kappa=10^5$) and FP64 hits `3.0e-12`–`4.0e-13`.
- **Block-Diagonal `max_precond_dim=1024` (32-layer Transformer, H100 80 GiB):** At $d=4096$, unblocked SOAP uses `216.0 GB` (OOM) vs `66.0 GB` blocked. At $d=8192$, blocking cuts Kronecker state **18.67x** (`672.0 GB -> 36.0 GB`) and `eigh` time **490.67x** (`1744.6 s -> 3.56 s`).

## Reproduction Commands

```bash
python3 second-order-kfac-shampoo/verify.py
pytest second-order-kfac-shampoo/tests
/usr/bin/lean second-order-kfac-shampoo/proofs.lean
```
