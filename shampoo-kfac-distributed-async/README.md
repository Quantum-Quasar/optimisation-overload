# Asynchronous Distributed Shampoo/K-FAC Kronecker Preconditioner Inversion

**Wave 31–32 Research Lab** (`shampoo-kfac-distributed-async/`)

## Problem Statement
Second-order Kronecker-factored optimizers (Shampoo, K-FAC) precondition gradients via $L_t^{-1/4} G_t R_t^{-1/4}$, accelerating convergence on ill-conditioned rotated curvature compared to diagonal AdamW. However, computing exact $O(d^3)$ eigendecompositions synchronously every step stalls training, while naively reusing stale unregularized roots over large intervals $\tau$ diverges under non-stationary curvature shifts.

## Methods Evaluated
- **Baselines:** `AdamW-Diag` (first-order diagonal), `Sync-Exact-Shampoo` ($\tau=1$ exact), `Sync-Exact-Shampoo-Distributed` (distributed ownership, synchronous $\tau=1$).
- **Novel Algorithm 1 (`Async-Amortized-Shampoo-Coupled-Newton`):** Distributes $(L, R)$ ownership across $P$ DP ranks, amortizes exact eigendecomposition over $\tau=16$ steps overlapped with forward/backward compute, and applies 1-step safeguarded Coupled-Newton warm-start refinement with drift-adaptive Tikhonov damping $\epsilon(\tau, \Delta_F)$.
- **Novel Algorithm 2 (`Block-Kronecker-Async-KFAC-Hybrid`):** Partitions $d \times d$ factors into $K = d/B$ diagonal blocks ($B=1024$ for $d=4096$, exact $K^2 = 16\times$ FLOP reduction and $K = 4\times$ memory/comm reduction) with asynchronous double-buffered swap and blockwise Coupled-Newton refinement.
- **Falsified Dead Ends:** `Unregularized-Stale-Shampoo` (D1: $\tau=64, \epsilon=10^{-8}$, no refinement) and `Sync-AllReduce-Full-Shampoo` (D2: replicated synchronous $\tau=1$ full eigendecomposition).

## Headline Verified Results
| Pathway | Loss Ratio (120 steps) | Eig Calls | 64L/4096² Step Time | Exposed Stall | Factor Mem |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Sync-Exact-Shampoo` (Distributed) | `0.00445` | 240 | `221.99 ms` | `41.99 ms` | `8.59 GB` |
| `AdamW-Diag` | `0.01976` | 0 | `180.00 ms` | `0.00 ms` | `0.00 GB` |
| **`Async-Amortized-Shampoo-Coupled-Newton`** | **`0.01607`** | **16** | **`180.00 ms`** | **`0.00 ms`** | `8.59 GB` |
| **`Block-Kronecker-Async-KFAC-Hybrid`** | **`0.01207`** | **16** | **`180.00 ms`** | **`0.00 ms`** | **`2.15 GB`** |
| `Unregularized-Stale-Shampoo` (D1) | `797,157.93` (DIV) | 2 | — | — | `8.59 GB` |
| `Sync-AllReduce-Full-Shampoo` (D2) | `0.00445` | 240 | `1492.85 ms` | `1312.85 ms` | `8.59 GB` |

## Reproduction
```bash
/usr/bin/lean shampoo-kfac-distributed-async/proofs.lean
python3 shampoo-kfac-distributed-async/verify.py
pytest -q shampoo-kfac-distributed-async/
```
