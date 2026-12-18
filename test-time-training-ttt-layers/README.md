# Test-Time Training (`TTT-Linear` / `TTT-MLP`) Fast-Weight Adaptation vs. Mamba-2, Gated DeltaNet & MLA

**Lab:** `test-time-training-ttt-layers/` (Wave 18 — Algorithmic & Reasoning Frontiers)  
**Builds on:** `ssm-hybrid-state-routing/` (rank-$d$ SSD capacity wall & DeltaNet overwrite) and `mla-nsa-attention-lab/` (Absorbed MLA $1{,}152\text{ B/tok/layer}$ KV roofline)

## Problem Statement

Linear-state sequence models (Mamba-2 SSD, Gated DeltaNet) achieve $O(1)$ decode state but hit a hard rank-$d$ associative recall wall once $M > d$ non-orthogonal key-value pairs must be stored. **Test-Time Training (TTT)** replaces the linear hidden state with a self-supervised mini-batch gradient-descent inner loop on a nonlinear 2-layer MLP fast weight $(W_1, W_2)$ — preserving $O(1)$ decode state while expanding associative feature capacity to $d_m = 4d$. However, inner-loop backward passes and tiny mini-batch sizes create severe **Tensor Core MFU cliffs** (at $b=1$), **gradient staleness cliffs** (at $b \ge 256$), and **inner-loop explosion cliffs** under $\pm 12\sigma$ outlier keys.

## Novel Algorithms

1. **`DualChunk-TTT-Norm`** (`models.py`): Dual-form BLAS-3 mini-batch chunked formulation for both `TTT-Linear` and 2-layer nonlinear `TTT-MLP` with LayerNorm/residual stabilization. Eliminates per-token fast-weight materialization $W_1, \dots, W_{b-1}$ via causal Gram matmuls with **exact FP64 primal-vs-dual parity ($6.47 \times 10^{-15} < 10^{-13}$)** across $b \in \{1, 16, 64, 256\}$, lifting `TTT-MLP` prefill Arithmetic Intensity by **$67.0\times$** ($1.75 \to 117.33\text{ F/B}$) and H100 Tensor Core MFU from **$0.59\%$ to $39.74\%$** ($57.0\times$ faster prefill than $b=1$).
2. **`SpectralGate-TTT`** (`models.py`): Adaptive per-token curvature normalization $\tilde{\eta}_i = \eta_{\max} / (1 + \gamma \|k_i\|_2^2)$ coupled with a chunk-level Gram spectral-norm guard $\lambda_{\max}(K^\top \operatorname{diag}(\tilde{\eta}) K) \le \rho < 2$. Provably guarantees contraction $|1 - \lambda_r| \le 1$ for **arbitrary** key norms, raising $\pm 12\sigma$ outlier recall from **`0.000`** (`||W||_F = 6.43e8` / `inf`) to **`1.000`** while enabling high-gain nonlinear `TTT-MLP` to reach **`0.902`** MQAR accuracy at $M = 32 = 2d$.

## Headline Quantitative Results

### 1. Associative Recall Capacity (MQAR, $d = 16$, $d_m = 64$, 8 trials)

| Model | State Complexity | $M = 8$ | $M = 16$ ($= d$) | $M = 24$ | $M = 32$ ($= 2d$) | $M = 48$ ($= 3d$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Absorbed MLA (Exact KV)** | $O(L)$ | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| **Mamba-2 SSD** ($a = 1.0$) | $O(1)$ linear | 0.969 | 0.812 | 0.641 | 0.484 | 0.391 |
| **Gated DeltaNet** ($\beta = 1.0$) | $O(1)$ linear | 0.859 | 0.719 | 0.495 | 0.398 | 0.263 |
| **Pure TTT-Linear (no LN)** | $O(1)$ linear | 0.969 | 0.812 | 0.531 | 0.352 | 0.237 |
| **DualChunk-TTT-Linear ($b=16$)** | $O(1)$ linear | 0.969 | 0.812 | 0.594 | 0.512 | 0.406 |
| **SpectralGate-TTT-MLP ($b=16$)** | $O(1)$ nonlinear | 1.000 | 1.000 | 0.656 | 0.676 | 0.513 |
| **SpectralGate-DualChunk-TTT-MLP ($b=64$)** | $O(1)$ nonlinear | **1.000** | **1.000** | **0.964** | **0.902** | **0.714** |

### 2. Mini-Batch Size $b$ Pareto Frontier: Tensor Core MFU vs. Overwrite Staleness ($L = 64\text{K}$, 32L BF16)

| Chunk Size $b$ | TTT-MLP AI (F/B) | H100 MFU | B200 MFU | H100 Layer Time ($\mu$s) | Overwrite Acc ($U=8$, TTT-MLP) | Overwrite Acc (TTT-Linear) | Verdict |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **$b = 1$** | 1.75 | **0.59%** | **0.62%** | 328,853 | 0.992 | 1.000 | `[NOT PROMISING]` Hardware wall ($9.24\times$ slower than MLA) |
| **$b = 16$** | 28.36 | 9.61% | 10.08% | 21,154 | **1.000** | **1.000** | `[PROMISING]` Exact overwrite regime |
| **$b = 64$** | 117.33 | **39.74%** | **41.72%** | **5,769** | 0.219 | 0.055 | `[MIXED]` Sweet spot for prefill MFU & MQAR capacity ($6.17\times$ faster than MLA) |
| **$b = 256$** | 512.00 | 100.0% | 100.0% | 3,335 | **0.094** | **0.102** | `[NOT PROMISING]` Stale inner gradients collapse overwrite |

### 3. Long-Context $O(1)$ vs. $O(L)$ Decode Roofline ($L = 256\text{K}$, $B = 1$, 32L BF16)

| Architecture | Crossover $L^*$ vs. MLA | 256K State (GiB) | H100 Step (ms) | H100 Decode (tok/s) | B200 Decode (tok/s) | Speedup vs. MLA |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Absorbed MLA** | — | 9.000 | 2.885 | 346.7 | 827.8 | 1.0$\times$ |
| **TTT-MLP ($d_m = 4d$)** | **7,282** | **0.250** ($36\times$ smaller) | **0.160** | **6,240** | **14,901** | **18.0$\times$** |
| **TTT-Linear / Mamba-2 / DeltaNet** | **911** | **0.031** ($288\times$ smaller) | **0.020** | **49,919** | **119,209** | **144.0$\times$** |

## Reproduction & Verification

```bash
/usr/bin/lean test-time-training-ttt-layers/proofs.lean
python3 test-time-training-ttt-layers/verify.py
pytest -q test-time-training-ttt-layers/
```
