# Top-K / JumpReLU Sparse Autoencoder (SAE) Fused Sparse Kernels & Feature Steering

## Problem Statement
Mechanistic interpretability at frontier scale trains Sparse Autoencoders (SAEs) with $M \ge 1,048,576$ ($1\text{M}+$) latent dictionary features and active sparsity $k \ll M$ (e.g., $k = 64$, $k/M \approx 6 \times 10^{-5}$). Naive dense implementations materialize $[B, M]$ activations ($17.18\text{ GB}$ at $B=4096$ in FP32) and run dense $O(B M d)$ decoder/backward GEMMs, while L1-regularized ReLU SAEs suffer shrinkage bias and naive full re-encode feature steering wastes $O(M d)$ FLOPs and injects off-target reconstruction drift.

## Pathways Tested
- **Novel Algorithm 1 (`FusedBlockTopKJumpReLUSAE`)**: Streaming tiled Top-K / JumpReLU encoder (width $T_M$) + sparse index-gather decoder & backward gradient kernel in $O(B k d)$ FLOPs and $O(B k)$ activation memory with exact FP64 parity.
- **Novel Algorithm 2 (`ZeroCopySparseFeatureSteeringKernel`)**: Residual-preserving sparse delta steering $x' = x + \sum_{j \in S} \Delta z_j W_{\text{dec}}[j]$ in $O(|S| d)$ FLOPs with exact algebraic equivalence to full encode-intervene-decode + residual.
- **F1 (`DenseMaterializedSAE`)**: Standard dense `[B, M]` materialized activation and dense $O(B M d)$ decoder GEMM.
- **F2 (`L1PenaltyVanillaReLUSAE`)**: L1 soft-thresholded ReLU SAE at matched sparsity $L_0 = k$.
- **F3 (`FullReencodeSteering`)**: Full encode-modify-decode steering without residual preservation.

## Headline Quantitative Results (`d=128, M=2048, k=4` Live Parity + `M=1,048,576, B=4096, d=2048, k=64, |S|=4` Roofline)
| Pathway | Numerical Parity / Error | 1M-Scale Memory & FLOPs | Verdict |
| :--- | :--- | :--- | :--- |
| **Algo 1: `FusedBlockTopKJumpReLUSAE`** | `fwd_err=2.22e-16`, `bwd_err=3.47e-17` (exact FP64); `TopK_MSE=0.00529` | **16,384x** act memory (`17.18 GB -> 1.05 MB`), **252.1x** tiled peak, **16,384x** decoder FLOPs | `[PROMISING]` |
| **Algo 2: `ZeroCopySparseFeatureSteeringKernel`** | `parity_err=2.22e-16` (exact FP64), `0.0` off-target drift | **262,144x** steering FLOP reduction (`|S|=4` vs `M=1M`) | `[PROMISING]` |
| **F1: `DenseMaterializedSAE`** | Exact reference | **17.18 GB** activation wall & **16,384x** wasted decoder FLOPs | `[NOT PROMISING]` |
| **F2: `L1PenaltyVanillaReLUSAE`** | `L1_MSE=0.02709` (**5.12x** worse MSE at matched $L_0$) | Same compute, severe shrinkage bias | `[NOT PROMISING]` |
| **F3: `FullReencodeSteering`** | `offtarget_drift_L2=0.6848` | **262,144x** wasted steering FLOPs | `[NOT PROMISING]` |

## Reproduction Commands
```bash
/usr/bin/lean mechanistic-sae-sparse-autoenc/proofs.lean
python3 mechanistic-sae-sparse-autoenc/verify.py
pytest -q mechanistic-sae-sparse-autoenc/
```
