# Ledger: Top-K / JumpReLU Sparse Autoencoder (SAE) Fused Sparse Kernels & Feature Steering
- **Directory:** `mechanistic-sae-sparse-autoenc/`
- **Audit Section(s):** Wave 50 — Mechanistic Interpretability & Sparse Dictionary Learning (1M+ Latents)
- **Verification Contract:** `python3 mechanistic-sae-sparse-autoenc/verify.py` (`PASS`)
- **Last Updated:** Wave 50 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Algo 1: `FusedBlockTopKJumpReLUSAE`** | `[PROMISING]` | `fwd_err=2.22e-16`, `bwd_err=3.47e-17`; **16,384x** act memory (`17.18 GB -> 1.05 MB`), **252.1x** tiled peak, **16,384x** decoder FLOPs at `M=1M, k=64` | Exact FP64 parity (`<1e-13`) | Streaming tiled Top-K avoids `[B, M]` materialization while sparse index-gather decoder/backward computes strictly on $k$ active atoms |
| **Algo 2: `ZeroCopySparseFeatureSteeringKernel`** | `[PROMISING]` | `parity_err=2.22e-16`, `0.0` off-target drift, **262,144x** steering FLOP reduction at `M=1M, |S|=4` | Exact FP64 parity (`<1e-13`) | Residual-preserving delta update $x + \sum_{j \in S} \Delta z_j W_{\text{dec}}[j]$ bypasses full encode/decode |
| **F1: `DenseMaterializedSAE`** | `[NOT PROMISING]` | **17.18 GB** activation tensor at `B=4096, M=1M` (**16,384x** memory & decoder FLOP waste) | Exact reference | Materializing `[B, M]` hits HBM capacity and wastes 99.994% of decoder FLOPs on zeros |
| **F2: `L1PenaltyVanillaReLUSAE`** | `[NOT PROMISING]` | **5.12x** worse reconstruction MSE (`0.02709` vs `0.00529`) at matched sparsity $L_0 = 4$ | Fails accuracy | L1 soft-thresholding shrinks every active feature amplitude by $\lambda$ |
| **F3: `FullReencodeSteering`** | `[NOT PROMISING]` | **262,144x** steering FLOP overhead + `0.6848` L2 off-target reconstruction drift | Fails fidelity | Full encode-modify-decode without residual preservation corrupts unsteered directions |

## Reusable Verified Primitives (For Other Problems)
- **`StreamingTiledTopKSparseDecoder`**: Online tiled Top-K encoder + sparse index-gather decoder/gradient kernel (`algo1_fused_tiled_topk_sae` in `mechanistic-sae-sparse-autoenc/simulator.py`, Lean 4 `sparse_decoder_strictly_fewer_flops`, `activation_memory_reduction_1m_exact`, `tiled_topk_peak_strictly_less_dense`).
- **`ResidualPreservingDeltaSteerer`**: Exact $O(|S| d)$ zero-copy steering kernel (`algo2_zero_copy_sparse_steering`, Lean 4 `delta_steering_exact_equivalence`, `steering_1m_exact_262144x`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** F1 — Dense materialized `[B, M]` SAE forward/backward GEMM.
  - **`breaks_at`:** $M \ge 2^{18}$ ($262\text{K}$); at $M = 1,048,576, B = 4096$, a single FP32 activation tensor consumes `17.18 GB` and wastes `16,384x` decoder FLOPs on zeros.
  - **`salvage`:** Dense GEMM remains optimal *inside* each streaming encoder tile of width $T_M = 4096$ to saturate Tensor Cores.
  - **`closeness`:** Only viable for small toy dictionaries ($M \le 16\text{K}$).
- **`kind`:** `counterexample`
  - **`strategy`:** F2 — L1-penalized vanilla ReLU SAE (`max(pre - lam, 0)`) to enforce sparsity $L_0 = k$.
  - **`breaks_at`:** Any non-zero $\lambda > 0$ at matched sparsity $L_0 = k$ (`5.12x` worse MSE: `0.02709` vs `0.00529`; Lean 4 `l1_soft_threshold_strict_shrinkage`).
  - **`salvage`:** L1 warmup can still be used briefly during initialization before switching to Top-K / JumpReLU with AuxK.
  - **`closeness`:** Requires post-hoc amplitude debiasing or replacing soft-thresholding with JumpReLU (`jumprelu_unbiased_above_threshold`).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** F3 — Performing inference-time feature steering via full encode-modify-decode without residual preservation.
  - **`breaks_at`:** $|S| \ll M$ (at `M=1M, |S|=4`, wastes `262,144x` FLOPs and injects `0.6848` L2 off-target drift).
  - **`salvage`:** Full encoding is only needed when clamping a feature to an absolute target value $c_j$ (which still only needs dot-products with the $|S|$ encoder columns, not all $M$!).
  - **`closeness`:** Never beats delta steering for sparse interventions.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `FusedBlockTopKJumpReLUSAE` with FP8 Tensor Core tiled encoder GEMMs + FP32 Top-K accumulator.
- [ ] Compose `ZeroCopySparseFeatureSteeringKernel` with multi-layer residual-stream steering hooks across $L=80$ layers.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 50 (1M+ Latent Mechanistic SAE Kernels & Feature Steering):** `[Empirical Note — Promising]` `FusedBlockTopKJumpReLUSAE` + `ZeroCopySparseFeatureSteeringKernel` achieves exact FP64 parity (`2.22e-16` fwd, `3.47e-17` bwd, `2.22e-16` steering), `16,384x` activation memory & decoder FLOP reduction at $M=1\text{M}, k=64$, `262,144x` steering FLOP reduction, and `5.12x` lower MSE than L1 shrinkage (`mechanistic-sae-sparse-autoenc/`, 10 Lean 4.36.0 theorems).
