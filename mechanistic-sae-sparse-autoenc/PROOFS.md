# Mathematical Proofs: Top-K / JumpReLU SAE Fused Sparse Kernels & Feature Steering

All memory, FLOP, unbiasedness, and steering-equivalence theorems are machine-checked in pure Lean 4.36.0 (`Init` only, 0 `sorry`, 0 custom axioms) in `proofs.lean`.

## 1. Fused Tiled Top-K / JumpReLU SAE Complexity
- **Activation Memory Reduction (`activation_memory_reduction_1m_exact`, `tiled_topk_peak_strictly_less_dense`)**: At $M = 2^{20} = 1,048,576$ and $k = 64$, storing sparse Top-$k$ outputs uses $16,384\times$ fewer elements than dense $[B, M]$ materialization, and streaming tiles of width $T_M$ reduce peak buffer memory from $B M$ to $B(T_M + k)$.
- **Decoder & Backward FLOP Reduction (`sparse_decoder_strictly_fewer_flops`, `auxk_active_budget_sparse_1m`)**: Gathering only the $k$ active dictionary atoms cuts decoder forward/backward FLOPs from $2 B M d$ to $2 B k d$ ($16,384\times$ at $M = 1\text{M}, k = 64$), while AuxK dead-latent recovery adds only $k_{\text{aux}} \ll M$ sparse backward terms.

## 2. Unbiasedness of JumpReLU vs. L1 Shrinkage Bias
- **L1 Shrinkage (`l1_soft_threshold_strict_shrinkage`)**: Soft-thresholding $\max(z - \lambda, 0)$ strictly shrinks every active amplitude $z \ge \lambda > 0$ by $\lambda$, inflating reconstruction MSE at matched sparsity $L_0 = k$.
- **JumpReLU Unbiased Gating (`jumprelu_unbiased_above_threshold`, `jumprelu_zero_below_threshold`)**: $\text{JumpReLU}(z, \theta) = z \cdot \mathbb{I}[z \ge \theta]$ zeroes sub-threshold noise while preserving active feature amplitudes with zero shrinkage bias.

## 3. Zero-Copy Sparse Feature Steering Equivalence
- **Exact Residual-Preserving Identity (`delta_steering_exact_equivalence`)**: $(\hat{x} + \delta) + (x - \hat{x}) = x + \delta$, proving that sparse delta steering $x' = x + \sum_{j \in S} \Delta z_j W_{\text{dec}}[j]$ is algebraically identical to full encode-intervene-decode with residual preservation.
- **Steering FLOP Reduction (`sparse_steering_strictly_fewer_flops`, `steering_1m_exact_262144x`)**: Cuts steering compute from $O(M d)$ to $O(|S| d)$ — an exact $262,144\times$ FLOP reduction at $M = 1,048,576, |S| = 4$.
