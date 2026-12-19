# Ledger: Multi-Stream Manifold-Constrained Hyper-Connections (mHC) Doubly-Stochastic Sinkhorn Residual Routing
- **Directory:** `hyper-connections-mhc-residual/`
- **Audit Section(s):** Wave 46 — Multi-Stream Manifold-Constrained Hyper-Connections (mHC) Sinkhorn Residual Routing
- **Verification Contract:** `python3 hyper-connections-mhc-residual/verify.py` (`PASS`)
- **Last Updated:** Wave 46 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Algo 1: `LogDomainSinkhornMHCKernel`** | `[PROMISING]` | **1.000000000000** depth-64 spectral norm, **1.00e-12** marginal err, **8.88e-16** stream-mean drift, overflow-immune at $\tau=0.02$ | Exact Birkhoff closure (`<1e-11`) | Log-domain Sinkhorn with dual gauge fixing keeps $H_l^{\text{res}} \in \mathcal{B}_n$, bounding composite depth-$L$ gain $\le 1$ |
| **Algo 2: `FusedRegisterTileMHCKernel`** | `[PROMISING]` | **4.44e-16** fwd / **1.42e-14** bwd parity, **3.0x** HBM residual traffic ↓ (`8,192 B` vs `24,576 B`/layer) | Exact FP64 fwd + adjoint bwd (`<1e-13`) | Tiny $n \times n$ ($4 \times 4 = 16$ scalars) stays in GPU registers, fusing $H^{\text{pre}}/H^{\text{res}}/H^{\text{post}}$ into 1 HBM pass |
| **F1: `UnconstrainedHyperConnections`** | `[NOT PROMISING]` | **35,255.52** depth-64 spectral norm (`log10=4.55`), **30,548.17** stream-mean drift | Exponential explosion | Without Birkhoff projection, per-layer spectral gains $> 1$ compound exponentially across $L=64$ layers |
| **F2: `RowStochasticOnlyRouting`** | `[NOT PROMISING]` | **3.4951** max column sum, **1.2841** spectral norm, **1.1686** stream-mean drift | Violates column conservation | Row-only softmax concentrates multiple rows onto one stream, breaking column sum $= 1$ and stream-mean invariance |
| **F3: `UnfusedMultiPassMHC`** | `[NOT PROMISING]` | **24,576 B**/layer residual HBM traffic (**3.0x** Algo 2) | Exact but HBM-bound | Launching 3 separate kernels for $H^{\text{pre}}$, $H^{\text{res}}$, and $H^{\text{post}}$ reads/writes the $n$-stream tensor $3\times$ |

## Reusable Verified Primitives (For Other Problems)
- **`LogDomainBirkhoffProjector`**: Gauge-fixed log-domain Sinkhorn-Knopp projection onto $\mathcal{B}_n$ guaranteeing composite depth-$L$ spectral norm $\le 1$ (`1.00e-12` marginal error) and exact stream-mean conservation (`8.88e-16` drift). Lives in `hyper-connections-mhc-residual/simulator.py` (`sinkhorn_log_domain`) and `proofs.lean` (`birkhoff_2x2_closure_row_col_sums`, `birkhoff_stream_sum_conservation_2x2`).
- **`SinglePassRegisterTileMHC`**: Fused forward + exact adjoint backward kernel for $n$-stream residual mixing with `4.44e-16` forward / `1.42e-14` backward parity and `3.0x` HBM reduction. Lives in `simulator.py` (`algo2_fused_register_tile_mhc_fwd_bwd`) and `proofs.lean` (`fused_mhc_3x_hbm_reduction`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** F1 — Unconstrained learnable $n \times n$ residual mixing matrices $H_l^{\text{res}}$ (standard Hyper-Connections) across deep networks.
  - **`breaks_at`:** Depth $L = 64$ with $H_l^{\text{res}} = I + 0.35 \Delta_l$: composite spectral norm explodes to `35,255.52` and stream-mean drift reaches `30,548.17`.
  - **`salvage`:** Multi-stream width expansion ($n=4$–$8$) itself is valuable once $H_l^{\text{res}}$ is constrained to $\mathcal{B}_n$ (`Algo 1`).
  - **`closeness`:** Only marginally stable in shallow networks ($L \le 6$) or with tiny perturbation scale ($\sigma < 10^{-3}$), which negates cross-stream routing expressivity.
- **`kind`:** `false_step`
  - **`strategy`:** F2 — Enforcing only row-stochastic softmax on $H_l^{\text{res}}$ (skipping iterative Sinkhorn column normalization) to save compute.
  - **`breaks_at`:** Any asymmetric logits at $\tau = 0.25$: max column sum spikes to `3.4951`, spectral norm exceeds `1.2841`, and stream-mean drift jumps to `1.1686`.
  - **`salvage`:** Row-softmax is valid only for the single-vector $H_l^{\text{pre}}$ gather weights, never for the $n \times n$ recurrent $H_l^{\text{res}}$ mixing matrix.
  - **`closeness`:** Never preserves stream mean unless the matrix is symmetric or doubly-stochastic.
- **`kind`:** `hardware_wall`
  - **`strategy`:** F3 — Implementing mHC residual gather, mixing, and scatter as 3 separate unfused PyTorch/CUDA kernels.
  - **`breaks_at`:** Residual HBM traffic triples (`24,576 B` vs `8,192 B`/layer), turning the $n$-stream residual highway into a memory-bandwidth bottleneck.
  - **`salvage`:** Serves as an exact golden reference for forward/backward parity testing of `Algo 2`.
  - **`closeness`:** Uncompetitive for all $n \ge 2$ on HBM-bandwidth-bound GPUs.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Implement a warp-persistent Triton kernel fusing `sinkhorn_log_domain` ($n \le 8$) directly into the epilogue of the `FusedRegisterTileMHCKernel` backward pass.
- [ ] Compose `LogDomainSinkhornMHCKernel` with Pipeline-Parallelism (`pipeline-bubble-zero-v-schedule/`) to verify $n$-stream activation communication overlap.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 46 (mHC Doubly-Stochastic Residual Routing):** `[Empirical Note — Promising]` `LogDomainSinkhornMHCKernel` (`1.000000000000` depth-64 spectral norm, `1.00e-12` marginal error, `8.88e-16` stream-mean drift) and `FusedRegisterTileMHCKernel` (`4.44e-16` fwd / `1.42e-14` bwd parity, `3.0x` HBM reduction) prevent unconstrained HC signal explosion (`F1`, `35,255.5x`), row-softmax column amplification (`F2`, `3.495x`), and unfused `3x` HBM amplification (`F3`) (`hyper-connections-mhc-residual/`, 10 Lean 4.36.0 theorems).
