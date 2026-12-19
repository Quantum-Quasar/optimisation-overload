# Ledger: Asynchronous Distributed Shampoo/K-FAC Kronecker Preconditioner Inversion
- **Directory:** `shampoo-kfac-distributed-async/`
- **Audit Section(s):** Wave 31 — Asynchronous Distributed Second-Order Optimizers
- **Verification Contract:** `python3 shampoo-kfac-distributed-async/verify.py` (`PASS`) + `/usr/bin/lean shampoo-kfac-distributed-async/proofs.lean` (`PASS`, 9 theorems, 0 `sorry`) + `pytest -q shampoo-kfac-distributed-async/` (`PASS`, 5 tests)
- **Last Updated:** Wave 31 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Async-Amortized-Shampoo-Coupled-Newton`** (Distributed Ownership + $\tau=16$ Overlap + Drift-Adaptive Coupled-Newton) | `[PROMISING]` | **0.00 ms** exposed stall (`180.00 ms` step vs `221.99 ms` Sync-Distributed and `1492.85 ms` Sync-AllReduce-Full, **8.29x faster**); **15x** fewer eigendecompositions (16 vs 240); loss ratio `0.01607` (**-18.6%** vs AdamW `0.01976`). | Exact FP64 `eigh` parity (`<1e-11`); deterministic fixed-seed sim + Lean 4 overlap & contraction theorems. | Requires $T_{\text{eig}} / (P \cdot \tau) + T_{\text{comm}}/\tau \le T_{\text{step}}$ and safeguarded Newton step size. |
| **`Block-Kronecker-Async-KFAC-Hybrid`** ($B=1024$ Block-Diagonal Kronecker + Async Swap + Block Coupled-Newton) | `[PROMISING]` | Exact **16.0x** eigendecomposition FLOP reduction (`0.00537` vs `0.08590` TFLOPs/step) and **4.0x** factor memory reduction (`2.15 GB` vs `8.59 GB`); **0.00 ms** exposed stall (`0.416 ms` bg); loss ratio `0.01207` (**-38.9%** vs AdamW). | Exact algebraic $K^2$ FLOP & $K\times$ memory proofs in Lean 4; deterministic fixed-seed convergence. | Trades cross-block off-diagonal correlations for $K^2\times$ cubic speedup; optimal when $d \ge 2048$. |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | 9 theorems verified with 0 `sorry`, 0 custom axioms, 0 warnings (`Init` only). | Machine-checked exact `Nat` arithmetic. | Covers block FLOP/memory reductions, zero-stall overlap, Newton contraction, damping monotonicity, and D1/D2 bounds. |
| **`Unregularized-Stale-Shampoo`** (Dead End D1: $\tau=64$, $\epsilon=10^{-8}$, no refinement) | `[NOT PROMISING]` | Catastrophically diverges after curvature rotation at step 50 (`loss_ratio = 797,157.93`, `diverged = 1.0`). | Deterministic FP64 counterexample + Lean 4 Theorem 9. | Breaks when eigenbasis rotates faster than $\tau$ without drift-adaptive Tikhonov damping or Newton refinement. |
| **`Sync-AllReduce-Full-Shampoo`** (Dead End D2: Replicated Synchronous $\tau=1$ Full Eigendecomposition) | `[NOT PROMISING]` | Exposes **1312.85 ms** synchronous stall/step (`87.96` TFLOPs/step), inflating step time to `1492.85 ms` (**8.29x slower**). | Exact roofline/FLOP model + Lean 4 Theorem 8. | Breaks because $O(L d^3)$ synchronous eigendecomposition exceeds step compute time by $>7\times$. |

## Reusable Verified Primitives (For Other Problems)
- **`Safeguarded Coupled-Newton Inv-Fourth-Root Step`** (`coupled_newton_inv_fourth_root_step` in `shampoo-kfac-distributed-async/simulator.py`): Cheap $O(d^3)$ (or $O(K B^3)$) matmul-only warm-start refinement for stale $(L + \epsilon I)^{-1/4}$ factors with spectral-residual step safeguarding.
- **`Block-Kronecker K^2 Reduction Identity`** (`block_kronecker_cubic_reduction` & `block_kronecker_memory_reduction` in `shampoo-kfac-distributed-async/proofs.lean`): Exact $K^2\times$ cubic FLOP and $K\times$ memory reduction for any blocked matrix-root optimizer (Shampoo, SOAP, K-FAC).
- **`Zero-Stall Async Amortization Condition`** (`zero_stall_overlap_condition` in `shampoo-kfac-distributed-async/proofs.lean`): Exact sufficient condition $T_{\text{bg}} \le T_{\text{step}}$ for 0 exposed preconditioner stall.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** `Unregularized-Stale-Shampoo` — freeze exact inverse fourth roots $L_{t-\tau}^{-1/4}, R_{t-\tau}^{-1/4}$ for $\tau = 64$ steps with minimal fixed damping $\epsilon = 10^{-8}$ and no warm-start refinement.
  - **`breaks_at`:** Eigenbasis rotation at step 50 with $\tau = 64$ and $\epsilon = 10^{-8}$; stale inverse roots amplify newly aligned high-curvature directions, causing loss to explode to `1e12` (`loss_ratio = 797,157.93`).
  - **`salvage`:** Amortizing eigendecomposition to $\tau = 16$ is completely stable once paired with drift-adaptive Tikhonov damping $\epsilon_0(1 + 4\Delta_F)$ and 1-step safeguarded Coupled-Newton refinement (`loss_ratio = 0.01607`).
  - **`closeness`:** Only stable on stationary quadratics with fixed eigenbasis and $\kappa \ll 100$.

- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** `Sync-AllReduce-Full-Shampoo` — replicate full $4096 \times 4096$ Kronecker factors across all 64 DP ranks and run synchronous `eigh` every step ($\tau = 1$) on the critical path.
  - **`breaks_at`:** At 64 layers, $d = 4096$, `67 TFLOP/s` FP32 GPU throughput: `87.96 TFLOPs/step` of synchronous `eigh` adds `1312.85 ms` of exposed stall (`1492.85 ms` total step time vs `180.00 ms` compute, **8.29x slowdown**).
  - **`salvage`:** Distributing layer ownership across $P = 64$ ranks cuts per-rank `eigh` by $64\times$, and amortizing over $\tau = 16$ + blocking $B = 1024$ drops background cost to `0.416 ms/step` (`0.00 ms` exposed stall).
  - **`closeness`:** Only viable for tiny models ($d \le 512$) where $O(d^3)$ `eigh` is $< 1\%$ of GEMM time.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Combine `Block-Kronecker-Async-KFAC-Hybrid` with FP8/BF16 master-free momentum (`muon-newton-schulz-fp8-comm/`) to test memory + convergence composition.
- [ ] Dynamic staleness controller $\tau(t)$ driven by live factor drift $\Delta_F$.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 31 / Distributed Second-Order Optimizers:** `[Empirical Note — Promising]` `Async-Amortized-Shampoo-Coupled-Newton` and `Block-Kronecker-Async-KFAC-Hybrid` (`shampoo-kfac-distributed-async/`) achieve **0.00 ms** exposed stall (8.29x faster than synchronous replicated Shampoo), exact **16x** eigendecomposition FLOP and **4x** memory reductions at $d=4096, B=1024$, and beat AdamW-Diag by 18.6%–38.9% in final loss ratio, backed by 9 Lean 4.36.0 theorems.
- **Wave 31 / Distributed Second-Order Optimizers:** `[Empirical Note — Not Promising / Falsified]` Unregularized stale Shampoo ($\tau=64, \epsilon=10^{-8}$) diverges catastrophically on rotated curvature (`loss_ratio = 797,157.93`), and synchronous replicated full Shampoo exposes `1312.85 ms/step` stall.
