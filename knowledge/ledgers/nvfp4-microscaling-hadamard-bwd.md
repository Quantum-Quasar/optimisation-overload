# Ledger: NVFP4 E2M1 Microscaling + Randomized Hadamard Backward Pass
- **Directory:** `nvfp4-microscaling-hadamard-bwd/`
- **Audit Section(s):** Wave 35 — NVFP4 E2M1 Microscaling (Block=16, FP8 E4M3) & Unbiased Stochastic Rounding
- **Verification Contract:** `python3 nvfp4-microscaling-hadamard-bwd/verify.py` (`PASS`) + `/usr/bin/lean nvfp4-microscaling-hadamard-bwd/proofs.lean` (`PASS`, 10 theorems, 0 `sorry`) + `pytest -q nvfp4-microscaling-hadamard-bwd/` (`PASS`)
- **Last Updated:** Wave 35 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`NVFP4-RHT16-SR-Bwd`** (Block-16 RHT + FP8 E4M3 + Unbiased E2M1 SR) | `[PROMISING]` | **4.50 bits/elem** (**3.56x** vs BF16); **23.09x** lower accum-64 MSE (`1.1168` vs `25.7892`) & **4.81x** lower bias vs Naive RTN; **1.83x** lower single-step MSE (`71.41` vs `130.96`) vs UE8M0-NoRHT. | Exact RHT-16 inner product (`2.13e-14`), exact SR unbiasedness & variance bound in Lean 4. | Optimal for unit-scale backward passes with activation outliers; underflows if `grad_scale <= 1e-4` without global scale. |
| **`DualScale-RHT-Adaptive-SR`** (FP32 Global Scale + Local FP8 E4M3 + RHT-16 + SR) | `[PROMISING]` | Matches NVFP4-RHT16-SR at unit scale (`accum64_mse = 1.0111`) and cuts `grad_scale=1e-4` bias by **10.20x** (`0.0532` vs `0.5426`). | Exact 2-level dequantization + unbiased SR. | Covers full $10^{-5}$ to $10^{2}$ gradient dynamic range at negligible 1-scalar/tensor overhead. |
| **`Naive-NVFP4-RTN-Bwd`** (Dead End D1: RTN without RHT or SR) | `[NOT PROMISING]` | Persistent bias `0.1376` and `accum64_mse = 25.7892` (**23.09x** worse than RHT16-SR) due to deterministic zero-absorption. | Exact deterministic RTN + Lean 4 zero-absorption lemma. | Breaks in multi-microbatch backward accumulation where deterministic bias never averages out. |
| **`UE8M0-NoHadamard-SR-Bwd`** (Dead End D2: MXFP4 Block=32 UE8M0 without RHT) | `[NOT PROMISING]` | **1.83x** higher single-step MSE (`130.96` vs `71.41`) and **1.54x** higher accum-64 MSE (`1.7144` vs `1.1168`). | Exact UE8M0 ceiling scale + Lean 4 `4x` variance inflation theorem. | Breaks whenever outlier amplitude sits just above $6 \cdot 2^k$ (forcing $2\times$ scale jump across 32 lanes). |

## Reusable Verified Primitives (For Other Problems)
- **`RHT-16 Orthonormal Block Rotation` (`apply_rht16`, `H16_ORTH`)**: Exact inner-product-preserving block-16 Hadamard transform (`err = 2.13e-14`) cutting 1-sparse spike max-squared magnitude by $16\times$ (`nvfp4-microscaling-hadamard-bwd/simulator.py`, `proofs.lean`).
- **`Unbiased E2M1 Stochastic Rounder` (`quantize_e2m1_sr`)**: Provably unbiased grid rounder with tight variance bound $\text{Var} \le (q_1 - q_0)^2/4$ (`sr_exact_unbiasedness`, `sr_variance_upper_bound`).
- **`Two-Level FP32 + FP8 E4M3 Microscaling` (`quantize_microscale_blocks(..., use_global_scale=True)`)**: Eliminates FP8 E4M3 subnormal underflow (`< 2^-9`) on tiny gradients while keeping $4.50$ bits/elem.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** `Naive-NVFP4-RTN-Bwd` — apply block-16 NVFP4 with deterministic round-to-nearest directly to backward pass tensors without Hadamard rotation or stochastic rounding.
  - **`breaks_at`:** Under $13\sigma$ activation outliers, non-outlier coordinates with $|x| < 0.25 \cdot s$ deterministically round to $0.0$ on every micro-batch, locking relative gradient bias at `0.1376` and `accum64_mse = 25.7892` (**23.09x worse** than `NVFP4-RHT16-SR-Bwd`).
  - **`salvage`:** Deterministic RTN remains useful for the **forward pass** where zero-mean unbiasedness across micro-batches is unnecessary and single-step variance matters more than bias.
  - **`closeness`:** Only viable when activations are strictly Gaussian ($< 3\sigma$, zero outliers) and gradient norms stay well above the E2M1 subnormal floor.

- **`kind`:** `known_barrier`
  - **`strategy`:** `UE8M0-NoHadamard-SR-Bwd` — use MXFP4 block=32 power-of-2 UE8M0 scales with unbiased stochastic rounding but no Hadamard rotation.
  - **`breaks_at`:** Whenever a block's max amplitude exceeds $6 \cdot 2^k$ (e.g. $13.0 > 12.0$), UE8M0 jumps the scale by $2\times$ ($4\times$ variance ceiling) across all 32 elements, inflating single-step MSE by **1.83x** (`130.96` vs `71.41`).
  - **`salvage`:** The unbiased E2M1 stochastic rounding step itself is valid and transfers directly to FP8 E4M3 + RHT-16.
  - **`closeness`:** Competitive only on pre-rotated, outlier-free tensors whose block maxima happen to sit tightly below powers of 2.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend block-16 RHT to fused 2D-tile Hadamard ($H_{16}$ on both $M$ and $K$ axes) for weight-gradient vs activation-gradient symmetry.
- [ ] Quantify exact Blackwell `tcgen05` / `tcgen06` fused RHT-16 + E4M3 scale-generation SMEM latency overhead.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 35 / NVFP4 Backward Pass:** `[Empirical Note — Promising]` `NVFP4-RHT16-SR-Bwd` + `DualScale-RHT-Adaptive-SR` (`nvfp4-microscaling-hadamard-bwd/`) achieves **4.50 bits/elem** (3.56x vs BF16), **23.09x** lower accumulated-64 gradient MSE vs RTN, **1.83x** lower single-step MSE vs UE8M0-NoRHT, and **10.20x** lower bias on $10^{-4}$-scale gradients, backed by 10 pure Lean 4.36.0 theorems.
- **Wave 35 / NVFP4 Backward Pass:** `[Empirical Note — Not Promising / Falsified]` Deterministic RTN NVFP4 suffers persistent zero-absorption bias (`0.1376`, 23.09x worse accum MSE), and unrotated UE8M0 block-32 suffers $1.83\times$ higher single-step variance due to power-of-2 scale inflation.
