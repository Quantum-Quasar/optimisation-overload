# Ledger: Dynamic 2:4 Semi-Structured Activation + Weight Dual-Sparsity on Sparse TC
- **Directory:** `sparse-2-4-activation-pruning-tc/`
- **Audit Section(s):** `Wave 52 — Dynamic 2:4 Semi-Structured Activation + Weight Dual-Sparsity on Sparse TC`
- **Verification Contract:** `python3 sparse-2-4-activation-pruning-tc/verify.py` (`PASS`), `/usr/bin/lean sparse-2-4-activation-pruning-tc/proofs.lean` (`PASS`), `pytest -q sparse-2-4-activation-pruning-tc/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 52 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Online-24-DualSparse-TC`** | `[PROMISING]` | `9/16` BF16 operand footprint, `0` structural 2:4 violations, `< 1e-13` `mma.sp` parity, `>= 1.75x` faster than dense GEMM. | Exact on masked GEMM (`< 1e-13`), lossy on unmasked | Optimal for well-conditioned activations without 3-in-4 outlier collisions |
| **`Salience-Protected-24-Steer`** | `[PROMISING]` | Cuts `±12σ` 3-in-4 outlier relative error by `> 3x` vs D3 while sustaining `>= 1.70x` speedup over D1 and `>= 10x` over D2. | Bounded-error approx (exact on top-1.5% outliers) | Requires 1.5% dense residual channel branch |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving `9/16` ratio, `1.5x` CSR bloat, and pigeonhole outlier drop. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Dense-GEMM-NoSparsity`** | `[NOT PROMISING]` | `1.0x` baseline throughput; leaves `2.0x` Sparse TC hardware idle. | Exact dense baseline | Underutilizes Hopper/Blackwell Sparse TCs |
| **Dead End D2: `Unstructured-50pct-Random-Mask`** | `[NOT PROMISING]` | `1.5x` larger memory than dense (INT32 CSR indices) + `0%` Sparse TC util; `>= 10x` slower. | Lossy + hardware-incompatible | Unstructured sparsity cannot map to `mma.sp` |
| **Dead End D3: `Naive-24-NoOutlierGuard-NoRescale`** | `[NOT PROMISING]` | `> 20%` relative output error under `±12σ` 3-in-4 outlier collisions. | Lossy (catastrophic on outliers) | Pigeonhole principle forces dropping at least 1 outlier per 3-in-4 group |

## Reusable Verified Primitives (For Other Problems)
- **`compress_2_4_fp64`** & **`sparse_tc_mma_2_4_gemm_fp64`** (`sparse-2-4-activation-pruning-tc/simulator.py`): Exact 2-bit metadata-packed `mma.sp` GEMM reference (`< 1e-13` parity, `0` structural violations).
- **Lean 4.36.0 Sparse 2:4 Theorems (`sparse-2-4-activation-pruning-tc/proofs.lean`)**: 10 zero-dependency theorems including `sparse24_exact_9_16_ratio` and `outlier_pigeonhole_forced_drop`.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D2 — Apply unstructured 50% magnitude pruning stored in CSR format on GPU.
  - **`breaks_at`:** INT32 CSR column indices inflate storage to `96 G` bits (`1.5x` larger than `64 G` dense BF16) and disqualify `mma.sp`, falling back to SIMT (`>= 10x` slower).
  - **`salvage`:** Magnitude-based pruning criterion transfers directly to 2:4 groupwise top-2 selection.
  - **`closeness`:** Enforce hardware 2:4 group structure with 2-bit metadata (`Online-24-DualSparse-TC`).
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D3 — Apply blind 2:4 activation masking across all channels without outlier protection or variance rescaling.
  - **`breaks_at`:** When 3 `±12σ` outlier channels land in the same 4-element group, pigeonhole Theorem 5 forces dropping at least 1 outlier, yielding `> 20%` relative output error.
  - **`salvage`:** The 2:4 `mma.sp` kernel remains fast and exact on the remaining `> 98%` non-outlier channels.
  - **`closeness`:** Split top `~1.5%` salient 4-groups into a dense residual branch (`Salience-Protected-24-Steer`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Combine `Salience-Protected-24-Steer` with Hadamard rotation preprocessing to disperse `±12σ` outliers before 2:4 masking.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 52 (Dynamic 2:4 Activation + Weight Dual-Sparsity):** `[Empirical Note — Promising]` `Online-24-DualSparse-TC` and `Salience-Protected-24-Steer` deliver `>= 1.70x` speedup over dense B200 GEMMs (`9/16` operand footprint, `< 1e-13` `mma.sp` parity) while cutting `±12σ` outlier error by `> 3x` with `10` Lean 4.36.0 proofs (`sparse-2-4-activation-pruning-tc/`).
- **Wave 52:** `[Empirical Note — Not Promising / Falsified]` Unstructured 50% CSR masking (`1.5x` memory bloat, `>= 10x` slower) and blind 2:4 activation pruning without outlier protection (`> 20%` relative error on 3-in-4 collisions) are falsified (`sparse-2-4-activation-pruning-tc/`).
