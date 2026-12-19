# Ledger: Lightweight ABFT Checksums for Silent Data Corruption (SDC) Detection
- **Directory:** `silent-data-corruption-checksum/`
- **Audit Section(s):** `Sec 4.7 / Reliability & Fault Tolerance`
- **Verification Contract:** `python3 silent-data-corruption-checksum/verify.py` (`PASS`)
- **Last Updated:** Wave 21 / Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `RandWeight-ABFT-Guard` (FP8 E4M3 & BF16 GEMM, `r=3`) | `[PROMISING]` | `0.220%` FLOP overhead at `4096^3` (`455×` lower than DMR); `100.0%` TPR on BF16 & `99.75%` on FP8 (`100%` bitflip/NaN/burst, `99.0%` paired cancellation); `0.0%` clean FPR | Exact FP64 identity (`1.705e-13`); adaptive Higham bound on FP8/BF16 | Sub-`0.5%` overhead holds for GEMM `M, N, K >= 2048` (`r=3`) |
| `RandWeight-ABFT-Guard` (BF16 Scaled Dot-Product Attention) | `[PROMISING]` | `0.0%` clean FPR, `100.0%` bit-flip TPR, `100.0%` paired-cancellation TPR (vs `0.0%` for naive unweighted ABFT) | Coherence-aware Higham bound | Uses row-coherence scaling for non-negative softmax weights `P >= 0` |
| 10K–100K GPU Cluster Goodput (30-day frontier run) | `[PROMISING]` | `99.74%` goodput (10K GPUs) and `99.40%` (100K GPUs) vs DMR `49.96%` (`1.50M` wasted GPU-days) and Unprotected `0.0%–40.0%` | Analytical + empirical TPR | Assumes `1.5e-5` SDC/GPU-hr & 4-hr rollback per undetected SDC |
| Pure Lean 4 `Init` Formal Proofs (`proofs.lean`) | `[PROMISING]` | `8` machine-checked pure `Init` theorems (`0 sorry`, `0 Mathlib`, `0` custom axioms) | Machine-checked | Proves ABFT bilinearity/associativity, single-entry detection, cancellation blind spot, `<1%` overhead, and `d^r` FN decay |
| Full Dual Modular Redundancy (DMR) | `[NOT PROMISING]` | Permanent `100.0%` FLOP tax (`2.0×` compute) caps 100K-GPU goodput at `49.96%`, wasting `1,501,250` GPU-days over 30 days | Bit-exact (`100%` TPR, `0%` FPR) | Halves effective cluster throughput regardless of SDC rate |
| Naive Unweighted All-Ones ABFT (`e = [1,...,1]`) | `[NOT PROMISING]` | `0.0%` TPR (`100%` blind spot) on opposite-sign paired corruptions `(+delta, -delta)` across FP8 GEMM, BF16 GEMM, and BF16 Attention | Exact cancellation blind spot | Equal weights cancel opposite-sign errors identically; low-prec accumulation overflows on large `M` |
| Static Tight Threshold ABFT (`tau_static = 1e-2`) | `[NOT PROMISING]` | `100.0%` false-positive rate on clean FP8 E4M3 and clean BF16 GEMMs | Uncalibrated tolerance | Ignores Higham `u_prec / sqrt(12)` and operand norm scaling |
| Unprotected Execution (10K–100K GPUs) | `[NOT PROMISING]` | `0.0%` SDC detection causes `108–1080` silent corruptions/month, collapsing goodput to `40.0%` (10K GPUs) and `0.0%` (100K GPUs) | None | Multi-hour cluster-wide rollbacks overwhelm wall-clock at 100K GPUs |

## Reusable Verified Primitives (For Other Problems)
- **`guard_randweight_abft`** (`silent-data-corruption-checksum/guards.py`): FP32 Rademacher/prime-modulated randomized ABFT checksum (`r = 3`, `0.220%` overhead at `4096^3`) with coherence-aware Higham rounding tolerance (`0.0%` clean FPR on FP8/BF16 GEMM and Attention).
- **`verify_exact_fp64_abft_identity` & `gemm_abft_flop_overhead`** (`silent-data-corruption-checksum/guards.py`): Exact FP64 associativity parity test (`< 1e-11`) and closed-form FLOP overhead `r * (1/M + 1/N + 1/K)`.
- **ABFT Pure Lean 4 `Init` Proof Suite** (`silent-data-corruption-checksum/proofs.lean`): 8 reusable algebraic & complexity theorems (`abft_vector_bilinearity`, `abft_gemm_associativity_2x2`, `single_entry_corruption_detectable`, `unweighted_cancellation_blind_spot`, `distinct_weight_breaks_cancellation`, `abft_sub_one_percent_overhead`, `abft_strictly_beats_dmr_flops`, `multi_vector_fn_decay`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Full Dual Modular Redundancy (`guard_dmr`) duplicating every Tensor Core GEMM/Attention call.
  - **`breaks_at`:** `100.0%` permanent FLOP overhead (`2.0×` compute), capping 100K-GPU cluster goodput at `49.96%` and wasting `1,501,250` GPU-days over a 30-day run (vs `18,065` GPU-days for `RandWeight-ABFT-Guard`).
  - **`salvage`:** Re-executing a *flagged* GEMM after an ABFT alarm (`< 0.01%` of steps) uses DMR as a cheap confirmation/recovery step.
  - **`closeness`:** Use DMR only selectively on ABFT-flagged operations, never unconditionally.
- **`kind`:** `counterexample`
  - **`strategy`:** Naive unweighted all-ones checksum `e = [1, ..., 1]` (`guard_naive_unweighted_abft`).
  - **`breaks_at`:** Paired opposite-sign corruptions `(+delta, -delta)` in the same column produce identically `0` residual (`0.0%` TPR across FP8 GEMM, BF16 GEMM, and BF16 Attention; Lean 4 Theorem 4), collapsing 100K-GPU goodput to `0.0%` when `25%` of faults are paired.
  - **`salvage`:** Single-entry non-canceling bit-flips and NaN/Inf faults are still caught at `0.073%` FLOP overhead.
  - **`closeness`:** Replace `e = [1, ..., 1]` with `r >= 3` independent Rademacher/prime-modulated FP32 weight vectors (`RandWeight-ABFT-Guard`, Lean 4 Theorem 5 & 8).
- **`kind`:** `regime_inversion`
  - **`strategy`:** Static tight checksum residual threshold (`guard_static_tight_threshold_abft`, `tau_static = 1e-2`) without Higham rounding-error scaling.
  - **`breaks_at`:** Clean FP8 E4M3 (`u = 6.25e-2`) and BF16 (`u = 3.91e-3`) GEMMs at `M = N = K = 128` immediately exceed `1e-2` from benign quantization noise, causing `100.0%` false-positive rate (`> 50%` threshold violated on every step).
  - **`salvage`:** Tight static thresholds (`1e-11`) remain valid only in FP64 (`u = 1.11e-16`).
  - **`closeness`:** Scale tolerance adaptively via `6.5 * (u_prec / sqrt(12)) * ||W * ||A_i||_2||_2 * ||B_j||_2 * coh_scale` to achieve `0.0%` clean FPR.
- **`kind`:** `known_barrier`
  - **`strategy`:** Unprotected Tensor Core execution on 10K–100K GPU clusters (`guard_unprotected`).
  - **`breaks_at`:** At `1.5e-5` SDC/GPU-hr with 4-hour rollback penalty, 100K GPUs suffer `36` SDCs/day (`1,080` in 30 days), driving effective goodput to `0.0%` (`3.0M` wasted GPU-days).
  - **`salvage`:** `0.0%` FLOP overhead is acceptable only on tiny single-node runs (`<= 8` GPUs) where MTTF exceeds run duration.
  - **`closeness`:** Add `< 0.5%` inline `RandWeight-ABFT-Guard` to eliminate multi-hour rollbacks.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Fuse `W @ C` epilogue reduction directly into CUTLASS/Triton FP8 GEMM epilogue to eliminate extra HBM read of `C`.
- [ ] Compose `RandWeight-ABFT-Guard` with `fp8-fp4-microscaling-formats` (MXFP4 block-scaled GEMM) to calibrate Higham $\tau_{\text{err}}$ for 4-bit microscaled tensors.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Sec 4.7 (Reliability & Fault Tolerance):** `[Empirical Note — Promising]` `RandWeight-ABFT-Guard` (`r=3` Rademacher/prime-modulated FP32 checksums + coherence-aware Higham rounding tolerance) detects `100.0%` of BF16 and `99.75%` of FP8 GEMM SDCs (and `100.0%` on BF16 Attention) with `0.0%` clean FPR at `0.220%` FLOP overhead (`4096^3`), preserving `99.40%` goodput on 100K-GPU clusters vs `49.96%` for DMR and `0.0%` for unprotected runs, backed by 8 pure Lean 4 `Init` theorems.
- **Sec 4.7 (Reliability & Fault Tolerance):** `[Empirical Note — Not Promising / Falsified]` Full DMR (`100%` FLOP tax, `1.50M` wasted GPU-days), unweighted all-ones ABFT (`0.0%` TPR on opposite-sign paired corruptions), and static tight-threshold ABFT (`100.0%` clean FPR on FP8/BF16) all fail at frontier scale.
