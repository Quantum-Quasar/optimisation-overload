# Ledger: Joint Activation-Weight Channel-Wise Smoothing ($\alpha^*$) Convex Optimization
- **Directory:** `awq-smoothquant-channel-scale-opt/`
- **Audit Section(s):** `Wave 62 — Joint Activation-Weight Channel-Wise Smoothing (alpha*) Convex Optimization`
- **Verification Contract:** `python3 awq-smoothquant-channel-scale-opt/verify.py` (`PASS`), `/usr/bin/lean awq-smoothquant-channel-scale-opt/proofs.lean` (`PASS`), `pytest -q awq-smoothquant-channel-scale-opt/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 62 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`LogConvex-AlphaStar-Opt`** | `[PROMISING]` | `>= +14.00 dB` SQNR vs RTN-NoSmooth (`14.02–16.35 dB`) across 50x–75x outlier INT4/FP4 layers. | Exact FP64 scaling (`< 1e-11`); lossy 4-bit quant | Closed-form AM-GM optimal per-channel balance; zero search overhead |
| **`AWQ-SmoothQuant-Joint-Coordinate-FP4`** | `[PROMISING]` | `>= +14.30 dB` SQNR vs RTN-NoSmooth (`14.32–16.48 dB`), `>= +1.72 dB` vs Alpha=1.0, strictly matching/beating Uniform-Alpha05 on all workloads. | Exact FP64 scaling (`< 1e-11`); lossy 4-bit quant | Captures outlier/bulk asymmetry and channel salience via monotone coordinate refinement |
| **Strong Baseline B1: `Uniform-Alpha05-SmoothQuant`** | `[MIXED]` | `14.17–16.34 dB` SQNR; strong baseline but consistently dominated by Alg 2 on heterogeneous layers. | Exact FP64 scaling (`< 1e-11`); lossy 4-bit quant | Global $\alpha=0.5$ ignores outlier/bulk regime split and FP4 grid asymmetry |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving AM-GM optimality, cliff suboptimality, and exact diagonal equivalence. | Exact (machine-checked) | Unconditional over exact `Int`/`Nat` arithmetic |
| **Dead End D1: `RTN-NoSmooth-INT4`** | `[NOT PROMISING]` | Collapses to `-0.00 to 0.33 dB` SQNR (`> 20x` higher MSE than Alg 2) under 50x–75x channel outliers. | Approximate (4-bit) | Single outlier channel stretches per-token scale, zeroing bulk channels |
| **Dead End D2: `Aggressive-Alpha10-ActivationOnly`** | `[NOT PROMISING]` | `9.42–14.63 dB` SQNR (`1.72–4.90 dB` worse than Alg 2; `> 1.4x–3.1x` higher MSE). | Approximate (4-bit) | Dumping 100% of 50x–75x activation range into weights crushes bulk weight precision |

## Reusable Verified Primitives (For Other Problems)
- **`solve_logconvex_alpha_star`** (`awq-smoothquant-channel-scale-opt/simulator.py`): Closed-form $O(d_{\text{in}})$ AM-GM log-convex channel scale solver composable with W4A4 INT4/FP4 GEMM kernels.
- **`solve_awq_smoothquant_joint_coord`** (`awq-smoothquant-channel-scale-opt/simulator.py`): Monotone salience-weighted outlier/bulk coordinate refiner for offline PTQ calibration.
- **Lean 4.36.0 AM-GM & Cliff Theorems (`awq-smoothquant-channel-scale-opt/proofs.lean`)**: `am_gm_int_squares`, `unbalanced_cliff_strictly_worse`, and `coord_refinement_monotone`.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D1 — Apply per-token RTN INT4/FP4 quantization directly without channel smoothing.
  - **`breaks_at`:** Systematic activation outliers `>= 50x` median inflate per-token squared quantization step by `>= 2500x`, collapsing SQNR to `~0 dB` (`> 20x` output MSE blowup).
  - **`salvage`:** Symmetric INT4 and FP4-E2M1 quantizers remain exact and fast once paired with diagonal smoothing.
  - **`closeness`:** Works only on near-Gaussian activations (`outlier_scale < 3x`); requires channel-wise smoothing (`LogConvex-AlphaStar-Opt`) for LLM layers.
- **`kind`:** `false_step`
  - **`strategy`:** Dead End D2 — Set global $\alpha = 1.0$ (`s_j = max(|X_j|)`) to completely flatten activations before 4-bit quantization.
  - **`breaks_at`:** At `50x–75x` outlier ratios, multiplying weights by `s_j` stretches per-row weight dynamic range excessively, degrading SQNR by `1.72–4.90 dB` (`> 1.4x–3.1x` higher MSE) vs Alg 2.
  - **`salvage`:** Demonstrates the upper boundary of the convex $\alpha \in [0,1]$ trade-off.
  - **`closeness`:** Only viable for W16A4 (unquantized FP16 weights); fails in W4A4 where both operands share 4-bit dynamic range.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `AWQ-SmoothQuant-Joint-Coordinate-FP4` with block-microscaled `MXFP4`/`NVFP4` (group size 16/32) and verify fused diagonal scaling into RMSNorm weights.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 62 (Joint Channel-Wise Smoothing $\alpha^*$):** `[Empirical Note — Promising]` `LogConvex-AlphaStar-Opt` and `AWQ-SmoothQuant-Joint-Coordinate-FP4` recover `>= +14.30 dB` SQNR over unsmoothed INT4/FP4 RTN and beat $\alpha=1.0$ by `>= +1.72 dB` across 50x–75x outlier layers, backed by 10 Lean 4.36.0 proofs (`awq-smoothquant-channel-scale-opt/`).
- **Wave 62:** `[Empirical Note — Not Promising / Falsified]` Unsmoothed RTN (`~0 dB`, `> 20x` MSE) and activation-only $\alpha=1.0$ scaling (`> 1.4x–3.1x` MSE) suffer severe quantization cliffs in W4A4 INT4/FP4 (`awq-smoothquant-channel-scale-opt/`).
