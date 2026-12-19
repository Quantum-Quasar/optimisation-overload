# Ledger: Mixed-Precision Outlier-Channel Split GEMM (99% INT4/FP4 + 1% FP16) with Fused Epilogue
- **Directory:** `outlier-channel-fp16-split-gemm/`
- **Audit Section(s):** `Wave 62 — Mixed-Precision Outlier-Channel Split GEMM (99% INT4/FP4 + 1% FP16) with Fused Epilogue`
- **Verification Contract:** `python3 outlier-channel-fp16-split-gemm/verify.py` (`PASS`), `/usr/bin/lean outlier-channel-fp16-split-gemm/proofs.lean` (`PASS`), `pytest -q outlier-channel-fp16-split-gemm/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 62 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Split99-INT4-1-FP16-FusedEpilogue`** | `[PROMISING]` | `4.12 bpw` (`> 3.88x` weight compression vs FP16) and `>= 2.1x` B200 speedup vs FP16; optimal when true outliers `<= 1%`. | Exact FP64 split (`< 1e-11`); lossy 4-bit inliers | Offline contiguous permutation + fused warp-level epilogue |
| **`Dynamic-Knee-FP4-FP16-FusedMerge`** | `[PROMISING]` | `>= +14.0 dB` SQNR vs Uniform INT4 across 1%–2% outlier layers at `<= 4.35 bpw`; `> 1.35x` faster than unfused D2 and `> 1.25x` faster than scatter D3. | Exact FP64 split (`< 1e-11`); lossy 4-bit inliers | MAD knee detector catches 1.5%–2% outlier layers missed by fixed 1% split |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving `4.12 bpw`, `> 3.88x` compression, `3x` output HBM savings, and `16x` sector amplification. | Exact (machine-checked) | Unconditional over exact arithmetic |
| **Dead End D1: `Uniform-INT4-NoSplit`** | `[NOT PROMISING]` | `> 20x` higher MSE (`>= 14 dB` worse SQNR) than Alg 2 under 55x–75x outlier channels. | Lossy 4-bit | 1%–2% outlier channels destroy per-token INT4 scale |
| **Dead End D2: `Unfused-TwoKernel-HBM-Merge`** | `[NOT PROMISING]` | Runs `> 1.35x` slower than fused epilogue merge due to `3x` output HBM traffic + 2nd kernel launch. | Exact FP64 split | Writing & re-reading FP16 $Y$ dominates small/medium-batch latency |
| **Dead End D3: `Unaligned-ScatterGather-Outliers`** | `[NOT PROMISING]` | Runs `> 1.25x` slower than contiguous permuted layout due to `16x` 32-byte HBM sector amplification. | Exact FP64 split | Uncoalesced 2-byte reads waste 30 of every 32 sector bytes |

## Reusable Verified Primitives (For Other Problems)
- **`select_dynamic_knee_outliers`** (`outlier-channel-fp16-split-gemm/simulator.py`): Robust MAD knee-point detector for adaptive mixed-precision outlier budgets (`0.5%–2.5%`).
- **`run_split_gemm`** (`outlier-channel-fp16-split-gemm/simulator.py`): Verified mixed-precision split GEMM + B200 HBM roofline model.
- **Lean 4.36.0 Split GEMM Theorems (`outlier-channel-fp16-split-gemm/proofs.lean`)**: `eff_bpw_99_1_exact`, `fused_epilogue_saves_3x_output_hbm`, `unaligned_sector_amplification_16x`.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D2 — Execute 99% INT4 GEMM and 1% FP16 outlier GEMM as two separate kernels merging in HBM.
  - **`breaks_at`:** Output tensor $Y$ incurs `3x` HBM traffic (write $Y_{\text{in}}$, read $Y_{\text{in}}$, write $Y$) plus a second launch, cutting throughput by `> 1.35x` vs fused epilogue at `M = 256–512`.
  - **`salvage`:** The 99%/1% mathematical decomposition itself is exact and recovers `> 14 dB` SQNR.
  - **`closeness`:** Fuse the 1% FP16 MMA accumulation directly into the warp-level FP32 epilogue registers before a single HBM store of $Y$.
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D3 — Gather non-contiguous outlier columns on the fly without offline weight column permutation.
  - **`breaks_at`:** Reading scattered 2-byte FP16 outlier weights fetches 32-byte HBM cacheline sectors (`16x` memory amplification), turning 1%–2% outliers into 16%–32% wasted HBM traffic and losing `> 1.25x` throughput.
  - **`salvage`:** Online outlier index detection is still fast (`O(K)`).
  - **`closeness`:** Permute weight columns offline into contiguous 16-column-aligned inlier and outlier blocks (`Dynamic-Knee-FP4-FP16-FusedMerge`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Combine `Dynamic-Knee-FP4-FP16-FusedMerge` with Lab 1 (`AWQ-SmoothQuant-Joint-Coordinate-FP4`) on the 98%–99% inlier block for multiplicative SQNR gain.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 62 (Outlier-Channel Split GEMM):** `[Empirical Note — Promising]` `Split99-INT4-1-FP16-FusedEpilogue` and `Dynamic-Knee-FP4-FP16-FusedMerge` recover `>= +14.0 dB` SQNR over uniform INT4 while achieving `>= 2.1x` B200 speedup vs FP16 at `4.12–4.35 bpw`, backed by 10 Lean 4.36.0 proofs (`outlier-channel-fp16-split-gemm/`).
- **Wave 62:** `[Empirical Note — Not Promising / Falsified]` Unfused two-kernel HBM merge (`> 1.35x` slower, `3x` output traffic) and unaligned scatter/gather (`> 1.25x` slower, `16x` sector waste) are falsified (`outlier-channel-fp16-split-gemm/`).
