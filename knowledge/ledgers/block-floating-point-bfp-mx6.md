# Ledger: Shared-Exponent Block Floating Point (MX6 / BFP-12) Systolic Array Pareto
- **Directory:** `block-floating-point-bfp-mx6/`
- **Audit Section(s):** Wave 51 — Shared-Exponent BFP (MX6 / BFP-12) Systolic Array Area-Energy Pareto vs FP8/FP4
- **Verification Contract:** `python3 block-floating-point-bfp-mx6/verify.py` (`PASS`) + `/usr/bin/lean block-floating-point-bfp-mx6/proofs.lean` (`PASS`, 10 theorems, 0 `sorry`) + `pytest -q block-floating-point-bfp-mx6/` (`PASS`)
- **Last Updated:** Wave 51 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`MX6-DualTile-SharedExp-Systolic`** ($B=32$ FWHT + 6-bit BFP + Shared E8M0) | `[PROMISING]` | Outlier RMSE **`0.04215`** (`7.04x` < MXFP4 `0.29654`), `21.875%` less memory than FP8, **`14.29 TOPS/W`** (`1.79x` FP8) & `1.87x` area density. | `1.42e-14` FWHT isometry + 10 Lean 4.36.0 theorems. | Sweet spot on the accuracy-vs-TOPS/W Pareto frontier between MXFP4 and FP8. |
| **`BFP12-Hybrid-CSA-Pareto`** ($B=16$ 12-bit BFP + Shared E8M0 CSA) | `[PROMISING]` | Outlier RMSE **`0.000711`** (near-FP16), **`6.25 TOPS/W`** (`1.94x` FP16) & `1.88x` area density (`34` vs `64 um^2/MAC`). | Exact integer block-dot factoring proved in Lean 4. | Ideal drop-in replacement for FP16 in attention/output layers without loss of precision. |
| **`Unrotated-LargeBlock-BFP-B128`** (Dead End D1) | `[NOT PROMISING]` | Outlier RMSE explodes to **`0.10908`** (`2.59x` worse than MX6-Hadamard) as a single $\pm 12\sigma$ outlier shifts the shared exponent by 4 bits. | Deterministic counterexample + Lean 4 underflow bound. | Breaks whenever block size $B \ge 64$ meets unrotated heavy-tailed activations. |
| **`PerLane-ExpAlign-MX6-Naive`** (Dead End D2) | `[NOT PROMISING]` | `0.24 pJ/MAC` (`8.33 TOPS/W`, only **`1.04x`** FP8) because unamortized per-lane FP shifters dominate PE area/energy. | Analytical 4nm CMOS model + Lean 4 hardware-wall proof. | Shared-exponent formats require integer-CSA systolic PEs to realize silicon savings. |

## Reusable Verified Primitives (For Other Problems)
- **`Block-FWHT Inner-Product Preserving Pre-Rotation` (`fwht_inplace`, `dot_bfp`)**: Multiplier-free $O(B\log B)$ Walsh-Hadamard transform spreading sparse $\pm 12\sigma$ outliers across $B=32$ lanes with `<1e-13` isometry error before shared-exponent quantization.
- **`Shared-Exponent Integer CSA Dot` (`quantize_bfp_block`)**: Factors a $B$-element FP dot product into a pure integer MAC tree plus a single shared exponent shift (`32x` fewer alignment shifters).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** `Unrotated-LargeBlock-BFP-B128` — increase BFP block size to $B=128$ to minimize exponent metadata (`6.06` bpp) without orthogonal rotation.
  - **`breaks_at`:** Sparse $\pm 12\sigma$ activation outliers (2 channels in $K=256$) shift the shared exponent by 4 bits, leaving only `1` magnitude bit for $1\sigma$ elements and inflating GEMM RMSE to `0.10908` (`2.59x` worse than MX6-Hadamard).
  - **`salvage`:** Shared E8M0 metadata amortization works cleanly once $B \le 32$ and FWHT spreads outlier variance.
  - **`closeness`:** Viable only for strictly bounded/uniform weights with kurtosis $< 3.5$ and no outlier channels.

- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** `PerLane-ExpAlign-MX6-Naive` — execute MX6 operands inside a conventional per-lane IEEE FP8 systolic array without removing per-MAC alignment shifters.
  - **`breaks_at`:** Per-lane alignment/normalization logic consumes `~0.10 pJ/MAC` and `~11 um^2/MAC`, capping efficiency at `8.33 TOPS/W` (`1.04x` FP8) instead of `14.29 TOPS/W` (`1.79x`).
  - **`salvage`:** Memory-bandwidth savings (`21.875%` vs FP8) still hold on HBM-bound decode GEMVs.
  - **`closeness`:** Revived only by co-designing integer-CSA block-dot systolic PEs (`MX6-DualTile-SharedExp-Systolic`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Combine `MX6-DualTile-SharedExp-Systolic` with mixed-block dynamic fallback to `BFP12` for the top-2% highest-kurtosis Transformer layers.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 51 / Shared-Exponent BFP (MX6 / BFP-12):** `[Empirical Note — Promising]` `MX6-DualTile-SharedExp-Systolic` + `BFP12-Hybrid-CSA-Pareto` (`block-floating-point-bfp-mx6/`) deliver `7.04x` lower outlier RMSE than MXFP4 (`0.04215` vs `0.29654`) at `1.79x` FP8 TOPS/W (`14.29 TOPS/W`), while BFP-12 achieves `0.000711` RMSE at `1.94x` FP16 TOPS/W (10 Lean 4.36.0 theorems).
- **Wave 51 / Shared-Exponent BFP (MX6 / BFP-12):** `[Empirical Note — Not Promising / Falsified]` Unrotated $B=128$ BFP-6 suffers $2.59\times$ RMSE blowup (`0.10908`) from $\pm 12\sigma$ exponent dominance, and per-lane FP alignment shifters erase MX6's CMOS gain (`1.04x` FP8).
