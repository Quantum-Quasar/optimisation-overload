# Shared-Exponent Block Floating Point (MX6 / BFP-12) Systolic Array Pareto

Wave 51 research lab analyzing shared-exponent Block Floating Point (OCP MX6 with $B=32$ and BFP-12 with $B=16$) systolic array accuracy and 4nm CMOS area-energy Pareto trade-offs against FP8 E4M3, MXFP4, and FP16.

## Pathways Tested
1. **Novel Algorithm 1 — `MX6-DualTile-SharedExp-Systolic` (`[PROMISING]`):** $B=32$ Hadamard-rotated 6-bit BFP + shared E8M0 exponent with integer CSA reduction and a single block alignment shifter.
2. **Novel Algorithm 2 — `BFP12-Hybrid-CSA-Pareto` (`[PROMISING]`):** $B=16$ 12-bit mantissa BFP + shared E8M0 exponent targeting near-FP16 accuracy for sensitive attention/output layers.
3. **Dead End D1 — `Unrotated-LargeBlock-BFP-B128` (`[NOT PROMISING]`):** Unrotated 6-bit BFP with $B=128$ under sparse $\pm 12\sigma$ Transformer activation outliers.
4. **Dead End D2 — `PerLane-ExpAlign-MX6-Naive` (`[NOT PROMISING]`):** Naive MX6 systolic PE retaining per-lane FP alignment shifters instead of amortizing exponent alignment per block.

## Headline Quantitative Results (Deterministic `seed=2026`, $K=256$ Outlier GEMM)
| Format / Pathway | Bits/Elem | Outlier GEMM RMSE | 4nm Area ($\mu\text{m}^2$/MAC) | 4nm Energy (pJ/MAC) | TOPS/W |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`MX6-DualTile-SharedExp` (C1)** | `6.25` | **`0.04215`** (`7.04x` < MXFP4) | **`15.0`** | **`0.14`** | **`14.29`** (`1.79x` FP8) |
| **`BFP12-Hybrid-CSA` (C2)** | `12.50` | **`0.000711`** | **`34.0`** | **`0.32`** | **`6.25`** (`1.94x` FP16) |
| `FP8 E4M3` (Baseline) | `8.00` | `0.03486` | `28.0` | `0.25` | `8.00` |
| `MXFP4` (Baseline) | `4.25` | `0.29654` | `9.5` | `0.09` | `22.22` |
| `Unrotated-BFP-B128` (D1) | `6.06` | `0.10908` (`2.59x` worse) | `14.5` | `0.135` | `14.81` |
| `PerLane-MX6-Naive` (D2) | `6.25` | `0.04215` | `26.0` | `0.24` | `8.33` (`1.04x` FP8) |

## Reproduction
```bash
/usr/bin/lean block-floating-point-bfp-mx6/proofs.lean
python3 block-floating-point-bfp-mx6/verify.py
pytest -q block-floating-point-bfp-mx6/
```
