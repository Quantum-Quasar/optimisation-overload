# Ledger: Fused Clebsch-Gordan & Gaunt Spherical-Harmonics Kernels for E(3)-Equivariant MD
- **Directory:** `equi-gnn-spherical-harmonics-opt/`
- **Audit Section(s):** `Sec 9.1 (Wave 41-42 — Scientific AI: Equivariant GNN Kernels)`
- **Verification Contract:** `python3 equi-gnn-spherical-harmonics-opt/verify.py` (`PASS`)
- **Last Updated:** Wave 41–42 / Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Gaunt-Fused-SO2-TP`** | `[PROMISING]` | Exact FP64 parity (`1.599e-14`) and $SO(3)$ equivariance (`3.109e-15`); collapses $O((L+1)^6) \to O((L+1)^3)$ via z-axis edge alignment & SRAM fusion; `26.0x` B200 speedup at $L=4$ (`2.73 -> 0.10 ms`) and `50.0x` at $L=6$ (`10.28 -> 0.21 ms`) | Exact (`<1e-13` FP64 parity; 10 Lean 4.36.0 theorems) | Requires $L \ge 2$ and edge-frame Wigner-D rotation matrices cached/computed in registers |
| **`BlockSparse-Gaunt-ChannelMix`** | `[PROMISING]` | Exact FP64 parity (`1.776e-15`); Gaunt parity + triangle filter prunes `83/125` (`66.4%`) triples at $L=4$ and fuses channel-mixing GEMM, lifting AI `5.68x` (`12.0 -> 68.2 FLOP/B` at $L=4$, `71.6 FLOP/B` at $L=6$) | Exact (`<1e-13` FP64 parity for even-parity products) | Applies to parity-symmetric Gaunt spherical-harmonic products; odd-parity pseudotensors require separate CG paths |
| **`Dense-Unfused-CG-HBM`** | `[NOT PROMISING]` | Materializing `(E, C, D, D)` outer products in HBM caps AI at `12.0 FLOP/B` ($L=4$) and runs `26.0x` slower at $L=4$ (`2.73 ms`) and `50.0x` slower at $L=6$ (`10.28 ms`) | Exact reference | $O(L^6)$ FLOPs + $O(E C D^2)$ HBM traffic hits memory bandwidth wall |
| **`Naive-DropHighL-Truncate`** | `[NOT PROMISING]` | Dropping $\ell \ge 2$ angular channels incurs `99.46%` rel L2 error on $L=4$ features and `100.0%` error on pure $\ell=2$ quadrupolar targets | Exact counterexample (Lean Theorem 9) | $L \le 1$ spans only 4 dims ($s,p$); cannot represent quadrupole or higher-body angular potentials |
| **`FP16-Unscaled-WignerD`** | `[NOT PROMISING]` | Direct FP16 accumulation of Wigner-D rotations + CG sums yields `6.86e-04` $SO(3)$ equivariance drift (`>10^{11}x` worse than FP64) | Exact numerical counterexample | FP16 10-bit mantissa loses orthogonality on alternating-sign high-$\ell$ sums, breaking MD energy conservation |

## Reusable Verified Primitives (For Other Problems)
- **`Z-Aligned-SO2-Gaunt-Kernel` (`simulator.py:gaunt_fused_so2_tp`, Lean Theorems 1–3, 6):** Exact edge-aligned $SO(2)$ tensor-product primitive reducing $O(L^6) \to O(L^3)$ with `1.599e-14` parity.
- **`Parity-Filtered-Gaunt-BlockSparse` (`simulator.py:block_sparse_gaunt_channel_mix`, Lean Theorems 4–5, 7–8):** Exact Gaunt selection-rule pruner (`66.4%` triple reduction at $L=4$) fused with channel GEMM.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** `Dense-Unfused-CG-HBM` — materializing dense outer products $x_{e,c,m_1} Y_{e,m_2}$ to HBM before contracting with dense Clebsch-Gordan tensors.
  - **`breaks_at`:** At $E=65{,}536, C=128, L=4$ ($D=25$), intermediate HBM traffic reaches `2 * E * C * D^2 * 2 B` (`20.97 GB`), capping AI at `12.0 FLOP/B` and taking `2.73 ms` (`26.0x` slower than `Gaunt-Fused-SO2-TP`; `50.0x` slower at $L=6$).
  - **`salvage`:** Dense Gaunt tensor serves as the exact FP64 verification oracle for small unit tests.
  - **`closeness`:** Only viable for tiny $L \le 1$ ($D=4$) or $E < 256$ where outer products fit inside L2 cache.
- **`kind`:** `counterexample`
  - **`strategy`:** `Naive-DropHighL-Truncate` — truncating angular representations to $L \le 1$ to eliminate high-$\ell$ Clebsch-Gordan cost.
  - **`breaks_at`:** For any $L \ge 2$, discarding $(L+1)^2 - 4 \ge 5$ angular modes causes `100.0%` relative error on pure $\ell=2$ quadrupolar force fields and `99.46%` relative error on $L=4$ equivariant features.
  - **`salvage`:** Scalar-vector ($L \le 1$) layers can still be used in final energy readout heads after high-$\ell$ interaction blocks.
  - **`closeness`:** Sufficient only for purely pairwise central-force potentials with zero 3-body angular dependence.
- **`kind`:** `known_barrier`
  - **`strategy`:** `FP16-Unscaled-WignerD` — running Wigner-D rotations and CG contractions directly in IEEE FP16 without FP32 accumulation.
  - **`breaks_at`:** At $L=4$ with unnormalized radial scale `250.0`, FP16 rounding destroys Wigner-D orthogonality and produces `6.86e-04` $SO(3)$ equivariance error, violating conservative MD force tolerances (`<1e-5`).
  - **`salvage`:** BF16/FP16 storage of edge features in HBM is safe if Wigner-D rotation and CG accumulation stay in FP32 registers.
  - **`closeness`:** Works only if radial envelopes are normalized to $O(1)$ and accumulation uses FP32/TF32.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Gaunt-Fused-SO2-TP` with Triton warp-specialized register allocation (`triton-warp-spec-register-alloc/`) to keep $D(R_e)$ blocks pinned in registers for $L \le 6$.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 9.1:** `[Empirical Note — Promising]` `Gaunt-Fused-SO2-TP` + `BlockSparse-Gaunt-ChannelMix` (`equi-gnn-spherical-harmonics-opt/`, 10 Lean 4.36.0 core theorems) achieve exact FP64 parity (`1.60e-14`) and $SO(3)$ equivariance (`3.11e-15`), prune `66.4%` of Gaunt triples at $L=4$, lift AI `5.68x` (`68.2 FLOP/B`), and deliver `26.0x` ($L=4$) to `50.0x` ($L=6$) B200 speedup over unfused dense CG.
- **Section 9.1:** `[Empirical Note — Not Promising / Falsified]` Unfused dense HBM CG (`26.0x–50.0x` slower), $L \le 1$ truncation (`100%` quadrupole error), and unscaled FP16 Wigner-D (`6.86e-04` equivariance drift) are falsified in `equi-gnn-spherical-harmonics-opt/`.
