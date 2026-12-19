# `equi-gnn-spherical-harmonics-opt/` — Fused Clebsch-Gordan & Gaunt Spherical-Harmonics Kernels

Wave 41–42 Scientific AI Lab investigating exact $E(3)$-equivariant tensor-product kernels for molecular dynamics (NequIP / MACE / EquiformerV2).

## Problem Statement
Full $SO(3)$ Clebsch-Gordan tensor products scale as $O(E \cdot C \cdot (L+1)^6)$ FLOPs and suffer severe HBM bandwidth bottlenecks when outer products $(E, C, D, D)$ are materialized to HBM. Naive workarounds (truncating $L \le 1$ or accumulating Wigner-D rotations in unscaled FP16) destroy either quadrupolar angular expressivity or rotational equivariance.

## Pathways Tested
- **`Gaunt-Fused-SO2-TP` (`[PROMISING]`):** Rotates each edge vector $\hat{r}_e$ to $\hat{z}$ via $D(R_e)$ so $Y_{\ell_2}^{m_2}(\hat{z}) = 0\;\forall m_2 \neq 0$, collapsing the inner contraction from $O(L^6)$ to $O(L^3)$ sparse $m_1 = m_o$ ops fused in SRAM.
- **`BlockSparse-Gaunt-ChannelMix` (`[PROMISING]`):** Applies Gaunt triangle + even-parity ($\ell_1+\ell_2+\ell_o$ even) pruning (eliminating 83/125 triples at $L=4$) fused with radial channel-mixing GEMM.
- **`Dense-Unfused-CG-HBM` (`[NOT PROMISING]`):** Materializes $(E, C, D, D)$ outer products in HBM (`26.0x` slower at $L=4$, `50.0x` slower at $L=6$).
- **`Naive-DropHighL-Truncate` (`[NOT PROMISING]`):** Drops $\ell \ge 2$ channels (`100.0%` error on pure quadrupole $\ell=2$ targets, `99.46%` on $L=4$ features).
- **`FP16-Unscaled-WignerD` (`[NOT PROMISING]`):** Accumulates Wigner-D & CG sums directly in FP16 (`6.86e-04` equivariance violation).

## Headline Results (`E=65,536, C=128, seed=42`)
| Pathway | Parity / Equiv Error | B200 $L=4$ Time | B200 $L=6$ Time | AI ($L=4$) | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `Gaunt-Fused-SO2-TP` | `1.60e-14` / `3.11e-15` | `0.10 ms` (`26.0x`) | `0.21 ms` (`50.0x`) | `7.5 FLOP/B` | `[PROMISING]` |
| `BlockSparse-Gaunt-ChannelMix` | `1.78e-15` (`42/125` triples) | `0.10 ms` (`26.0x`) | `0.21 ms` (`50.0x`) | `68.2 FLOP/B` | `[PROMISING]` |
| `Dense-Unfused-CG-HBM` | Exact ref | `2.73 ms` (`1.0x`) | `10.28 ms` (`1.0x`) | `12.0 FLOP/B` | `[NOT PROMISING]` |
| `Naive-DropHighL-Truncate` | `99.46%` (`100%` quad) | — | — | — | `[NOT PROMISING]` |
| `FP16-Unscaled-WignerD` | `6.86e-04` equiv drift | — | — | — | `[NOT PROMISING]` |

## Reproduction
```bash
/usr/bin/lean equi-gnn-spherical-harmonics-opt/proofs.lean
python3 equi-gnn-spherical-harmonics-opt/verify.py
pytest -q equi-gnn-spherical-harmonics-opt/
```
