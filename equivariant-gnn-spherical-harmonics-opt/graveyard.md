# Graveyard: Failed & Rejected Designs for E(3)-Equivariant Tensor Products

All failure modes below are quantitatively verified in `sim.py` (`probe_graveyard_failures()`) and checked by `verify.py` / `test_gaunt_so2.py`.

---

## G1: Naive Dense Clebsch-Gordan Contraction (`O(L^6)`) at High Angular Momentum (`L >= 4`)
- **Kind:** `known_barrier`
- **Strategy:** Materialize the full 3-index Clebsch-Gordan tensor `T[(L+1)^2, (L+1)^2, (L+1)^2]` and contract directly via `einsum("kij,i,j->k")`.
- **Breaks at:** `L = 6` (`dim = 49`). Dense CG requires **`117,649` MACs** per edge vs **`1,141` total MACs** for `GauntSO2-EquivGNN` (**`103.1x` more FLOPs**, **`12.02x` slower wall-clock** at `2,083.2 us` vs `173.3 us`) because `>96%` of CG entries vanish under triangle, `m`-sum, and Gaunt parity selection rules (`asymptotic_speedup_L6_beats_L3`).
- **Salvage:** Only viable for tiny `L <= 2` where dense BLAS overhead is negligible.

## G2: Truncating High-`m` Magnetic Modes (`|m| > m_max = 1`) in SO(2) Edge-Aligned Layers
- **Kind:** `counterexample`
- **Strategy:** Drop all `|m| > 1` blocks inside the edge-aligned frame to further cut linear-layer FLOPs at `L = 4`.
- **Breaks at:** `L = 4, m_max = 1`. Dropping `2 * (L - m_max) = 6` basis modes of degree `L = 4` (`truncating_m_drops_modes`) destroys exact tensor-product parity with a **`66.1%` relative error** (`0.652` max abs error vs exact `5.55e-16`), breaking exact representation completeness for higher-order angular features.
- **Salvage:** Keep full `|m| <= L` in exact SO(2) blocks (or only apply `m_max` truncation deliberately as an approximate eSCN hyperparameter with known accuracy budget, never claiming exact CG equivalence).

## G3: Skipping Inverse Wigner-D Un-Rotation (`D(R_edge)`) After Edge-Aligned Contraction
- **Kind:** `false_step`
- **Strategy:** Save half the Wigner-D rotation cost (`O(L^3)`) by leaving edge outputs in each edge's local z-aligned frame before node aggregation.
- **Breaks at:** `L = 4` (and any `L >= 1`). Because every incident edge has a different local frame `R_edge`, un-rotated edge messages cannot be summed equivariantly, producing an SO(3) equivariance violation of **`1.595`** (vs **`9.07e-16`** with inverse rotation).
- **Salvage:** Both `D(R_edge)^H` (align) and `D(R_edge)` (un-align) are mandatory for global-frame message aggregation; amortize their cost by reusing precomputed `D(R_edge)` across all GNN layers on static molecular/crystal graphs.

## G4: Applying SO(2) Edge-Aligned Rotation Decomposition at Tiny Degree `L = 1`
- **Kind:** `overhead_exceeds_gain`
- **Strategy:** Use the 3-stage `D^H -> SO(2) -> D` pipeline for `L = 1` (`dim = 4`, scalar + vector irreps only).
- **Breaks at:** `L = 1` (`dense_cg_macs = 64`). **`76.9%`** of `GauntSO2`'s MACs (`20 / 26`) go into the two Wigner-D rotations, and in NumPy wall-clock the per-`m` dispatch overhead makes `SO(2)` slower than dense `einsum` (`70.1 us` vs `1.9 us`) until the crossover at **`L = 3`** (`1.25x` wall-clock speedup, growing to **`12.02x`** at `L = 6`).
- **Salvage:** Dispatch directly to fused small-matrix CG for `L <= 2`, and switch to `GauntSO2-EquivGNN` for `L >= 3`.
