# Ledger: SpinQuant Cayley-Transform Orthogonal Rotation Optimization for 4-bit Activation Outliers
- **Directory:** `spinquant-cayley-rotation-opt/`
- **Audit Section(s):** `Wave 72 — SpinQuant Cayley-Transform Orthogonal Rotation Optimization for 4-bit Activation Outliers`
- **Verification Contract:** `python3 spinquant-cayley-rotation-opt/verify.py` (`PASS`), `/usr/bin/lean spinquant-cayley-rotation-opt/proofs.lean` (`PASS`), `pytest -q spinquant-cayley-rotation-opt/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 72 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`SpinQuant-Cayley-RiemannianGD`** | `[PROMISING]` | `29.85–32.81 dB` W4A4 SQNR; `>= +6.78 dB` over Fixed Hadamard, `>= +8.15 dB` over NoRotation, `>= +8.23 dB` over DiagonalSmooth. | Exact $O(d)$ (`<= 2.66e-14`); lossy W4A4 | Cayley retraction optimizes $L_4$ kurtosis directly on $SO(d)$ without leaving the manifold |
| **`SpinQuant-BlockCayley-Fast`** | `[PROMISING]` | `29.26–32.58 dB` W4A4 SQNR (within `0.61 dB` of full Cayley) at `16x` fewer solve FLOPs (`d=64, b=16`; `64x` at `d=128`). | Exact $O(d)$ (`< 1e-12`); lossy W4A4 | Block-diagonal Cayley composed with Walsh-Hadamard breaks constructive Hadamard interference cheaply |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving 2x2 Cayley orthogonality, $\det=+1$, energy preservation, `64x` block FLOP savings, and AM-GM smoothing barrier. | Exact (machine-checked) | Unconditional over exact arithmetic |
| **Dead End D1: `W4A4-NoRotation-RTN`** | `[NOT PROMISING]` | `21.27–24.66 dB` (`>= 8.15 dB` worse than SpinQuant-Cayley). | Lossy W4A4 | Massive channel spikes inflate per-token 4-bit dynamic range |
| **Dead End D2: `W4A4-Unconstrained-SGD-NoRetract`** | `[NOT PROMISING]` | `0.04–0.15 dB` SQNR; `||R^T R - I||_F = 1.76–2.30`. | Breaks FP64 invariance | Euclidean gradient updates leave $O(d)$, violating $X R R^T W = X W$ |
| **Dead End D3: `W4A4-DiagonalSmooth-Only`** | `[NOT PROMISING]` | `21.42–23.23 dB` (`>= 8.23 dB` worse than SpinQuant-Cayley). | Exact FP64; lossy W4A4 | AM-GM barrier prevents diagonal scaling from shrinking co-located $X$ and $W$ outliers |

## Reusable Verified Primitives (For Other Problems)
- **`cayley_retract`** (`spinquant-cayley-rotation-opt/simulator.py`): Exact FP64 (`<= 2.66e-14`) $SO(d)$ retraction $R_{t+1} = (I + \frac{\eta}{2} A)^{-1}(I - \frac{\eta}{2} A) R_t$ without SVD or polar decomposition.
- **`run_alg2_spinquant_block_cayley`** (`spinquant-cayley-rotation-opt/simulator.py`): Factorized $Q_{\text{block}} H$ rotation optimizer achieving `(d/b)^2` Cayley-solve FLOP reduction.
- **Lean 4.36.0 Cayley & Barrier Theorems (`spinquant-cayley-rotation-opt/proofs.lean`)**: `cayley_2x2_col_norm_sq`, `cayley_2x2_energy_preservation`, `am_gm_diagonal_smooth_barrier`.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `false_step`
  - **`strategy`:** Dead End D2 — Optimize rotation matrix $R$ with standard Euclidean SGD without manifold retraction.
  - **`breaks_at`:** Within 15 normalized steps (`lr=0.25`), orthogonality error reaches `1.76–2.30`, destroying FP64 computational invariance (`> 5%` relative error) and collapsing W4A4 SQNR to `< 0.2 dB`.
  - **`salvage`:** Analytical $L_4$ kurtosis gradient `_kurtosis_grad` is exact and directly reused inside `SpinQuant-Cayley-RiemannianGD`.
  - **`closeness`:** Project gradient onto skew-symmetric tangent space $A = G R^T - R G^T$ and apply `cayley_retract`.
- **`kind`:** `known_barrier`
  - **`strategy`:** Dead End D3 — Use SmoothQuant diagonal channel scaling (`alpha = 0.5`) for W4A4 outlier suppression.
  - **`breaks_at`:** Whenever outlier channels in $X$ ($16\times$–$22\times$) co-occur with outlier rows in $W$ ($9\times$–$12\times$), the AM-GM barrier lower-bounds joint peak magnitude at $\sqrt{|x w|}$, losing `>= 8.23 dB` vs SpinQuant-Cayley.
  - **`salvage`:** Diagonal scaling remains exact in FP64 (`invariance_err < 1e-14`) and useful for W8A8 when weights are smooth.
  - **`closeness`:** Works only when weight rows are uniform (`max(|W_j|) / rms < 3`); for aligned W4A4 outliers, use orthogonal rotation (`SpinQuant-Cayley-RiemannianGD` or `SpinQuant-BlockCayley-Fast`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Fuse learned block-diagonal $Q_{\text{block}}$ ($b=16$) directly into upstream RMSNorm/LayerNorm weight absorption for zero online inference overhead.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 72 (SpinQuant Cayley-Transform Rotation):** `[Empirical Note — Promising]` `SpinQuant-Cayley-RiemannianGD` and `SpinQuant-BlockCayley-Fast` achieve `29.26–32.81 dB` W4A4 SQNR (`>= +6.78 dB` over Fixed Hadamard, `>= +8.23 dB` over SmoothQuant) with exact `||R^T R - I||_F <= 2.66e-14`, backed by 10 Lean 4.36.0 proofs (`spinquant-cayley-rotation-opt/`).
- **Wave 72:** `[Empirical Note — Not Promising / Falsified]` Unconstrained Euclidean SGD (`< 0.2 dB`, invariance collapse) and SmoothQuant diagonal scaling on aligned $X, W$ outliers (`>= 8.23 dB` loss) are falsified (`spinquant-cayley-rotation-opt/`).
