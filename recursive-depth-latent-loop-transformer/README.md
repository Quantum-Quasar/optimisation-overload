# `recursive-depth-latent-loop-transformer` (`LoopDepth-AdaptiveRec`)

Weight-Tied Recursive-Depth Latent Loop Transformers: analyzing adaptive recurrent-depth halting (`R = 1..16` loops) for parameter-efficient multi-hop reasoning under HBM weight-bandwidth ceilings vs. untied deep transformers, fixed max-depth looping, and shallow non-looped baselines.

## Technical Overview
- **Mechanism:** A compact weight-tied core block (`12M` params = `24 MB` BF16, fitting inside H100's `50 MB` L2 cache) iteratively refines latent state $h^{(r+1)} = A h^{(r)} + x$ up to $R_{\max} = 16$ loops. Self-supervised residual halting stops each query as soon as $\|h^{(r)} - h^{(r-1)}\|_2 / \|h^{(r)}\|_2 \le 0.015$.
- **Bandwidth & Compute Synergy:**
  - **16.0× parameter reduction** (`12M` vs `192M` untied) keeps core weights L2-resident across loops, cutting HBM weight traffic **16.0×** (`24.0 MB` vs `384.0 MB`/token).
  - **Adaptive halting** routes Easy queries to `3.6` loops and Hard multi-hop queries to `15.8` loops (`7.0` overall mean), cutting total loop compute **`56.4%`** vs. Fixed Max-Loop while matching `100.0%` accuracy.

## Formal Lean 4 Theorem Inventory (`proofs.lean`)
10 pure Lean 4 `Init` theorems (`ZERO Mathlib`, `ZERO sorry`, `ZERO custom axioms`):
1. `parameter_reduction_factor` — Exact `R`-fold parameter reduction (`P0 + (R - 1)*P0 = R*P0`).
2. `weight_bandwidth_reuse_amplification` — Exact `R`-fold arithmetic-intensity amplification over cached weights.
3. `hbm_weight_bytes_saved_under_reuse` — Exact `(R - 1)*B0` HBM weight-byte savings.
4. `contractive_fixed_point_step_decay` — Strict single-step residual contraction (`dNext < dCur` for `alpha < beta`).
5. `contractive_fixed_point_geometric_rate` — Inductive proof of exact geometric convergence `beta^r * d(r) <= alpha^r * d(0)`.
6. `adaptive_halting_expected_compute_savings` — Strict compute savings vs. Fixed Max-Loop whenever easy queries halt at `rE < Rmax`.
7. `adaptive_halting_bounds_mean_depth` — Sandwich bound on total adaptive compute.
8. `shallow_depth_insufficient_for_k_hop` — Strict depth deficit `k - Ls > 0` for shallow non-looped models.
9. `l2_cache_residency_crossover` — Exact L2 residency crossover (`B0 <= C_L2 < R*B0`).
10. `non_contractive_divergence` — Strict residual blowup when spectral gain `alpha > beta`.

## Verified Headline Metrics (`sim.py`, 400-Query Multi-Hop Suite, H100-SXM5 `B=8`)

| Method | Params | Loops (Easy / Hard / All) | Acc (Easy / Hard / All) | HBM Weights/Tok | Latency (`us`) | Speedup vs. Untied |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: |
| `shallow_non_looped` | 12M | 1.0 / 1.0 / 1.0 | 15.0% / 0.0% / 9.0% | 24.0 MB | 7.8 | 16.00× *(fails)* |
| `untied_deep` | 192M | 16.0 / 16.0 / 16.0 | 100.0% / 100.0% / 100.0% | 384.0 MB | 124.2 | 1.00× |
| `fixed_max_loop` | 12M | 16.0 / 16.0 / 16.0 | 100.0% / 100.0% / 100.0% | 24.0 MB | 46.8 | 2.66× |
| **`loopdepth_adaptive`** | **12M** | **3.6 / 15.8 / 7.0** | **100.0% / 100.0% / 100.0%** | **24.0 MB** | **23.5** | **5.29×** |

## Reproduction Commands
```bash
/home/spark/.elan/bin/lean recursive-depth-latent-loop-transformer/proofs.lean
python3 recursive-depth-latent-loop-transformer/verify.py
python3 -m pytest -q recursive-depth-latent-loop-transformer/
```
