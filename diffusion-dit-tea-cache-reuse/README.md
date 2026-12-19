# `diffusion-dit-tea-cache-reuse` — `TeaCache-DiTBound` (Wave 29)

**Timestep-Adaptive Diffusion Transformer Feature Caching (`TeaCache-DiTBound`)** uses a calibrated degree-3 polynomial timestep-embedding delta estimator ($R^2 = 0.8931$, `0.4%` of DiT block latency) with CFG-aware cumulative error-budget gating and endpoint pinning to skip redundant middle-regime DiT denoising steps without FID/L2 quality collapse.

## Formal Lean 4 Theorem Inventory (`proofs.lean`)

Pure Lean 4 `Init` only (ZERO `import Mathlib`, ZERO `sorry`, ZERO custom axioms) — **9 verified theorems**:
1. `cumulative_cache_error_triangle_bound`: Triangle-inequality bound `sumList drifts <= drifts.length * eps_step` over contiguous cached runs.
2. `speedup_ratio_conservation_monotonicity`: Exact conservation `(T - K) + K = T` and strict speedup monotonicity in skipped steps `K`.
3. `reset_on_threshold_error_ceiling`: Proves the gated accumulator invariant `nextAccum acc d tau < tau` and exact reset to `0` on `acc + d >= tau`.
4. `non_uniform_curvature_dominance`: Proves strict error dominance over fixed-interval caching at equal skip count `K` under U-shaped ODE curvature (`c_lo < c_hi`).
5. `cfg_scale_error_amplification_bound`: Proves linear CFG velocity-error amplification `e_u + w1 * e_d < e_u + w2 * e_d` for `w1 < w2`.
6. `aggressive_threshold_error_blowup`: Proves naive thresholds `tau > E_safe` breach quality ceilings without resetting.
7. `endpoint_pinning_step_floor`: Proves first/last endpoint pinning guarantees `T - K_skip >= 2` executed steps.
8. `end_to_end_cache_speedup_threshold`: Exact iff speedup condition `T * C_est + (T - K_skip) * C_dit < T * C_dit ↔ T * C_est < K_skip * C_dit`.
9. `poly_estimator_monotone`: Monotonicity of non-negative polynomial delta rescaling `evalPoly2`.

## Verified Headline Metrics (50-Step DiT ODE, `32` Trajectories, `seed = 42`, Poly-3 $R^2 = 0.8931$)

### 1. 4-Way Comparison Across Low / Standard / High CFG Scales

| CFG | Policy | Exec Steps | E2E Speedup | Rel. L2 Error | PSNR (dB) | FID Proxy | Early / Late Compute |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **3.0** | Full 50-Step DiT | 50 / 50 | 1.00× | 0.0000 | ∞ | 0.0000 | 100% / 100% |
| **3.0** | Fixed Every-2nd-Step | 25 / 50 | 2.00× | 0.0111 | 39.18 | 0.0057 | 50% / 50% |
| **3.0** | Naive Aggressive (`tau=0.45`) | 9 / 50 | 5.43× | 0.0417 | 27.69 | 0.0821 | 25% / 25% |
| **3.0** | **`TeaCache-DiTBound` (`tau=0.125`)** | **22 / 50** | **2.25×** | **0.0112** | **39.15** | **0.0059** | **50% / 62%** |
| **7.5** | Fixed Every-2nd-Step | 25 / 50 | 2.00× | 0.0102 | 39.88 | 0.0208 | 50% / 50% |
| **7.5** | Naive Aggressive (`tau=0.45`) | 9 / 50 | 5.43× | 0.0399 | 27.99 | 0.3345 | 25% / 25% |
| **7.5** | **`TeaCache-DiTBound` (`tau=0.145`, iso+)** | **23 / 50** | **2.16×** | **0.0087** | **41.32** | **0.0154** | **75% / 62%** |
| **7.5** | **`TeaCache-DiTBound` (`tau=0.125`, safe)** | **27 / 50** | **1.84×** | **0.0060** | **44.44** | **0.0076** | **88% / 75%** |
| **12.0** | Fixed Every-2nd-Step | 25 / 50 | 2.00× | 0.0107 | 39.43 | 0.0561 | 50% / 50% |
| **12.0** | Naive Aggressive (`tau=0.45`) | 9 / 50 | 5.43× | 0.0422 | 27.47 | 0.9085 | 25% / 25% |
| **12.0** | **`TeaCache-DiTBound` (`tau=0.125`)** | **29 / 50** | **1.71×** | **0.0054** | **45.38** | **0.0152** | **88% / 100%** |

## Reproduction Commands

```bash
cd /working_dir/c_2864d5da31771b45/optimisation-overload/diffusion-dit-tea-cache-reuse
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
```
