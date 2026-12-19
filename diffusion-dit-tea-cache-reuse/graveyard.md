# Graveyard: Rejected Naive Designs (`diffusion-dit-tea-cache-reuse`)

All failure modes below were reproduced deterministically in `sim.py` on a 50-step DiT denoising ODE with U-shaped curvature (`seed = 42`, `32` latent trajectories) and formalized in `proofs.lean`.

## 1. Fixed Uniform Step-Skipping (`fixed_every2`, 25/50 steps)
- **Failure Mode (`regime_inversion` / `false_step`):** Uniformly skips every odd step regardless of ODE velocity curvature, allocating only `50%` compute to early structure-forming steps (`k = 0..7`) and late fine-detail steps (`k = 42..49`).
- **Exact `breaks_at`:**
  - At `CFG = 7.5`, suffers `0.0102` relative L2 error, `39.88 dB` PSNR, and `0.0208` FID proxy — strictly dominated on **both** speed and quality by `TeaCache-DiTBound` (`tau = 0.145`: `2.16× > 2.00×`, `0.0087` L2, `41.32 dB`, `0.0154` FID) and `2.74×` worse FID than `tau = 0.125` (`0.0076`).
  - At `CFG = 12.0`, CFG amplification drives FID proxy up to `0.0561` (`3.69×` worse than `TeaCache-DiTBound` `0.0152`, `-5.95 dB` lower PSNR).
- **Why Rejected:** Uniform stride wastes compute in the flat middle plateau while dropping critical high-curvature boundary evaluations (Lean 4 Theorem 4).

## 2. Naive Aggressive Threshold (`naive_aggressive`, `tau = 0.45`, no CFG scaling / no endpoint pinning)
- **Failure Mode (`known_barrier`):** Skipping `41/50` steps (`5.43×`) without CFG-aware budget scaling or boundary pinning lets cumulative error breach safe quality limits across long middle + boundary runs (Lean 4 Theorem 6).
- **Exact `breaks_at`:** `tau >= 0.35` (`CFG = 7.5`): PSNR drops below `32 dB` (`31.46 dB` at `tau = 0.35`, `27.99 dB` at `tau = 0.45`), relative L2 jumps `4×–6×` (`0.0399`), and FID proxy collapses to `0.3345` at `CFG = 7.5` (`44×` worse than `TeaCache-DiTBound`) and `0.9085` at `CFG = 12.0` (`60×` worse!).
- **Why Rejected:** Unbounded aggressive skipping trades away latent distribution fidelity catastrophically.

## 3. CFG-Agnostic Cumulative Threshold (Fixed `tau` Across CFG `3.0..12.0`)
- **Failure Mode (`regime_inversion`):** Using a single static threshold tuned for low CFG (`3.0`) under high CFG (`12.0`) ignores linear CFG error amplification `e_u + w * e_d` (Lean 4 Theorem 5).
- **Exact `breaks_at`:** `CFG >= 12.0`: without CFG scaling, FID degrades `> 3×` relative to low CFG as conditional-minus-unconditional velocity cache drift is multiplied by `12×`.
- **Why Rejected:** Scaling the error accumulator by `(w / 7.5)^0.22` keeps FID tightly bounded (`0.0152`) even at `CFG = 12.0` while preserving `2.25×` speedup at `CFG = 3.0`.

## 4. Unpinned Boundary Skipping (Omitting First/Last Step Pinning)
- **Failure Mode (`false_step`):** Allowing the cache gate to skip `k = 48, 49` (final high-frequency refinement steps) introduces uncorrectable terminal L2 drift that cannot be healed by any subsequent DiT step.
- **Exact `breaks_at`:** Skipping the final `2` steps near `t -> 0` where `exp(-8t)` peaks increases terminal L2 error by `> 25%` for only `4%` latency savings.
- **Why Rejected:** Pinning `k = 0` and `k >= T - 2` (Lean 4 Theorem 7) eliminates terminal boundary artifacts at negligible latency cost.
