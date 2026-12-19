# Ledger: Exact Taylor-Series Feature Caching & Spatiotemporal DiT Block-Skipping for 4K 60fps Video Diffusion
- **Directory:** `dit-video-cache-taylor-reuse/`
- **Audit Section(s):** `Sec 4.7 / Sec 6.3 (Wave 30 — Taylor-Series Feature Caching & Spatiotemporal DiT Block-Skipping)`
- **Verification Contract:** `python3 dit-video-cache-taylor-reuse/verify.py` (`PASS`)
- **Last Updated:** Wave 30 / Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`TaylorCache-DriftGuard`** | `[PROMISING]` | Exact FP64 parity (`5.805e-16` rel $L_2$) on degree-$\le 2$ trajectories; on 40-block 50-step 4K 60fps DiT achieves `2.62x` FLOP reduction (`61.85%` skip, `763/2000` evals, `451` resets) at `0.004358` rel $L_2$ (`47.21 dB` PSNR) — `20.97x` lower error than `Naive-ZeroOrder-FeatureCache` and `143.6x` lower than `Blind-FixedStride-NoReset` | Exact on deg-$\le 2$ (`<1e-13` FP64; 10 Lean 4.36.0 core theorems) | Requires 4-keyframe history buffer per block (`O(3)` active derivative buffers) and smooth mid-trajectory curvature |
| **`SpatioTemporal-BlockSkip-Scheduler`** | `[PROMISING]` | `3.50x` FLOP reduction (`71.46%` effective skip, `570.875/2000` effective evals, `1056.1` vs `3700.0` TFLOPs), cutting 4K 60fps latency from `3.083s` to `0.880s` (`<1.0s` real-time budget) at `0.001087` rel $L_2$ (`59.28 dB` PSNR) — `84.1x` lower error than `Naive-ZeroOrder-FeatureCache` and `112.1x` lower than `Uniform-AllLayer-BlockSkip` | Exact on deg-$\le 2$ + exact patch mass conservation | Background patch reuse gains shrink on 100%-high-motion camera-pan clips (`fg_patch_ratio -> 1.0`) |
| **`Naive-ZeroOrder-FeatureCache`** | `[NOT PROMISING]` | Static `K=0` reuse (`stride=5`) incurs `0.12555` rel $L_2$ on quadratic trajectories and `0.09137` rel $L_2$ (`20.78 dB` PSNR) on 40-block DiT — `84.1x` worse error than `SpatioTemporal-BlockSkip-Scheduler` | Exact counterexample (Lean Theorem 2) | $O(h)$ linear truncation drift whenever block residual velocity $F'(t) \ne 0$ |
| **`Blind-FixedStride-NoReset`** | `[NOT PROMISING]` | Open-loop `K=2` extrapolation (`stride=10`, no drift reset) diverges across high-curvature phase transitions to `0.62570` rel $L_2$ (`4.07 dB` PSNR) — `575.7x` worse error than `SpatioTemporal-BlockSkip-Scheduler` | Exact cubic remainder blowup (Lean Theorem 5) | Unguarded cubic remainder $M_3 h^3 / 6$ explodes when $M_3$ spikes at early/late denoising transitions |
| **`Uniform-AllLayer-BlockSkip`** | `[NOT PROMISING]` | Uniform `K=2` stride (`N=6`) across all 40 blocks ignores 10x boundary-block gain, inflating rel $L_2$ to `0.12188` (`18.28 dB` PSNR) — `112.1x` worse error than `SpatioTemporal-BlockSkip-Scheduler` | Exact sensitivity bound (Lean Theorem 6) | Boundary blocks (0..3, 36..39) amplify caching perturbations ~10x relative to mid-network blocks |

## Reusable Verified Primitives (For Other Problems)
- **`NewtonOrder2-FeatureForecaster` (`taylor_dit_sim.py:newton_taylor_order2_predict`, Lean Theorem 1):** Non-uniform-spacing order-2 Newton divided-difference predictor achieving `5.805e-16` FP64 relative $L_2$ error on quadratic trajectories with only 3 cached history states.
- **`NewtonPeano-D3-DriftGuard` (`taylor_dit_sim.py:newton_d3_norm`, Lean Theorems 3, 5, 9):** Exact 3rd-divided-difference remainder monitor $d_3 \cdot |(t-t_k)(t-t_{k-1})(t-t_{k-2})| \cdot G_l / \sqrt{d}$ that automatically detects phase transitions and resets live drift to `0` without hardcoded step schedules.
- **`DepthHetero-PatchGated-Skipper` (`taylor_dit_sim.py:run_spatiotemporal_blockskip_scheduler`, Lean Theorems 4, 6, 7, 10):** Couples boundary-tight / mid-wide layer stride caps with static-background spatiotemporal patch gating to bring 4K 60fps DiT inference under the `1.0s` real-time budget.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** `Naive-ZeroOrder-FeatureCache` — static zeroth-order feature reuse (`K=0`, stride `N=5`) across DiT denoising steps.
  - **`breaks_at`:** On exact quadratic trajectories, `K=0` incurs `0.12555` rel $L_2$ (vs `5.805e-16` for `K=2`); on 40-block DiT trajectories, trajectory error reaches `0.09137` rel $L_2$ (`20.78 dB` PSNR), degrading visual fidelity by `> 38 dB` vs `SpatioTemporal-BlockSkip-Scheduler`.
  - **`salvage`:** Reusing the same keyframe checkpoint mechanism while storing 2 extra history buffers (`3` total) upgrades the predictor to exact order-2 Newton/Taylor forecasting.
  - **`closeness`:** Only acceptable at `N=2` on ultra-flat mid-trajectory layers where $\|F'(t)\| \approx 0$.
- **`kind`:** `counterexample`
  - **`strategy`:** `Blind-FixedStride-NoReset` — open-loop order-2 Taylor extrapolation at fixed stride `N=10` with no curvature-triggered drift reset.
  - **`breaks_at`:** Across early structure-formation and late fine-detail phase transitions where $M_3$ spikes, open-loop cubic remainder $M_3 h^3$ explodes (`>= 8x` per doubling of $h$), driving trajectory error to `0.62570` rel $L_2$ (`4.07 dB` PSNR).
  - **`salvage`:** The exact same order-2 Newton formula becomes stable (`47.21 dB` PSNR) once wrapped in `NewtonPeano-D3-DriftGuard`.
  - **`closeness`:** Only safe on globally smooth trajectories with uniform small third derivative ($M_3 \ll 1$).
- **`kind`:** `regime_inversion`
  - **`strategy`:** `Uniform-AllLayer-BlockSkip` — applying a single homogeneous skip stride (`N=6`) across all 40 DiT blocks regardless of depth sensitivity.
  - **`breaks_at`:** Boundary blocks (`0..3`, `36..39`) have `10x` larger Lipschitz output gain than mid blocks (`4..35`), causing uniform skipping to incur `0.12188` rel $L_2$ (`18.28 dB` PSNR) — `112.1x` worse than depth-heterogeneous scheduling.
  - **`salvage`:** Capping boundary block stride at `3` while allowing mid blocks up to `9` eliminates `>99%` of boundary error amplification at lower total FLOPs.
  - **`closeness`:** Only competitive on hypothetical architectures with perfectly flat depth-wise Jacobian norms ($G_0 \approx G_1 \approx \dots \approx G_{L-1}$).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `SpatioTemporal-BlockSkip-Scheduler` with FP4/MXFP4 DiT GEMM kernels and ragged spatiotemporal FlashAttention for multi-second 4K 60fps generation on a single GPU.
- [ ] Extend `NewtonPeano-D3-DriftGuard` with optical-flow motion compensation so high-motion camera-pan scenes retain `>3x` background patch reuse.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.7 / 6.3:** `[Empirical Note — Promising]` `TaylorCache-DriftGuard` + `SpatioTemporal-BlockSkip-Scheduler` (`dit-video-cache-taylor-reuse/`, 10 Lean 4.36.0 core theorems) achieve exact FP64 order-2 polynomial parity (`5.805e-16` rel $L_2$), `3.50x` DiT FLOP reduction (`71.46%` effective skip, `0.880s < 1.0s` 4K 60fps real-time latency) at `0.001087` rel $L_2$ (`59.28 dB` PSNR).
- **Section 4.7 / 6.3:** `[Empirical Note — Not Promising / Falsified]` Three video DiT caching baselines are falsified in `dit-video-cache-taylor-reuse/`: static zeroth-order reuse (`0.09137` rel $L_2$, `20.78 dB`), open-loop fixed-stride Taylor without drift reset (`0.62570` rel $L_2$, `4.07 dB` cubic overshoot), and uniform all-layer block skipping (`0.12188` rel $L_2$, `18.28 dB` boundary gain amplification).
