# Formal Proofs: Flow-Matching TTS ODE Step-Count vs Mel-Cepstral Distortion Pareto

All 10 theorems are machine-checked in pure **Lean 4.36.0 core** (`proofs.lean`, `Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms).

## Summary of Proven Theorems

1. **`fsal_strictly_saves_vs_midpoint`**: Proves FSAL Heun (`K + 1` NFE) strictly saves NFE over non-FSAL Midpoint RK2 (`2K` NFE) for all $K \ge 2$.
2. **`fsal_exact_nfe_savings`**: Proves exact NFE saved by FSAL reuse equals $K - 1$ for all $K \ge 1$.
3. **`equal_16nfe_step_counts`**: At an equal 16-NFE budget, FSAL Heun executes 15 second-order steps vs 8 for Midpoint RK2 and 4 for RK4.
4. **`nfe_16_exact_4x_speedup_over_64`**: Exact $4\times$ NFE speedup of 16-NFE FSAL-Heun / Sway-Midpoint over 64-step Euler (D1).
5. **`rk2_beats_euler_at_16nfe_asymptotic`**: At 16 NFE, 8-step RK2 ($h^2 = 1/64$) has a $4\times$ tighter asymptotic error factor than 16-step Euler ($h = 1/16$).
6. **`fsal_heun_beats_euler_by_14x_at_16nfe`**: At 16 NFE, 15-step FSAL Heun ($h^2 = 1/225$) has $> 14\times$ tighter asymptotic error factor than 16-step Euler ($h = 1/16$).
7. **`latency_monotone_in_nfe`**: Synthesis latency is monotone in NFE.
8. **`latency_strict_reduction`**: Fewer NFE strictly reduces synthesis latency for any positive per-NFE cost $c > 0$.
9. **`adaptive_step_budget_conservation`**: Conservation of total step budget across high- and low-curvature regions.
10. **`rk4_more_nfe_than_fsal`**: Classical RK4 (`4K` NFE) strictly exceeds FSAL Heun (`K + 1` NFE) for all $K \ge 1$.
