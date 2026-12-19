# Formal Proofs: VLA Action-Chunking Horizon & Temporal Ensembling Latency vs Tracking Error

All 10 theorems are machine-checked in pure **Lean 4.36.0 core** (`proofs.lean`, `Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms).

## Summary of Proven Theorems

1. **`stride4_exact_4x_call_reduction`**: Over $T=200$ control ticks, stride $S=4$ executes an exact $4\times$ reduction in VLM inference calls (`50` vs `200`).
2. **`single_step_d1_stalls_at_tau4`**: Proves Dead End D1 (`S = 1`) violates real-time feasibility whenever VLM inference latency $\tau_{\text{inf}} = 4$.
3. **`stride4_feasible_at_tau4`**: Proves stride $S = 4$ is strictly real-time feasible at $\tau_{\text{inf}} = 4$.
4. **`latency_horizon_conservation`**: Exact horizon conservation $\tau_{\text{inf}} + (H - \tau_{\text{inf}}) = H$.
5. **`valid_horizon_positive`**: Executable latency-compensated horizon is strictly positive whenever $\tau_{\text{inf}} < H$.
6. **`open_loop_zero_overlap`**: Proves Dead End D2 ($S = H$) has zero temporal-ensembling overlap depth.
7. **`receding_horizon_positive_overlap`**: Receding-horizon chunking ($S < H$) guarantees strictly positive overlap depth.
8. **`open_loop_drift_monotone`**: Open-loop drift upper bound $\epsilon \cdot S$ is monotone in execution stride $S$.
9. **`adaptive_horizon_beats_fixed_stride4`**: Proves `AdaptiveHorizon-DriftTriggered` (160 calm ticks at stride 10 + 40 disturbed ticks at stride 4 -> 26 calls) strictly reduces VLM calls vs fixed stride 4 (50 calls).
10. **`ensemble_weight_sum_pos`**: Sum of positive temporal-ensembling weights is strictly positive (division-by-zero safety).
