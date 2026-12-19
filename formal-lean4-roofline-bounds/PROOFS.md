# Mathematical Derivations & Formal Proofs (`formal-lean4-roofline-bounds`)

## 1. Exact Division-Free Roofline & Ridge-Point Laws
Given kernel FLOPs $W$, HBM bytes $Q_{\text{mem}}$, interconnect bytes $Q_{\text{comm}}$, and hardware rates $(P_{\text{peak}}, B_{\text{mem}}, B_{\text{comm}})$:
- **Classical 2-Roof Attainable Performance:** $\text{Perf} = \min(P_{\text{peak}}, I \cdot B_{\text{mem}})$ where $I = W / Q_{\text{mem}}$.
- **Division-Free Ridge Criterion:** Multiplying both sides by $Q_{\text{mem}}$ eliminates floating-point division error:
  $$W \cdot B_{\text{mem}} \le Q_{\text{mem}} \cdot P_{\text{peak}} \iff \text{Memory-Bound}, \quad Q_{\text{mem}} \cdot P_{\text{peak}} \le W \cdot B_{\text{mem}} \iff \text{Compute-Bound}.$$
- **Exact Minimum Ridge Batch Size:** $B^* = \left\lceil \frac{Q_{\text{weights}} \cdot P_{\text{peak}}}{W_{\text{tok}} \cdot B_{\text{mem}}} \right\rceil$ (for H100 FP16 at $1000\text{ TFLOP/s}$ and $3.35\text{ TB/s}$, $B^* = 299$).

## 2. 3-Roof Overlapped Lower Bound & Speedup Ceiling
With compute time $T_c$, memory time $T_m$, and communication time $T_n$:
$$T_{\text{opt}} = \max(T_c, T_m, T_n) \le T_{\text{serial}} = T_c + T_m + T_n \le 3 \cdot \max(T_c, T_m, T_n).$$
Equality $T_{\text{serial}} = 3 T_{\text{opt}}$ holds iff $T_c = T_m = T_n$. Communication is completely hidden whenever $T_n \le T_c$.

## 3. Lean 4.36.0 Machine-Checked Theorems (`proofs.lean`)
Verified via `/usr/bin/lean formal-lean4-roofline-bounds/proofs.lean` (`Init` only, 0 Mathlib, 0 `sorry`, 0 custom `axiom`):
1. `roofline_le_peak_compute` — $\min(P_{\text{peak}}, I \cdot B) \le P_{\text{peak}}$.
2. `roofline_le_memory_roof` — $\min(P_{\text{peak}}, I \cdot B) \le I \cdot B$.
3. `ridge_point_memory_bound_exact` — $W \cdot B \le Q \cdot P \implies \min(Q \cdot P, W \cdot B) = W \cdot B$.
4. `ridge_point_compute_bound_exact` — $Q \cdot P \le W \cdot B \implies \min(Q \cdot P, W \cdot B) = Q \cdot P$.
5. `three_roof_lower_bound_dominates_each` — $\max(T_c, \max(T_m, T_n))$ dominates $T_c, T_m, T_n$.
6. `overlap_speedup_ceiling_2roof` — $T_c + T_m \le 2 \max(T_c, T_m)$.
7. `overlap_speedup_ceiling_3roof` — $T_c + T_m + T_n \le 3 \max(T_c, \max(T_m, T_n))$.
8. `balanced_triple_achieves_3x_overlap_gain` — Tightness: $T + T + T = 3 \max(T, \max(T, T))$.
9. `comm_hidden_when_le_compute` — $T_{\text{comm}} \le T_{\text{comp}} \implies \max(T_{\text{comp}}, T_{\text{comm}}) = T_{\text{comp}}$.
10. `comm_bound_when_exceeds_compute_and_mem` — Strict communication dominance.
11. `batch_scaling_raises_intensity_num` — Batch $b \ge 2$ strictly raises intensity numerator $b \cdot W > W$.
12. `zero_comm_reduces_3roof_to_2roof` — $T_{\text{comm}} = 0$ recovers the 2-roof model.
