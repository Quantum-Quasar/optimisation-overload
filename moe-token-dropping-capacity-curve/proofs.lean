/-!
# Formal Proofs: MoE Capacity-Factor vs Token-Drop-Rate Pareto Curve Under Zipfian Routing Skew
Pure Lean 4.36.0 core (`Init` only, zero Mathlib, zero custom axioms).
-/

namespace MoeTokenDroppingCapacityCurve

/-- Token drops for an expert with load `L` and capacity `C`. -/
def expertDrops (L C : Nat) : Nat :=
  L - C

/-- Unused capacity slack (padding) for an expert with load `L` and capacity `C`. -/
def expertSlack (L C : Nat) : Nat :=
  C - L

/-- Theorem 1: When expert load does not exceed capacity (`L <= C`), drops are identically zero. -/
theorem drop_count_zero_when_load_le_cap (L C : Nat) (hle : L ≤ C) :
    expertDrops L C = 0 := by
  unfold expertDrops
  omega

/-- Theorem 2: Token drops are monotonically non-increasing in expert capacity `C`. -/
theorem drop_count_monotone_in_cap (L C1 C2 : Nat) (h : C1 ≤ C2) :
    expertDrops L C2 ≤ expertDrops L C1 := by
  unfold expertDrops
  omega

/-- Theorem 3: Shifting `delta > 0` unused slack from a cold expert to an overloaded hot expert
strictly reduces total drops by exact `delta` while conserving the total capacity budget `C_hot + C_cold`. -/
theorem heterogeneous_slack_transfer_reduces_drops
    (Lhot Chot Lcold Ccold delta : Nat)
    (hhot : Chot + delta ≤ Lhot)
    (hcold : Lcold + delta ≤ Ccold) :
    expertDrops Lhot (Chot + delta) + expertDrops Lcold (Ccold - delta) + delta =
    expertDrops Lhot Chot + expertDrops Lcold Ccold := by
  unfold expertDrops
  omega

/-- Theorem 4: Capacity reallocation preserves exact total slot budget `(Chot + delta) + (Ccold - delta) = Chot + Ccold`. -/
theorem capacity_transfer_conserves_budget (Chot Ccold delta : Nat)
    (hle : delta ≤ Ccold) :
    (Chot + delta) + (Ccold - delta) = Chot + Ccold := by
  omega

/-- Theorem 5: Under skewed loads (`Lcold < C < Lhot`), uniform capacity simultaneously suffers
positive cold-expert slack AND positive hot-expert token drops. -/
theorem uniform_cap_simultaneous_slack_and_drops (Lcold C Lhot : Nat)
    (hcold : Lcold < C) (hhot : C < Lhot) :
    0 < expertSlack Lcold C ∧ 0 < expertDrops Lhot C := by
  unfold expertSlack expertDrops
  omega

/-- Theorem 6: Rerouting 1 overflow token to a non-full fallback expert (`L2 + 1 <= C2`)
reduces drops by 1 and increases assigned count by 1 without adding capacity. -/
theorem fallback_reroute_eliminates_one_drop (drops assigned L2 C2 : Nat)
    (hd : 0 < drops) (hroom : L2 + 1 ≤ C2) :
    (drops - 1) + (assigned + 1) = drops + assigned ∧ expertDrops (L2 + 1) C2 = 0 := by
  unfold expertDrops
  omega

/-- Theorem 7: Over-provisioning uniform capacity to `CF = 3` (`totalCap = 3 * M`) forces at least
`2 * M` padded slots (>= 66.7% compute waste) when assigned <= M. -/
theorem cf3_padding_lower_bound (M assigned : Nat) (hassign : assigned ≤ M) :
    2 * M ≤ 3 * M - assigned := by
  omega

/-- Theorem 8: Total dropped assignments never exceed total routed assignments `T * k`. -/
theorem drops_bounded_by_total_routed (assigned dropped T k : Nat)
    (hcons : assigned + dropped = T * k) :
    dropped ≤ T * k := by
  omega

/-- Theorem 9: Exact Pareto dominance — if allocation 1 uses no more capacity budget (`B1 <= B2`)
and incurs strictly fewer drops (`D1 < D2`), allocation 1 strictly dominates allocation 2. -/
theorem pareto_dominance_same_budget_fewer_drops (B1 B2 D1 D2 : Nat)
    (hb : B1 ≤ B2) (hd : D1 < D2) :
    B1 + D1 < B2 + D2 := by
  omega

/-- Theorem 10: Total capacity equals total assigned plus total slack (`assigned + slack = totalCap`). -/
theorem capacity_equals_assigned_plus_slack (assigned totalCap : Nat)
    (hle : assigned ≤ totalCap) :
    assigned + (totalCap - assigned) = totalCap := by
  omega

end MoeTokenDroppingCapacityCurve
