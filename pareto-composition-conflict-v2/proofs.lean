/-
  Formal Verification of Second-Order Pareto Composition &
  Sub-Additive Optimization Conflict Algebra (pareto-composition-conflict-v2).

  Pure Lean 4 (Init only): ZERO Mathlib, ZERO sorry, ZERO custom axioms.
-/

namespace ParetoConflictAlgebra

/-- Strict Pareto dominance over (utility gain, quality loss):
    config `A` strictly dominates config `B` if `A` has strictly higher utility
    and no worse (<=) quality loss, or at least as high utility and strictly lower quality loss. -/
def ParetoDominates (gA qA gB qB : Nat) : Prop :=
  (gA > gB ∧ qA <= qB) ∨ (gA >= gB ∧ qA < qB)

/-- Theorem 1: Super-additive synergy strictly dominates naive additive prediction.
    When two optimizations exhibit positive second-order synergy `synergy >= 1`,
    their composed gain `u1 + u2 + synergy` strictly exceeds `u1 + u2`. -/
theorem super_additive_dominates_sum
    (u1 u2 synergy : Nat) (hSyn : synergy >= 1) :
    u1 + u2 < u1 + u2 + synergy := by
  omega

/-- Theorem 2: Sub-additive interference strictly reduces composed gain below the additive sum.
    When pairwise interference `penalty >= 1` (`penalty <= u1 + u2`),
    composed gain `(u1 + u2) - penalty` is strictly less than `u1 + u2`. -/
theorem sub_additive_strictly_below_sum
    (u1 u2 penalty : Nat) (hPen : penalty >= 1) (hBound : penalty <= u1 + u2) :
    (u1 + u2) - penalty < u1 + u2 := by
  omega

/-- Theorem 3: Exact negative-synergy (destructive conflict) threshold.
    Composing `o1` and `o2` is strictly worse than running `o1` alone iff
    the pairwise interference penalty `penalty` exceeds `u2`. -/
theorem negative_synergy_worse_than_singleton
    (u1 u2 penalty : Nat) (hCrit : penalty > u2) (hBound : penalty <= u1 + u2) :
    (u1 + u2) - penalty < u1 := by
  omega

/-- Theorem 4: Individually Pareto-optimal optimizations can yield a Pareto-dominated pair.
    If composing `o1` and `o2` incurs destructive interference (`penalty > u2`) and
    non-negative additional quality cost (`q2 >= 0`, coupling `e12 >= 0`), then
    singleton `{o1}` strictly Pareto-dominates the pair `{o1, o2}`. -/
theorem destructive_conflict_pareto_dominated
    (u1 u2 penalty q1 q2 e12 : Nat)
    (hCrit : penalty > u2) (hBound : penalty <= u1 + u2) :
    ParetoDominates u1 q1 ((u1 + u2) - penalty) (q1 + q2 + e12) := by
  left
  constructor
  · omega
  · omega

/-- Theorem 5: Shared-bottleneck Amdahl overlap forces strict sub-additivity.
    If two optimizations target the same bottleneck component of size `B`,
    with individual savings `r1 <= B` and `r2 <= B` whose sum exceeds `B` (`r1 + r2 > B`),
    then the capped achievable saving `min B (r1 + r2)` is strictly less than `r1 + r2`. -/
theorem amdahl_overlap_subadditivity
    (B r1 r2 : Nat) (hOverlap : r1 + r2 > B) :
    Nat.min B (r1 + r2) < r1 + r2 := by
  have hEq : Nat.min B (r1 + r2) = B := Nat.min_eq_left (Nat.le_of_lt hOverlap)
  rw [hEq]
  exact hOverlap

/-- Theorem 6: Monotonicity of compatible (conflict-bounded) composition.
    Adding optimization `o_k` with standalone gain `u_k` to an existing subset of
    utility `U_S` strictly improves total utility whenever its total pairwise
    interference penalty `P_k` against `S` satisfies `P_k < u_k`. -/
theorem conflict_free_composition_monotone
    (U_S u_k P_k : Nat) (hNet : P_k < u_k) :
    U_S < U_S + (u_k - P_k) := by
  omega

/-- Theorem 7: Third-order coupling upper-bound (quadratic model optimism).
    For a triple `{o1, o2, o3}` with pairwise penalties `c12, c13, c23` and
    non-negative third-order interference `c123`, the true triple utility is
    always bounded above by the second-order pairwise model. -/
theorem triple_inclusion_exclusion_bound
    (u1 u2 u3 c12 c13 c23 c123 : Nat) :
    (u1 + u2 + u3) - (c12 + c13 + c23 + c123) <= (u1 + u2 + u3) - (c12 + c13 + c23) := by
  omega

/-- Theorem 8: Super-additive quality degradation infeasibility.
    Even when `o1` and `o2` each individually satisfy the quality SLO `q1 <= Q_max`
    and `q2 <= Q_max`, positive error coupling `e12` such that `q1 + q2 + e12 > Q_max`
    makes their composition strictly infeasible. -/
theorem quality_superadditive_infeasibility
    (q1 q2 e12 Q_max : Nat)
    (_h1 : q1 <= Q_max) (_h2 : q2 <= Q_max)
    (hViol : q1 + q2 + e12 > Q_max) :
    Q_max < q1 + q2 + e12 := by
  exact hViol

/-- Theorem 9: Soundness of exact branch-and-bound pruning in the conflict-matrix optimizer.
    If every extension `S'` of partial subset `S` has utility `U_ext <= U_cur + rem_upper`,
    and `U_cur + rem_upper <= U_best`, then `U_ext <= U_best` (pruning never drops an optimum). -/
theorem exact_branch_and_bound_pruning
    (U_cur rem_upper U_ext U_best : Nat)
    (hUpper : U_ext <= U_cur + rem_upper)
    (hPrune : U_cur + rem_upper <= U_best) :
    U_ext <= U_best :=
  Nat.le_trans hUpper hPrune

/-- Theorem 10: Shared-fabric capacity contention theorem (e.g., PCIe Gen5 / NIC collision).
    If two optimizations each individually fit within fabric bandwidth `B_max`
    (`b1 <= B_max`, `b2 <= B_max`), yet `b1 + b2 > B_max`, then simultaneous
    deployment strictly oversubscribes the fabric (`b1 + b2 - B_max >= 1`). -/
theorem shared_bottleneck_contention_bound
    (b1 b2 B_max : Nat)
    (_h1 : b1 <= B_max) (_h2 : b2 <= B_max)
    (hOver : b1 + b2 > B_max) :
    b1 + b2 - B_max >= 1 := by
  omega

end ParetoConflictAlgebra
