/-!
Machine-checked pure Lean 4 (`Init`-only) formal verification for
`cuda-graph-dynamic-shape-bucketing-optbucket` (Wave 18).

Zero `import Mathlib`, zero `sorry`, zero custom `axiom`s.
Verifies:
  1. HBM capture-memory linear budget feasibility (`hbm_linear_budget_feasible`)
  2. Unbounded per-shape capture OOM threshold (`unbounded_capture_oom`)
  3. Power-of-2 worst-case <2x padded size bound (`pow2_worst_case_padding_upper_bound`)
  4. Power-of-2 strict <50% waste fraction bound (`pow2_padding_waste_lt_half`)
  5. Power-of-2 adversarial peak x = h + 1 exact 50% limit (`pow2_adversarial_peak_lower_bound`)
  6. Eager-vs-CUDA-Graph CPU launch crossover (`eager_vs_graph_crossover`)
  7. Eager fallback beats excessive padding above crossover (`eager_fallback_beats_excessive_padding`)
  8. Per-shape cost monotonicity under bucket superset (`shape_cost_monotone_in_superset`)
  9. Expected weighted cost monotonicity under bucket superset (`weighted_cost_monotone_in_superset`)
 10. Optimal DP cost monotonicity in bucket budget K (`dp_optimal_monotone_in_K`)
 11. Global optimality of DP minimum over all K-bounded bucket plans (`dp_optimal_le_any_feasible`)
-/

namespace CudaGraphBucketing

/-! ### 1. HBM Capture-Memory Linear Budget Law -/

/-- Theorem 1: If `k ≤ M_cap / m_graph` with `m_graph > 0`, then linear capture HBM
`k * m_graph` strictly respects the HBM cap `M_cap`. -/
theorem hbm_linear_budget_feasible (k m M : Nat) (_hm : m > 0) (hk : k ≤ M / m) :
    k * m ≤ M := by
  have h1 : k * m ≤ (M / m) * m := Nat.mul_le_mul_right m hk
  have h2 : (M / m) * m ≤ M := by
    have hdiv := Nat.div_add_mod M m
    have hcomm : m * (M / m) = (M / m) * m := Nat.mul_comm m (M / m)
    omega
  exact Nat.le_trans h1 h2

/-- Theorem 2: Exact OOM `breaks_at` threshold for unbounded per-shape capture:
if distinct shape count `n > M_cap / m_graph` (`m_graph > 0`), then `n * m_graph > M_cap`. -/
theorem unbounded_capture_oom (n m M : Nat) (hm : m > 0) (hn : n > M / m) :
    n * m > M := by
  have hle : M / m + 1 ≤ n := hn
  have hmul : (M / m + 1) * m ≤ n * m := Nat.mul_le_mul_right m hle
  have hdiv := Nat.div_add_mod M m
  have hmod : M % m < m := Nat.mod_lt M hm
  have hcomm : m * (M / m) = (M / m) * m := Nat.mul_comm m (M / m)
  have hexp : (M / m + 1) * m = (M / m) * m + m := Nat.succ_mul (M / m) m
  omega

/-! ### 2. Power-of-2 Geometric Bucketing 2x Padding Waste Bounds -/

/-- Theorem 3: For any shape `x` covered by the tightest power-of-2 bucket `b = 2 * h`
(`h < x ≤ 2 * h`), padded compute is strictly less than `2 * x`. -/
theorem pow2_worst_case_padding_upper_bound (x h : Nat) (hlo : h < x) (_hhi : x ≤ 2 * h) :
    2 * h < 2 * x := by
  omega

/-- Theorem 4: Equivalently, the padding waste `2 * h - x` is strictly less than half
the padded bucket size `2 * h` (i.e., strictly < 50% FLOP waste). -/
theorem pow2_padding_waste_lt_half (x h : Nat) (hlo : h < x) (hhi : x ≤ 2 * h) :
    2 * (2 * h - x) < 2 * h := by
  omega

/-- Theorem 5: Adversarial unimodal peak just above a power of 2 (`x = h + 1`, `b = 2 * h`):
padding waste satisfies `2 * (b - x) + 2 = b`, approaching 50% arbitrarily closely as `h` grows. -/
theorem pow2_adversarial_peak_lower_bound (h : Nat) (hh : h ≥ 1) :
    2 * (2 * h - (h + 1)) + 2 = 2 * h := by
  omega

/-! ### 3. Eager-vs-CUDA-Graph Launch Crossover & Eager Tail Fallback -/

def gpuTime (t_base alpha b : Nat) : Nat :=
  t_base + alpha * b

def eagerLatency (t_base alpha t_cpu_eager b : Nat) : Nat :=
  max (gpuTime t_base alpha b) t_cpu_eager

def eagerLatencyWithSync (t_base alpha t_cpu_eager t_sync b : Nat) : Nat :=
  if gpuTime t_base alpha b < t_cpu_eager then t_cpu_eager
  else gpuTime t_base alpha b + t_sync

def graphLatency (t_base alpha t_cpu_graph b : Nat) : Nat :=
  t_cpu_graph + gpuTime t_base alpha b

/-- Theorem 6: Below the CPU launch crossover (`t_base + alpha * b + t_cpu_graph < t_cpu_eager`),
exact CUDA Graph replay strictly beats eager execution. -/
theorem eager_vs_graph_crossover (t_base alpha t_cpu_eager t_cpu_graph b : Nat)
    (hcross : t_base + alpha * b + t_cpu_graph < t_cpu_eager) :
    graphLatency t_base alpha t_cpu_graph b < eagerLatency t_base alpha t_cpu_eager b := by
  unfold graphLatency eagerLatency gpuTime
  omega

/-- Theorem 7: Above the launch crossover (`gpuTime(x) ≥ t_cpu_eager`), if padding penalty
plus graph replay exceeds eager sync overhead (`t_sync < t_cpu_graph + alpha * (b - x)`),
eager fallback strictly beats padded CUDA Graph execution. -/
theorem eager_fallback_beats_excessive_padding
    (t_base alpha t_cpu_eager t_sync t_cpu_graph x b : Nat)
    (hxb : x ≤ b)
    (hgpu : gpuTime t_base alpha x ≥ t_cpu_eager)
    (hpad : t_sync < t_cpu_graph + alpha * (b - x)) :
    eagerLatencyWithSync t_base alpha t_cpu_eager t_sync x <
      graphLatency t_base alpha t_cpu_graph b := by
  unfold eagerLatencyWithSync graphLatency gpuTime at *
  have hnotlt : ¬ (t_base + alpha * x < t_cpu_eager) := by omega
  simp [hnotlt]
  have hmul : alpha * b = alpha * x + alpha * (b - x) := by
    have hsum : b = x + (b - x) := by omega
    conv => lhs; rw [hsum]
    exact Nat.mul_add alpha x (b - x)
  omega

/-! ### 4. Bucket-Set Monotonicity & Exact DP Optimality in Budget K -/

/-- Exact per-shape execution cost with eager fallback over a bucket list `B`:
takes the minimum of `eagerCost x` and `graphCost b` across all covering buckets `b ∈ B` with `x ≤ b`. -/
def shapeCost (eagerCost graphCost : Nat → Nat) (x : Nat) : List Nat → Nat
  | [] => eagerCost x
  | b :: bs =>
    let rest := shapeCost eagerCost graphCost x bs
    if x ≤ b then min (graphCost b) rest else rest

theorem shapeCost_le_eager (eagerCost graphCost : Nat → Nat) (x : Nat) (B : List Nat) :
    shapeCost eagerCost graphCost x B ≤ eagerCost x := by
  induction B with
  | nil => exact Nat.le_refl _
  | cons b bs ih =>
    unfold shapeCost
    split
    · exact Nat.le_trans (Nat.min_le_right _ _) ih
    · exact ih

theorem shapeCost_le_mem (eagerCost graphCost : Nat → Nat) (x b : Nat) (B : List Nat)
    (hmem : b ∈ B) (hxb : x ≤ b) :
    shapeCost eagerCost graphCost x B ≤ graphCost b := by
  induction B with
  | nil => cases hmem
  | cons b' bs ih =>
    unfold shapeCost
    cases hmem with
    | head =>
      simp [hxb]
      exact Nat.min_le_left _ _
    | tail _ htail =>
      have hrec := ih htail
      split
      · exact Nat.le_trans (Nat.min_le_right _ _) hrec
      · exact hrec

/-- Theorem 8: Adding buckets (moving to any superset `B1 ⊆ B2`) never increases per-shape cost. -/
theorem shape_cost_monotone_in_superset
    (eagerCost graphCost : Nat → Nat) (x : Nat) (B1 B2 : List Nat)
    (hsub : ∀ b, b ∈ B1 → b ∈ B2) :
    shapeCost eagerCost graphCost x B2 ≤ shapeCost eagerCost graphCost x B1 := by
  induction B1 with
  | nil =>
    exact shapeCost_le_eager eagerCost graphCost x B2
  | cons b bs ih =>
    have hb_in : b ∈ B2 := hsub b (List.Mem.head bs)
    have hsub_tail : ∀ b', b' ∈ bs → b' ∈ B2 := fun b' hm => hsub b' (List.Mem.tail b hm)
    have hrest : shapeCost eagerCost graphCost x B2 ≤ shapeCost eagerCost graphCost x bs :=
      ih hsub_tail
    by_cases hxb : x ≤ b
    · have hb_le : shapeCost eagerCost graphCost x B2 ≤ graphCost b :=
        shapeCost_le_mem eagerCost graphCost x b B2 hb_in hxb
      have hrhs :
          shapeCost eagerCost graphCost x (b :: bs) =
            min (graphCost b) (shapeCost eagerCost graphCost x bs) := by
        simp [shapeCost, hxb]
      rw [hrhs]
      exact Nat.le_min.mpr ⟨hb_le, hrest⟩
    · have hrhs :
          shapeCost eagerCost graphCost x (b :: bs) = shapeCost eagerCost graphCost x bs := by
        simp [shapeCost, hxb]
      rw [hrhs]
      exact hrest

/-- Expected weighted latency over a discrete distribution `dist : List (Nat × Nat)` of `(shape, weight)`. -/
def weightedCost (eagerCost graphCost : Nat → Nat) (dist : List (Nat × Nat)) (B : List Nat) : Nat :=
  match dist with
  | [] => 0
  | (x, w) :: rest => w * shapeCost eagerCost graphCost x B + weightedCost eagerCost graphCost rest B

/-- Theorem 9: Expected weighted latency is monotonically non-increasing under bucket supersets. -/
theorem weighted_cost_monotone_in_superset
    (eagerCost graphCost : Nat → Nat) (dist : List (Nat × Nat)) (B1 B2 : List Nat)
    (hsub : ∀ b, b ∈ B1 → b ∈ B2) :
    weightedCost eagerCost graphCost dist B2 ≤ weightedCost eagerCost graphCost dist B1 := by
  induction dist with
  | nil => exact Nat.le_refl 0
  | cons p rest ih =>
    cases p with
    | mk x w =>
      unfold weightedCost
      have hsc := shape_cost_monotone_in_superset eagerCost graphCost x B1 B2 hsub
      have hmul : w * shapeCost eagerCost graphCost x B2 ≤ w * shapeCost eagerCost graphCost x B1 :=
        Nat.mul_le_mul_left w hsc
      exact Nat.add_le_add hmul ih

/-- Optimal expected cost over all candidate bucket plans of cardinality `≤ K`,
defaulting to the empty-bucket (pure eager) plan. -/
def optOverK (eagerCost graphCost : Nat → Nat) (dist : List (Nat × Nat))
    (candidates : List (List Nat)) (K : Nat) : Nat :=
  match candidates with
  | [] => weightedCost eagerCost graphCost dist []
  | B :: rest =>
    let restOpt := optOverK eagerCost graphCost dist rest K
    if B.length ≤ K then min (weightedCost eagerCost graphCost dist B) restOpt else restOpt

/-- Theorem 10: Optimal DP expected latency is monotonically non-increasing in bucket budget `K`. -/
theorem dp_optimal_monotone_in_K
    (eagerCost graphCost : Nat → Nat) (dist : List (Nat × Nat))
    (candidates : List (List Nat)) (K : Nat) :
    optOverK eagerCost graphCost dist candidates (K + 1) ≤
      optOverK eagerCost graphCost dist candidates K := by
  induction candidates with
  | nil => exact Nat.le_refl _
  | cons B rest ih =>
    unfold optOverK
    by_cases hle : B.length ≤ K
    · have hle1 : B.length ≤ K + 1 := Nat.le_succ_of_le hle
      simp [hle, hle1]
      exact Nat.le_min.mpr ⟨Nat.min_le_left _ _, Nat.le_trans (Nat.min_le_right _ _) ih⟩
    · simp [hle]
      by_cases hle1 : B.length ≤ K + 1
      · simp [hle1]
        exact Nat.le_trans (Nat.min_le_right _ _) ih
      · simp [hle1]
        exact ih

/-- Theorem 11: Global optimality — `optOverK` achieves expected latency `≤` every feasible
bucket configuration `B` in `candidates` with `B.length ≤ K`. -/
theorem dp_optimal_le_any_feasible
    (eagerCost graphCost : Nat → Nat) (dist : List (Nat × Nat))
    (candidates : List (List Nat)) (K : Nat) (B : List Nat)
    (hmem : B ∈ candidates) (hlen : B.length ≤ K) :
    optOverK eagerCost graphCost dist candidates K ≤ weightedCost eagerCost graphCost dist B := by
  induction candidates with
  | nil => cases hmem
  | cons C rest ih =>
    unfold optOverK
    cases hmem with
    | head =>
      simp [hlen]
      exact Nat.min_le_left _ _
    | tail _ htail =>
      have hrec := ih htail
      split
      · exact Nat.le_trans (Nat.min_le_right _ _) hrec
      · exact hrec

end CudaGraphBucketing
