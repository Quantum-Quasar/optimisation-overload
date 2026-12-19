/-
  FairPin-MultiTurnKV: Pure Lean 4 Formal Verification (Init only)
  Zero Mathlib, zero sorry, zero custom axioms.

  Formalizes:
    1. Total HBM capacity invariant across admit & evict-then-admit transitions
    2. Pin-budget zero-OOM guarantee (sum of per-tenant pins <= C)
    3. Pigeonhole reclaimable-excess existence (List Nat induction):
       if sum(u) >= K * F and some u_i < F, there exists u_j > F
    4. Per-tenant minimum cache floor guarantee under cross-tenant eviction
    5. Work-conserving elastic borrowing strictly dominates static partitioning
    6. Exact Cauchy-Schwarz bound for Jain's Fairness Index: (sum x)^2 <= n * sum(x^2)
    7. Exact Jain Fairness Index lower bound J(x) >= (m / M)^2 under floor m & cap M
    8. Exact Jain Fairness Index = 1 under equal allocation
    9. Thrashing-free working-set retention when W_i <= protected floor F
   10. Unbounded-pinning OOM / admission-starvation impossibility theorem
-/

namespace FairPinMultiTurnKV

/-- Sum of a list of natural numbers. -/
def sumList : List Nat → Nat
  | [] => 0
  | x :: xs => x + sumList xs

/-- Sum of squares of a list of natural numbers. -/
def sumSq : List Nat → Nat
  | [] => 0
  | x :: xs => x * x + sumSq xs

/-- Theorem 1: Total HBM capacity invariant.
    Admitting 1 block when U < C keeps U + 1 <= C; evicting 1 block then admitting 1
    when U = C (with C > 0) preserves exact occupancy C <= C. -/
theorem total_hbm_capacity_invariant (U C : Nat) (hU : U ≤ C) (hC : 0 < C) :
    (if U < C then U + 1 else (U - 1) + 1) ≤ C := by
  by_cases h : U < C
  · simp [h]; omega
  · simp [h]; omega

/-- Theorem 2: Per-tenant pin cap guarantees zero pin-induced OOM.
    If every tenant's pinned blocks p_i <= F and (length pins) * F <= C,
    then sumList pins <= C. -/
theorem pin_budget_sum_le :
    ∀ (pins : List Nat) (F : Nat),
      (∀ p ∈ pins, p ≤ F) → sumList pins ≤ pins.length * F
  | [], _, _ => by simp [sumList]
  | p :: ps, F, h => by
    simp only [sumList, List.length_cons]
    have hp : p ≤ F := h p (by simp)
    have hps : sumList ps ≤ ps.length * F :=
      pin_budget_sum_le ps F (fun q hq => h q (by simp [hq]))
    have hmul : (ps.length + 1) * F = ps.length * F + F := Nat.succ_mul ps.length F
    omega

theorem pin_budget_no_oom (pins : List Nat) (F C : Nat)
    (hcap : ∀ p ∈ pins, p ≤ F) (hfloor : pins.length * F ≤ C) :
    sumList pins ≤ C :=
  Nat.le_trans (pin_budget_sum_le pins F hcap) hfloor

/-- Helper lemma: if every element of a list is <= F, then sumList xs <= xs.length * F. -/
theorem sum_le_of_all_le :
    ∀ (xs : List Nat) (F : Nat),
      (∀ x ∈ xs, x ≤ F) → sumList xs ≤ xs.length * F :=
  pin_budget_sum_le

/-- Helper lemma: if all elements are <= F and one element is < F, then sumList xs < xs.length * F. -/
theorem sum_lt_of_all_le_exists_lt :
    ∀ (xs : List Nat) (F : Nat),
      (∀ x ∈ xs, x ≤ F) → (∃ x ∈ xs, x < F) → sumList xs < xs.length * F
  | [], _, _, ⟨_, hx, _⟩ => by simp at hx
  | x :: xs, F, hle, hex => by
    simp only [sumList, List.length_cons]
    have hmul : (xs.length + 1) * F = xs.length * F + F := Nat.succ_mul xs.length F
    by_cases hlt : x < F
    · have hrest : sumList xs ≤ xs.length * F :=
        sum_le_of_all_le xs F (fun y hy => hle y (by simp [hy]))
      omega
    · have hxle : x ≤ F := hle x (by simp)
      rcases hex with ⟨y, hy, hylt⟩
      simp only [List.mem_cons] at hy
      cases hy with
      | inl heq => subst heq; omega
      | inr hmem =>
        have hrest : sumList xs < xs.length * F :=
          sum_lt_of_all_le_exists_lt xs F (fun z hz => hle z (by simp [hz])) ⟨y, hmem, hylt⟩
        omega

/-- Theorem 3: Pigeonhole reclaimable-excess theorem.
    If total cache usage satisfies sumList us >= us.length * F (e.g., pool is full at C >= K*F)
    and some tenant is below its fair-share floor (u_i < F), then there MUST exist
    a tenant with strictly positive over-share excess (u_j > F) that can be evicted
    without violating any tenant's minimum floor. -/
theorem pigeonhole_reclaimable_excess (us : List Nat) (F : Nat)
    (hfull : us.length * F ≤ sumList us)
    (hbelow : ∃ u ∈ us, u < F) :
    ∃ v ∈ us, F < v := by
  induction us with
  | nil =>
    rcases hbelow with ⟨_, hmem, _⟩
    simp at hmem
  | cons x xs ih =>
    by_cases hx : F < x
    · exact ⟨x, by simp, hx⟩
    · have hxle : x ≤ F := by omega
      by_cases hex : ∃ v ∈ xs, F < v
      · rcases hex with ⟨v, hv, hgt⟩
        exact ⟨v, by simp [hv], hgt⟩
      · have hall : ∀ z ∈ x :: xs, z ≤ F := by
          intro z hz
          simp only [List.mem_cons] at hz
          cases hz with
          | inl heq => subst heq; exact hxle
          | inr hmem =>
            by_cases hgt : F < z
            · exact False.elim (hex ⟨z, hmem, hgt⟩)
            · omega
        have hstrict := sum_lt_of_all_le_exists_lt (x :: xs) F hall hbelow
        omega

/-- Theorem 4: Per-tenant minimum cache guarantee under fair-share eviction.
    Evicting 1 block only from a victim with u_victim > F preserves u_victim - 1 >= F,
    and never reduces any tenant already at or below F. -/
theorem per_tenant_min_guarantee (u F : Nat) (hge : F ≤ u) :
    F ≤ (if F < u then u - 1 else u) := by
  by_cases h : F < u
  · simp [h]; omega
  · simp [h]; exact hge

/-- Theorem 5: Work-conserving elastic borrowing strictly beats strict static partitioning.
    When an idle tenant uses u_idle < F, its slack (F - u_idle) lets an active tenant with
    working set W > F hold strictly more than static partition's cap F. -/
theorem work_conserving_beats_static (F u_idle W : Nat)
    (hidle : u_idle < F) (hneed : F < W) :
    F < min W (F + (F - u_idle)) := by
  have h1 : F < F + (F - u_idle) := by omega
  exact Nat.lt_min.mpr ⟨hneed, h1⟩

/-- Helper lemma: 2 * (a * b) <= a^2 + b^2 in Nat. -/
theorem two_mul_le_sq_add_sq (a b : Nat) : 2 * (a * b) ≤ a * a + b * b := by
  by_cases h : a ≤ b
  · have h1 : b = a + (b - a) := by omega
    have hsq : b * b = a * a + 2 * (a * (b - a)) + (b - a) * (b - a) := by
      conv => lhs; rw [h1]
      rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]
      have hc : (b - a) * a = a * (b - a) := Nat.mul_comm _ _
      omega
    have h2 : 2 * (a * b) = 2 * (a * a) + 2 * (a * (b - a)) := by
      conv => lhs; rw [h1]
      rw [Nat.mul_add, Nat.mul_add]
    omega
  · have hba : b ≤ a := by omega
    have h1 : a = b + (a - b) := by omega
    have hsq : a * a = b * b + 2 * (b * (a - b)) + (a - b) * (a - b) := by
      conv => lhs; rw [h1]
      rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]
      have hc : (a - b) * b = b * (a - b) := Nat.mul_comm _ _
      omega
    have h2 : 2 * (a * b) = 2 * (b * b) + 2 * (b * (a - b)) := by
      rw [Nat.mul_comm a b]
      conv => lhs; rw [h1]
      rw [Nat.mul_add, Nat.mul_add]
    omega

/-- Helper lemma: 2 * (x * sumList xs) <= xs.length * (x * x) + sumSq xs. -/
theorem cross_term_le_sq :
    ∀ (x : Nat) (xs : List Nat),
      2 * (x * sumList xs) ≤ xs.length * (x * x) + sumSq xs
  | _, [] => by simp [sumList, sumSq]
  | x, y :: ys => by
    simp only [sumList, sumSq, List.length_cons]
    have h1 : 2 * (x * y) ≤ x * x + y * y := two_mul_le_sq_add_sq x y
    have h2 : 2 * (x * sumList ys) ≤ ys.length * (x * x) + sumSq ys := cross_term_le_sq x ys
    have hdist : 2 * (x * (y + sumList ys)) = 2 * (x * y) + 2 * (x * sumList ys) := by
      rw [Nat.mul_add, Nat.mul_add]
    have hlen : (ys.length + 1) * (x * x) = ys.length * (x * x) + x * x :=
      Nat.succ_mul ys.length (x * x)
    omega

/-- Theorem 6: Cauchy-Schwarz upper bound for Jain's Fairness Index.
    For ANY allocation vector xs, (sumList xs)^2 <= xs.length * sumSq xs,
    which proves J(xs) = (sum x)^2 / (n * sum(x^2)) <= 1. -/
theorem jain_fairness_bounded_one :
    ∀ (xs : List Nat), sumList xs * sumList xs ≤ xs.length * sumSq xs
  | [] => by simp [sumList, sumSq]
  | x :: xs => by
    simp only [sumList, sumSq, List.length_cons]
    have ih : sumList xs * sumList xs ≤ xs.length * sumSq xs := jain_fairness_bounded_one xs
    have hcross : 2 * (x * sumList xs) ≤ xs.length * (x * x) + sumSq xs := cross_term_le_sq x xs
    have hlhs : (x + sumList xs) * (x + sumList xs)
              = x * x + 2 * (x * sumList xs) + sumList xs * sumList xs := by
      rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]
      have hc : sumList xs * x = x * sumList xs := Nat.mul_comm _ _
      omega
    have hrhs : (xs.length + 1) * (x * x + sumSq xs)
              = xs.length * (x * x) + xs.length * sumSq xs + x * x + sumSq xs := by
      rw [Nat.succ_mul, Nat.mul_add]
      omega
    omega

/-- Helper lemma: lower bound on sumList when every element >= m. -/
theorem sum_ge_of_all_ge :
    ∀ (xs : List Nat) (m : Nat),
      (∀ x ∈ xs, m ≤ x) → xs.length * m ≤ sumList xs
  | [], _, _ => by simp [sumList]
  | x :: xs, m, h => by
    simp only [sumList, List.length_cons]
    have hx : m ≤ x := h x (by simp)
    have hxs : xs.length * m ≤ sumList xs :=
      sum_ge_of_all_ge xs m (fun y hy => h y (by simp [hy]))
    have hmul : (xs.length + 1) * m = xs.length * m + m := Nat.succ_mul xs.length m
    omega

/-- Helper lemma: upper bound on sumSq when every element <= M. -/
theorem sumSq_le_of_all_le :
    ∀ (xs : List Nat) (M : Nat),
      (∀ x ∈ xs, x ≤ M) → sumSq xs ≤ xs.length * (M * M)
  | [], _, _ => by simp [sumSq]
  | x :: xs, M, h => by
    simp only [sumSq, List.length_cons]
    have hx : x ≤ M := h x (by simp)
    have hxsq : x * x ≤ M * M := Nat.mul_le_mul hx hx
    have hxs : sumSq xs ≤ xs.length * (M * M) :=
      sumSq_le_of_all_le xs M (fun y hy => h y (by simp [hy]))
    have hmul : (xs.length + 1) * (M * M) = xs.length * (M * M) + M * M :=
      Nat.succ_mul xs.length (M * M)
    omega

/-- Theorem 7: Exact Jain Fairness Index lower bound J(xs) >= (m / M)^2.
    Whenever every tenant receives at least m blocks (fair-share floor) and at most M blocks,
      (m * m) * (n * sumSq xs) <= (M * M) * (sumList xs * sumList xs),
    proved in exact Nat arithmetic for any number of tenants n. -/
theorem jain_fairness_lower_bound (xs : List Nat) (m M : Nat)
    (hlo : ∀ x ∈ xs, m ≤ x) (hhi : ∀ x ∈ xs, x ≤ M) :
    (m * m) * (xs.length * sumSq xs) ≤ (M * M) * (sumList xs * sumList xs) := by
  have hsum : xs.length * m ≤ sumList xs := sum_ge_of_all_ge xs m hlo
  have hsq : sumSq xs ≤ xs.length * (M * M) := sumSq_le_of_all_le xs M hhi
  have h1 : (m * m) * (xs.length * sumSq xs) ≤ (m * m) * (xs.length * (xs.length * (M * M))) :=
    Nat.mul_le_mul_left (m * m) (Nat.mul_le_mul_left xs.length hsq)
  have h2 : (xs.length * m) * (xs.length * m) ≤ sumList xs * sumList xs :=
    Nat.mul_le_mul hsum hsum
  have h3 : (M * M) * ((xs.length * m) * (xs.length * m)) ≤ (M * M) * (sumList xs * sumList xs) :=
    Nat.mul_le_mul_left (M * M) h2
  have heq : (m * m) * (xs.length * (xs.length * (M * M)))
           = (M * M) * ((xs.length * m) * (xs.length * m)) := by
    have ha : (xs.length * m) * (xs.length * m) = (xs.length * xs.length) * (m * m) := by
      rw [Nat.mul_assoc, ← Nat.mul_assoc m xs.length m, Nat.mul_comm m xs.length,
          Nat.mul_assoc xs.length m m, ← Nat.mul_assoc]
    have hb : xs.length * (xs.length * (M * M)) = (xs.length * xs.length) * (M * M) := by
      rw [Nat.mul_assoc]
    rw [ha, hb, ← Nat.mul_assoc, Nat.mul_comm (m * m) (xs.length * xs.length),
        Nat.mul_assoc (xs.length * xs.length) (m * m) (M * M),
        Nat.mul_comm (m * m) (M * M), ← Nat.mul_assoc,
        Nat.mul_comm (xs.length * xs.length) (M * M), Nat.mul_assoc]
  exact Nat.le_trans h1 (heq ▸ h3)

/-- Theorem 8: Perfect Jain fairness (J = 1) when all n tenants hold equal share s. -/
theorem jain_perfect_equality (n s : Nat) :
    sumList (List.replicate n s) * sumList (List.replicate n s)
    = (List.replicate n s).length * sumSq (List.replicate n s) := by
  have hsum : ∀ k, sumList (List.replicate k s) = k * s := by
    intro k
    induction k with
    | zero => simp [sumList]
    | succ k' ih =>
      simp only [List.replicate_succ, sumList, ih]
      rw [Nat.succ_mul, Nat.add_comm]
  have hsq : ∀ k, sumSq (List.replicate k s) = k * (s * s) := by
    intro k
    induction k with
    | zero => simp [sumSq]
    | succ k' ih =>
      simp only [List.replicate_succ, sumSq, ih]
      rw [Nat.succ_mul, Nat.add_comm]
  rw [hsum n, hsq n, List.length_replicate]
  rw [Nat.mul_assoc, ← Nat.mul_assoc s n s, Nat.mul_comm s n,
      Nat.mul_assoc n s s, ← Nat.mul_assoc]

/-- Theorem 9: Thrashing-free working-set condition.
    If tenant i's active multi-turn prefix working set W_i <= F (its protected floor),
    then any cross-tenant eviction pass leaves all W_i pinned blocks resident
    (zero prefix evictions across T external bursts). -/
def protectedResidency (W F : Nat) : Nat → Nat
  | 0 => W
  | T + 1 =>
    let cur := protectedResidency W F T
    if F < cur then cur - 1 else cur

theorem thrashing_free_working_set (W F T : Nat) (hW : W ≤ F) :
    protectedResidency W F T = W := by
  induction T with
  | zero => rfl
  | succ t ih =>
    simp only [protectedResidency, ih]
    have hnot : ¬(F < W) := by omega
    simp [hnot]

/-- Theorem 10: Unbounded pinning OOM / starvation impossibility.
    If a hog tenant pins P_hog = C blocks without a per-tenant cap, remaining free
    capacity is 0, so any arriving tenant needing r > 0 blocks suffers OOM starvation. -/
theorem unbounded_pin_starvation (C P_hog r : Nat) (hfull : C ≤ P_hog) (hr : 0 < r) :
    C - P_hog < r := by
  omega

end FairPinMultiTurnKV
