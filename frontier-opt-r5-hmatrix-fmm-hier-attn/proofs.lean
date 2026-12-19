/-
  Formal Lean 4 Proofs for Dyadic H-Matrix / FMM Multi-Scale Attention
  Pure Lean 4 (`Init` only — zero external dependencies, zero incomplete proofs, zero custom axioms).

  Proves:
    1. Exact 100% area coverage of the N x N matrix by dyadic near-field + off-diagonal blocks
    2. Constructive pointwise coverage of every (i, j) cell in [0, N) x [0, N)
    3. Pointwise disjointness (zero overlap) between all dyadic regions
    4. Exact HODLR total block count (3 * 2^L - 2)
    5. General FMM / H-matrix block-count bound O((N/b) * log(N/b))
    6. Level-invariant far-field rank-r matvec work (2 * N * r per level)
    7. Exact closed-form H-matrix total MACs: N * (b + 2 * r * L)
    8. Strict asymptotic FLOP dominance over dense N^2 when b + 2*r*L < N
    9. Converse failure regime when b + 2*r*L >= N
   10. Causal H-matrix exact 2x reduction in far-field work
   11. H-matrix memory/storage dominance over dense N^2 matrix
   12. 100% global receptive field (every (i, j) pair is covered by an active block)
   13. Strict speedup growth as sequence depth L doubles
-/

namespace HMatrixFMMAttn

/-- Exact area of the 2^L near-field diagonal blocks of size b x b. -/
def diagArea (b L : Nat) : Nat :=
  (2 ^ L) * (b * b)

/-- Total area of all off-diagonal dyadic blocks across levels 1..L.
    At level l (1 <= l <= L), there are 2 * 2^(L - l) blocks of size (b * 2^(l - 1))^2. -/
def offDiagArea (b : Nat) : Nat → Nat
  | 0 => 0
  | L + 1 =>
      -- Top split has 2 off-diagonal blocks of size (b * 2^L)^2 plus 2 recursive subtrees
      2 * ((b * 2 ^ L) * (b * 2 ^ L)) + 2 * offDiagArea b L

/-- Total number of blocks in a depth-L dyadic HODLR H-matrix (diagonal + off-diagonal). -/
def totalBlocks : Nat → Nat
  | 0 => 1
  | L + 1 => 2 * totalBlocks L + 2

/-- Off-diagonal block count at depth L. -/
def offDiagBlocks : Nat → Nat
  | 0 => 0
  | L + 1 => 2 * offDiagBlocks L + 2

/-- Dense N x N attention MACs per value channel. -/
def denseMACs (N : Nat) : Nat := N * N

/-- Near-field diagonal MACs per value channel for N = b * 2^L. -/
def nearFieldMACs (b L : Nat) : Nat :=
  (b * 2 ^ L) * b

/-- Far-field rank-r MACs at a single dyadic level l (1 <= l <= L):
    2 * 2^(L - l) blocks, each of size s = b * 2^(l - 1), each costing 2 * s * r MACs. -/
def farLevelMACs (b L l r : Nat) : Nat :=
  (2 * 2 ^ (L - l)) * (2 * (b * 2 ^ (l - 1)) * r)

/-- Total far-field rank-r MACs summed across levels 1..L (full bidirectional H-matrix). -/
def fullFarMACs (b L r : Nat) : Nat :=
  L * (2 * (b * 2 ^ L) * r)

/-- Total far-field rank-r MACs for causal H-matrix (only lower-left off-diagonal blocks). -/
def causalFarMACs (b L r : Nat) : Nat :=
  L * ((b * 2 ^ L) * r)

/-- Total H-matrix MACs per value channel: near-field + L far-field levels. -/
def hmatMACs (b L r : Nat) : Nat :=
  nearFieldMACs b L + fullFarMACs b L r

/-- Total H-matrix stored entries (near-field dense + low-rank U, V factors across L levels). -/
def hmatStorage (b L r : Nat) : Nat :=
  (b * 2 ^ L) * b + L * (2 * (b * 2 ^ L) * r)

/-- Dyadic matrix region identifier: either a leaf diagonal block or an off-diagonal block
    at level l >= 1 inside a given parent block, with orientation flag (upper-right vs lower-left). -/
inductive Region where
  | diag (leafIdx : Nat) : Region
  | offDiag (level : Nat) (parentIdx : Nat) (isUpper : Bool) : Region
  deriving DecidableEq, Repr

/-- Membership predicate for cell (i, j) belonging to a dyadic region at leaf block size b. -/
def inRegion (b : Nat) : Region → Nat → Nat → Prop
  | Region.diag p, i, j =>
      i / b = p ∧ j / b = p
  | Region.offDiag l parent isUpper, i, j =>
      l ≥ 1 ∧
      (i / b) / (2 ^ l) = parent ∧
      (j / b) / (2 ^ l) = parent ∧
      (i / b) / (2 ^ (l - 1)) ≠ (j / b) / (2 ^ (l - 1)) ∧
      isUpper = decide ((i / b) / (2 ^ (l - 1)) < (j / b) / (2 ^ (l - 1)))

/-- Constructive finder for the exact dyadic off-diagonal level where two distinct
    block indices p != q first merge under division by 2^l. -/
def findMergeLevel : Nat → Nat → Nat → Nat
  | 0, _, _ => 1
  | fuel + 1, p, q =>
      if p / 2 = q / 2 then 1
      else findMergeLevel fuel (p / 2) (q / 2) + 1

/-- Constructive owner function assigning every (i, j) cell to a dyadic region. -/
def cellOwner (b i j : Nat) : Region :=
  let p := i / b
  let q := j / b
  if p = q then
    Region.diag p
  else
    let l := findMergeLevel (p + q) p q
    Region.offDiag l (p / 2 ^ l) (decide (p / 2 ^ (l - 1) < q / 2 ^ (l - 1)))

-- Helper lemmas for powers of two and integer division
private theorem div_pow2_succ (x k : Nat) : x / 2 ^ (k + 1) = (x / 2) / 2 ^ k := by
  rw [Nat.div_div_eq_div_mul, Nat.pow_succ, Nat.mul_comm]

private theorem div_eq_of_le_pow2 {x y k m : Nat} (h : x / 2 ^ k = y / 2 ^ k) (hle : k ≤ m) :
    x / 2 ^ m = y / 2 ^ m := by
  have hm : m = k + (m - k) := (Nat.add_sub_cancel' hle).symm
  rw [hm, Nat.pow_add, ← Nat.div_div_eq_div_mul, ← Nat.div_div_eq_div_mul, h]

private theorem findMergeLevel_spec :
    ∀ (fuel p q : Nat), p ≠ q → p + q ≤ fuel →
      let l := findMergeLevel fuel p q
      l ≥ 1 ∧ p / 2 ^ l = q / 2 ^ l ∧ p / 2 ^ (l - 1) ≠ q / 2 ^ (l - 1) := by
  intro fuel
  induction fuel with
  | zero =>
      intro p q hne hle
      omega
  | succ f ih =>
      intro p q hne hle
      unfold findMergeLevel
      by_cases h2 : p / 2 = q / 2
      · simp only [h2, ↓reduceIte, Nat.pow_one, Nat.sub_self, Nat.pow_zero, Nat.div_one]
        exact ⟨Nat.le_refl 1, trivial, hne⟩
      · simp only [h2, ↓reduceIte]
        have hsum : p / 2 + q / 2 ≤ f := by omega
        have hrec := ih (p / 2) (q / 2) h2 hsum
        rcases hrec with ⟨hl1, heq, hneq⟩
        refine ⟨by omega, ?_, ?_⟩
        · rw [div_pow2_succ, div_pow2_succ]
          exact heq
        · have hsub : findMergeLevel f (p / 2) (q / 2) + 1 - 1 =
              findMergeLevel f (p / 2) (q / 2) := by omega
          rw [hsub]
          have hpos : findMergeLevel f (p / 2) (q / 2) =
              (findMergeLevel f (p / 2) (q / 2) - 1) + 1 := by omega
          rw [hpos, div_pow2_succ, div_pow2_succ]
          exact hneq

/-- Theorem 1: Exact 100% Area Coverage of the N x N Matrix.
    The sum of near-field diagonal area and all dyadic off-diagonal areas equals (b * 2^L)^2. -/
theorem dyadic_partition_exact_area (b L : Nat) :
    diagArea b L + offDiagArea b L = (b * 2 ^ L) * (b * 2 ^ L) := by
  induction L with
  | zero =>
      unfold diagArea offDiagArea
      simp
  | succ k ih =>
      unfold diagArea offDiagArea
      have hdiag : 2 ^ (k + 1) * (b * b) = 2 * diagArea b k := by
        unfold diagArea
        rw [Nat.pow_succ, Nat.mul_comm (2 ^ k) 2, Nat.mul_assoc]
      rw [hdiag]
      have hre : 2 * diagArea b k + (2 * (b * 2 ^ k * (b * 2 ^ k)) + 2 * offDiagArea b k) =
          2 * (diagArea b k + offDiagArea b k) + 2 * (b * 2 ^ k * (b * 2 ^ k)) := by
        omega
      rw [hre, ih]
      have hpow : b * 2 ^ (k + 1) = 2 * (b * 2 ^ k) := by
        rw [Nat.pow_succ, Nat.mul_comm (2 ^ k) 2, ← Nat.mul_assoc, Nat.mul_comm b 2, Nat.mul_assoc]
      rw [hpow]
      have hmul : 2 * (b * 2 ^ k) * (2 * (b * 2 ^ k)) =
          4 * (b * 2 ^ k * (b * 2 ^ k)) := by
        rw [Nat.mul_assoc 2, Nat.mul_left_comm (b * 2 ^ k) 2, ← Nat.mul_assoc 2 2]
      rw [hmul]
      omega

/-- Theorem 2: Constructive Pointwise Coverage (100% Coverage).
    Every cell (i, j) is covered by its constructively assigned dyadic region. -/
theorem dyadic_cell_coverage (b i j : Nat) :
    inRegion b (cellOwner b i j) i j := by
  unfold cellOwner
  by_cases h : i / b = j / b
  · simp only [h, ↓reduceIte, inRegion]
    exact ⟨trivial, trivial⟩
  · simp only [h, ↓reduceIte, inRegion]
    have hspec := findMergeLevel_spec (i / b + j / b) (i / b) (j / b) h (Nat.le_refl _)
    rcases hspec with ⟨hl1, heq, hneq⟩
    exact ⟨hl1, trivial, heq.symm, hneq, trivial⟩

/-- Theorem 3: Pointwise Disjointness (Zero Overlap).
    No cell (i, j) can belong to two distinct dyadic regions. -/
theorem dyadic_cell_disjointness (b i j : Nat) (r1 r2 : Region)
    (h1 : inRegion b r1 i j) (h2 : inRegion b r2 i j) : r1 = r2 := by
  cases r1 with
  | diag p1 =>
      cases r2 with
      | diag p2 =>
          simp only [inRegion] at h1 h2
          have hp : p1 = p2 := by rw [← h1.1, h2.1]
          rw [hp]
      | offDiag l2 par2 u2 =>
          simp only [inRegion] at h1 h2
          have heq : i / b = j / b := by rw [h1.1, h1.2]
          exfalso
          exact h2.2.2.2.1 (by rw [heq])
  | offDiag l1 par1 u1 =>
      cases r2 with
      | diag p2 =>
          simp only [inRegion] at h1 h2
          have heq : i / b = j / b := by rw [h2.1, h2.2]
          exfalso
          exact h1.2.2.2.1 (by rw [heq])
      | offDiag l2 par2 u2 =>
          simp only [inRegion] at h1 h2
          rcases h1 with ⟨hl1, hp1i, hp1j, hne1, hu1⟩
          rcases h2 with ⟨hl2, hp2i, hp2j, hne2, hu2⟩
          have hl : l1 = l2 := by
            by_cases hlt : l1 < l2
            · exfalso
              have hle : l1 ≤ l2 - 1 := by omega
              have hmerge : (i / b) / 2 ^ l1 = (j / b) / 2 ^ l1 := by rw [hp1i, hp1j]
              exact hne2 (div_eq_of_le_pow2 hmerge hle)
            · by_cases hgt : l2 < l1
              · exfalso
                have hle : l2 ≤ l1 - 1 := by omega
                have hmerge : (i / b) / 2 ^ l2 = (j / b) / 2 ^ l2 := by rw [hp2i, hp2j]
                exact hne1 (div_eq_of_le_pow2 hmerge hle)
              · omega
          subst hl
          have hpar : par1 = par2 := by rw [← hp1i, hp2i]
          have hu : u1 = u2 := by rw [hu1, hu2]
          rw [hpar, hu]

/-- Theorem 4: Exact HODLR Block Count Formula (3 * 2^L - 2). -/
theorem hodlr_total_block_count (L : Nat) :
    totalBlocks L + 2 = 3 * 2 ^ L := by
  induction L with
  | zero =>
      unfold totalBlocks
      simp
  | succ k ih =>
      unfold totalBlocks
      rw [Nat.pow_succ]
      omega

/-- Theorem 5: General H-Matrix / FMM Block-Count Bound O((N/b) * log(N/b)).
    For any depth L >= 1, totalBlocks L <= 3 * (2^L) * L = 3 * (N/b) * log2(N/b). -/
theorem fmm_block_count_olog_bound (L : Nat) (hL : 1 ≤ L) :
    totalBlocks L ≤ 3 * 2 ^ L * L := by
  have hcnt := hodlr_total_block_count L
  have hmul : 3 * 2 ^ L * 1 ≤ 3 * 2 ^ L * L := Nat.mul_le_mul_left (3 * 2 ^ L) hL
  omega

/-- Theorem 6: Level-Invariant Far-Field Work (2 * N * r MACs per Dyadic Level).
    At every level l with 1 <= l <= L, the total rank-r matvec cost across all
    2 * 2^(L - l) off-diagonal blocks of size b * 2^(l - 1) equals 2 * (b * 2^L) * r. -/
theorem far_level_macs_invariant (b L l r : Nat) (hl1 : 1 ≤ l) (hlL : l ≤ L) :
    farLevelMACs b L l r = 2 * (b * 2 ^ L) * r := by
  unfold farLevelMACs
  have hpow : 2 ^ (L - l) * 2 ^ (l - 1) = 2 ^ (L - 1) := by
    rw [← Nat.pow_add]
    have hexp : L - l + (l - 1) = L - 1 := by omega
    rw [hexp]
  have hpowL : 2 * 2 ^ (L - 1) = 2 ^ L := by
    rw [Nat.mul_comm, ← Nat.pow_succ]
    exact congrArg (2 ^ ·) (by omega)
  calc
    2 * 2 ^ (L - l) * (2 * (b * 2 ^ (l - 1)) * r)
        = 2 * (b * (2 * (2 ^ (L - l) * 2 ^ (l - 1)))) * r := by
            simp only [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]
    _ = 2 * (b * (2 * 2 ^ (L - 1))) * r := by rw [hpow]
    _ = 2 * (b * 2 ^ L) * r := by rw [hpowL]

/-- Theorem 7: Closed-Form O(N r log N) H-Matrix Total MACs. -/
theorem hmat_total_macs_closed_form (b L r : Nat) :
    hmatMACs b L r = (b * 2 ^ L) * (b + 2 * r * L) := by
  unfold hmatMACs nearFieldMACs fullFarMACs
  have h1 : L * (2 * (b * 2 ^ L) * r) = (b * 2 ^ L) * (2 * r * L) := by
    simp only [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]
  rw [h1, ← Nat.mul_add]

/-- Theorem 8: Strict Asymptotic FLOP Dominance Over Dense O(N^2) Attention.
    Whenever b + 2*r*L < N = b * 2^L (with b > 0), H-matrix MACs are strictly less than N^2. -/
theorem hmat_strict_flop_dominance (b L r : Nat) (hb : 0 < b)
    (hcross : b + 2 * r * L < b * 2 ^ L) :
    hmatMACs b L r < denseMACs (b * 2 ^ L) := by
  rw [hmat_total_macs_closed_form]
  unfold denseMACs
  have hNpos : 0 < b * 2 ^ L := Nat.mul_pos hb (Nat.pow_pos (by omega))
  exact Nat.mul_lt_mul_of_pos_left hcross hNpos

/-- Theorem 9: Crossover Failure Regime (Converse).
    When rank r is too large or sequence length N too small (b * 2^L <= b + 2*r*L),
    H-matrix attention is no faster than dense O(N^2) attention. -/
theorem hmat_crossover_failure_regime (b L r : Nat)
    (hviol : b * 2 ^ L ≤ b + 2 * r * L) :
    denseMACs (b * 2 ^ L) ≤ hmatMACs b L r := by
  rw [hmat_total_macs_closed_form]
  unfold denseMACs
  exact Nat.mul_le_mul_left (b * 2 ^ L) hviol

/-- Theorem 10: Causal H-Matrix Exact 2x Far-Field Work Reduction.
    Masking upper-right dyadic blocks cuts far-field rank-r work by exactly half. -/
theorem causal_hmat_exact_half_far_work (b L r : Nat) :
    2 * causalFarMACs b L r = fullFarMACs b L r := by
  unfold causalFarMACs fullFarMACs
  simp only [Nat.mul_left_comm, Nat.mul_comm]

/-- Theorem 11: H-Matrix Storage Dominance Over Dense N x N Attention Matrix. -/
theorem hmat_memory_storage_bound (b L r : Nat) (hb : 0 < b)
    (hcross : b + 2 * r * L < b * 2 ^ L) :
    hmatStorage b L r < (b * 2 ^ L) * (b * 2 ^ L) := by
  unfold hmatStorage
  have hrew : (b * 2 ^ L) * b + L * (2 * (b * 2 ^ L) * r) =
      (b * 2 ^ L) * (b + 2 * r * L) := by
    have h1 : L * (2 * (b * 2 ^ L) * r) = (b * 2 ^ L) * (2 * r * L) := by
      simp only [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]
    rw [h1, ← Nat.mul_add]
  rw [hrew]
  have hNpos : 0 < b * 2 ^ L := Nat.mul_pos hb (Nat.pow_pos (by omega))
  exact Nat.mul_lt_mul_of_pos_left hcross hNpos

/-- Theorem 12: 100% Global Receptive Field Guarantee.
    Every token pair (i, j) in the sequence belongs to a unique active H-matrix region
    (never dropped as in sliding-window local attention). -/
theorem global_receptive_field_all_pairs (b i j : Nat) :
    ∃ r : Region, inRegion b r i j ∧ ∀ r' : Region, inRegion b r' i j → r' = r := by
  refine ⟨cellOwner b i j, dyadic_cell_coverage b i j, ?_⟩
  intro r' hr'
  exact dyadic_cell_disjointness b i j r' (cellOwner b i j) hr' (dyadic_cell_coverage b i j)

/-- Theorem 13: Strictly Growing Asymptotic Advantage When Doubling Sequence Length.
    Once 2 * r < b * 2^L (with b > 0), doubling N = b * 2^L to 2N strictly widens
    the per-token FLOP savings margin (N - (b + 2*r*L)). -/
theorem asymptotic_speedup_grows_with_depth (b L r : Nat)
    (hstep : 2 * r < b * 2 ^ L) :
    (b * 2 ^ L) + (b + 2 * r * (L + 1)) < (b * 2 ^ (L + 1)) + (b + 2 * r * L) := by
  have hpow : b * 2 ^ (L + 1) = 2 * (b * 2 ^ L) := by
    rw [Nat.pow_succ, Nat.mul_comm (2 ^ L) 2, ← Nat.mul_assoc, Nat.mul_comm b 2, Nat.mul_assoc]
  have hmul : 2 * r * (L + 1) = 2 * r * L + 2 * r := Nat.mul_succ (2 * r) L
  omega

end HMatrixFMMAttn
