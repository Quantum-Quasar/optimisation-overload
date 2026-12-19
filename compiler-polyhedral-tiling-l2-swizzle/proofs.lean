/-
Pure Lean 4 (Init-only) formal proofs for L2Swizzle-TileOpt
(L2-Cache Persistent CTA Swizzling & Polyhedral Loop Tiling).
ZERO `import Mathlib`, ZERO `sorry`, ZERO custom `axiom`s.
-/

namespace L2SwizzleTileOpt

/-- Theorem 1: Square-tile perimeter minimization (AM-GM in Nat).
    For any 2D tile `(bm, bn)`, `4 * (bm * bn) <= (bm + bn) * (bm + bn)`.
    At fixed tile area `A = bm * bn`, the perimeter `2 * (bm + bn)` (and hence
    memory traffic per tile) is minimized when `bm = bn`. -/
theorem square_tile_perimeter_minimizer (bm bn : Nat) :
    4 * (bm * bn) ≤ (bm + bn) * (bm + bn) := by
  have hsq : ∀ x y : Nat, 2 * (x * y) ≤ x * x + y * y := by
    intro x y
    by_cases h : x ≤ y
    · have h1 : (y - x) * (y - x) ≥ 0 := Nat.zero_le _
      have h2 : y = x + (y - x) := (Nat.add_sub_of_le h).symm
      rcases Nat.exists_eq_add_of_le h with ⟨d, rfl⟩
      have hexp : (x + d) * (x + d) = x * x + 2 * (x * d) + d * d := by
        calc (x + d) * (x + d)
            = x * x + x * d + (d * x + d * d) := by
              rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]
          _ = x * x + 2 * (x * d) + d * d := by
              have hc : d * x = x * d := Nat.mul_comm d x
              omega
      have hmul : 2 * (x * (x + d)) = 2 * (x * x) + 2 * (x * d) := by
        rw [Nat.mul_add, Nat.mul_add]
      omega
    · have hlt : y ≤ x := Nat.le_of_not_ge h
      rcases Nat.exists_eq_add_of_le hlt with ⟨d, rfl⟩
      have hexp : (y + d) * (y + d) = y * y + 2 * (y * d) + d * d := by
        calc (y + d) * (y + d)
            = y * y + y * d + (d * y + d * d) := by
              rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]
          _ = y * y + 2 * (y * d) + d * d := by
              have hc : d * y = y * d := Nat.mul_comm d y
              omega
      have hmul : 2 * ((y + d) * y) = 2 * (y * y) + 2 * (y * d) := by
        rw [Nat.add_mul, Nat.mul_add, Nat.mul_comm d y]
      omega
  have hbase := hsq bm bn
  have hexp : (bm + bn) * (bm + bn) = bm * bm + 2 * (bm * bn) + bn * bn := by
    calc (bm + bn) * (bm + bn)
        = bm * bm + bm * bn + (bn * bm + bn * bn) := by
          rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]
      _ = bm * bm + 2 * (bm * bn) + bn * bn := by
          have hc : bn * bm = bm * bn := Nat.mul_comm bn bm
          omega
  omega

/-- Theorem 2: Strict perimeter penalty for non-square tiles (`bm ≠ bn`).
    Any rectangular tile with `bm ≠ bn` incurs strictly larger squared perimeter
    than `4 * area`, proving strictly higher operand traffic per MAC than a square tile. -/
theorem strict_perimeter_penalty_nonsquare (bm bn : Nat) (hne : bm ≠ bn) :
    4 * (bm * bn) < (bm + bn) * (bm + bn) := by
  have hexp : (bm + bn) * (bm + bn) = bm * bm + 2 * (bm * bn) + bn * bn := by
    calc (bm + bn) * (bm + bn)
        = bm * bm + bm * bn + (bn * bm + bn * bn) := by
          rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]
      _ = bm * bm + 2 * (bm * bn) + bn * bn := by
          have hc : bn * bm = bm * bn := Nat.mul_comm bn bm
          omega
  have hsq_add : ∀ a b : Nat, (a + b) * (a + b) = a * a + 2 * (a * b) + b * b := by
    intro a b
    calc (a + b) * (a + b)
        = a * (a + b) + b * (a + b) := Nat.add_mul a b (a + b)
      _ = (a * a + a * b) + (b * a + b * b) := by rw [Nat.mul_add, Nat.mul_add]
      _ = a * a + 2 * (a * b) + b * b := by
          have hc : b * a = a * b := Nat.mul_comm b a
          omega
  by_cases h : bm < bn
  · rcases Nat.exists_eq_add_of_lt h with ⟨d, rfl⟩
    have ha : bm + d + 1 = bm + (d + 1) := by omega
    have hbn := hsq_add bm (d + 1)
    have hmul : bm * (bm + (d + 1)) = bm * bm + bm * (d + 1) := Nat.mul_add bm bm (d + 1)
    have hpos : 0 < (d + 1) * (d + 1) := Nat.mul_pos (Nat.succ_pos d) (Nat.succ_pos d)
    rw [ha] at hexp ⊢
    omega
  · have hlt : bn < bm := by omega
    rcases Nat.exists_eq_add_of_lt hlt with ⟨d, rfl⟩
    have ha : bn + d + 1 = bn + (d + 1) := by omega
    have hbm := hsq_add bn (d + 1)
    have hmul : (bn + (d + 1)) * bn = bn * bn + bn * (d + 1) := by
      rw [Nat.add_mul, Nat.mul_comm (d + 1) bn]
    have hpos : 0 < (d + 1) * (d + 1) := Nat.mul_pos (Nat.succ_pos d) (Nat.succ_pos d)
    rw [ha] at hexp ⊢
    omega

/-- Theorem 3: Arithmetic intensity lower bound for BF16 tiled GEMM.
    For tile `(bm, bn, bk)` with `bm >= s` and `bn >= s`:
      FLOPs = `2 * bm * bn * bk`
      Bytes = `2 * bk * (bm + bn)` (BF16 = 2 bytes/elem)
    We prove `2 * FLOPs >= s * Bytes`, i.e., Arithmetic Intensity `>= s / 2` FLOPs/byte. -/
theorem arithmetic_intensity_lower_bound
    (bm bn bk s : Nat)
    (hm : s ≤ bm)
    (hn : s ≤ bn) :
    s * (2 * bk * (bm + bn)) ≤ 2 * (2 * bm * bn * bk) := by
  have h1 : s * bn ≤ bm * bn := Nat.mul_le_mul_right bn hm
  have h2 : s * bm ≤ bm * bn := by
    have h2' : bm * s ≤ bm * bn := Nat.mul_le_mul_left bm hn
    rw [Nat.mul_comm s bm]
    exact h2'
  have hcore : s * (bm + bn) ≤ 2 * (bm * bn) := by
    rw [Nat.mul_add]
    omega
  have hscale := Nat.mul_le_mul_left (2 * bk) hcore
  have hlhs : 2 * bk * (s * (bm + bn)) = s * (2 * bk * (bm + bn)) := by
    rw [← Nat.mul_assoc, Nat.mul_comm (2 * bk) s, Nat.mul_assoc]
  have hrhs : 2 * bk * (2 * (bm * bn)) = 2 * (2 * bm * bn * bk) := by
    calc 2 * bk * (2 * (bm * bn))
        = 2 * (bk * (2 * (bm * bn))) := by rw [Nat.mul_assoc]
      _ = 2 * ((2 * (bm * bn)) * bk) := by rw [Nat.mul_comm bk (2 * (bm * bn))]
      _ = 2 * (2 * bm * bn * bk) := by rw [← Nat.mul_assoc 2 bm bn]
  rw [hlhs, hrhs] at hscale
  exact hscale

/-- Theorem 4: L2 working-set capacity reduction via 2D CTA group reuse.
    A swizzled wave of `G` tile-rows x `C` tile-cols shares A across `C` cols and B across `G` rows.
    Distinct operand footprint `G * bm + C * bn` is strictly <= unshared `G * C * (bm + bn)`. -/
theorem l2_working_set_reuse_bound
    (g c bm bn : Nat)
    (hg : 1 ≤ g)
    (hc : 1 ≤ c) :
    g * bm + c * bn ≤ g * c * (bm + bn) := by
  have h1 : g * bm ≤ (g * c) * bm := by
    have hgc : g ≤ g * c := Nat.le_mul_of_pos_right g hc
    exact Nat.mul_le_mul_right bm hgc
  have h2 : c * bn ≤ (g * c) * bn := by
    have hgc : c ≤ g * c := Nat.le_mul_of_pos_left c hg
    exact Nat.mul_le_mul_right bn hgc
  rw [Nat.mul_add]
  omega

/-- Theorem 5: Concrete H100 50 MiB L2 working-set capacity constraint.
    For `BM=128, BN=256, K=8192, BF16 (2 B/elem)`:
    - Swizzle group `G=8` rows + `C=8` cols = `50,331,648` bytes <= `52,428,800` bytes (50 MiB L2).
    - Oversized group `G=16` rows + `C=16` cols = `100,663,296` bytes > `52,428,800` bytes (overflows L2). -/
theorem h100_l2_50mib_capacity_threshold :
    (8 * 128 * 8192 * 2 + 8 * 256 * 8192 * 2 ≤ 50 * 1024 * 1024) ∧
    (50 * 1024 * 1024 < 16 * 128 * 8192 * 2 + 16 * 256 * 8192 * 2) := by
  decide

/-- Theorem 6: Swizzled DRAM traffic is <= Row-Major DRAM traffic (and strictly < when G >= 2).
    With `GM = q * G` tile rows and `GN` tile columns:
    - Row-major (`G=1`, B evicted each row): `GM * sA + (q * G) * GN * sB`.
    - Swizzled group `G` (B reused `G` times in L2): `GM * sA + q * GN * sB`. -/
theorem swizzled_dram_traffic_le_row_major
    (q g gm gn sA sB : Nat)
    (hg : 1 ≤ g) :
    gm * sA + q * gn * sB ≤ gm * sA + (q * g) * gn * sB := by
  have hq : q ≤ q * g := Nat.le_mul_of_pos_right q hg
  have h1 : q * gn ≤ (q * g) * gn := Nat.mul_le_mul_right gn hq
  have h2 : q * gn * sB ≤ (q * g) * gn * sB := Nat.mul_le_mul_right sB h1
  omega

/-- Theorem 7: Strict DRAM traffic dominance of swizzling (`G >= 2`) over row-major rasterization. -/
theorem swizzled_dram_traffic_strict_lt_row_major
    (q g gm gn sA sB : Nat)
    (hg : 2 ≤ g)
    (hq : 0 < q)
    (hgn : 0 < gn)
    (hsB : 0 < sB) :
    gm * sA + q * gn * sB < gm * sA + (q * g) * gn * sB := by
  have hq_lt : q < q * g := by
    have h1 : q * 1 < q * g := Nat.mul_lt_mul_of_pos_left (by omega) hq
    omega
  have h1 : q * gn < (q * g) * gn := Nat.mul_lt_mul_of_pos_right hq_lt hgn
  have h2 : q * gn * sB < (q * g) * gn * sB := Nat.mul_lt_mul_of_pos_right h1 hsB
  omega

/-- Theorem 8: Exact `G`-fold B-matrix DRAM re-fetch reduction under swizzle factor `G`. -/
theorem swizzle_exact_g_fold_b_reduction (q g gn sB : Nat) :
    (q * g) * gn * sB = g * (q * gn * sB) := by
  calc (q * g) * gn * sB
      = (g * q) * gn * sB := by rw [Nat.mul_comm q g]
    _ = g * (q * gn) * sB := by rw [Nat.mul_assoc g q gn]
    _ = g * (q * gn * sB) := by rw [Nat.mul_assoc g (q * gn) sB]

/-- Theorem 9: Oversized swizzle group thrashing penalty.
    When `G` overflows L2 so A-row strips are evicted on every column step (`GN >= 2`),
    oversized swizzle DRAM traffic `gm * gn * sA + q * gn * sB` strictly exceeds
    L2-fitting swizzled traffic `gm * sA + q * gn * sB`. -/
theorem oversized_swizzle_thrashing_penalty
    (gm gn q sA sB : Nat)
    (hgm : 0 < gm)
    (hgn : 2 ≤ gn)
    (hsA : 0 < sA) :
    gm * sA + q * gn * sB < gm * gn * sA + q * gn * sB := by
  have h1 : gm < gm * gn := by
    have h' : gm * 1 < gm * gn := Nat.mul_lt_mul_of_pos_left (by omega) hgm
    omega
  have h2 : gm * sA < gm * gn * sA := Nat.mul_lt_mul_of_pos_right h1 hsA
  omega

/-- Theorem 10: Polyhedral loop-tiling MAC conservation.
    Tiling an `(gm * bm) x (gn * bn) x (gk * bk)` GEMM preserves exact total MAC count. -/
theorem polyhedral_mac_conservation (gm gn gk bm bn bk : Nat) :
    (gm * gn * gk) * (bm * bn * bk) = (gm * bm) * (gn * bn) * (gk * bk) := by
  have h1 : gm * gn * gk * (bm * bn * bk) = (gm * bm) * (gn * bn) * (gk * bk) := by
    calc gm * gn * gk * (bm * bn * bk)
        = (gm * gn) * (gk * ((bm * bn) * bk)) := by rw [Nat.mul_assoc]
      _ = (gm * gn) * ((bm * bn) * (gk * bk)) := by
          rw [← Nat.mul_assoc gk (bm * bn) bk, Nat.mul_comm gk (bm * bn), Nat.mul_assoc (bm * bn) gk bk]
      _ = ((gm * gn) * (bm * bn)) * (gk * bk) := by rw [← Nat.mul_assoc]
      _ = ((gm * bm) * (gn * bn)) * (gk * bk) := by
          have hpair : (gm * gn) * (bm * bn) = (gm * bm) * (gn * bn) := by
            calc (gm * gn) * (bm * bn)
                = gm * (gn * (bm * bn)) := by rw [Nat.mul_assoc]
              _ = gm * (bm * (gn * bn)) := by
                  rw [← Nat.mul_assoc gn bm bn, Nat.mul_comm gn bm, Nat.mul_assoc bm gn bn]
              _ = (gm * bm) * (gn * bn) := by rw [← Nat.mul_assoc]
          rw [hpair]
  exact h1

end L2SwizzleTileOpt
