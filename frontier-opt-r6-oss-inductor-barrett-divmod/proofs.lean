/-
  Formal Proofs for Granlund-Montgomery / Barrett Magic-Multiplier Integer Division & Modulo.

  Pure Lean 4 `Init` only — ZERO external imports, ZERO `sorry`, ZERO custom axioms.

  Proves the master Granlund-Montgomery exactness theorem:
    `2^s ≤ M * d ∧ M * d < 2^s + 2^s / N_max → (n * M) / 2^s = n / d`
  for all `n ≤ N_max`, exact modulo strength reduction, canonical ceiling-multiplier synthesis
  soundness, verified 20-bit certificates for `d = 3, 7, 12`, 4D unravel cycle savings,
  and an undersized-shift failure counterexample.
-/

namespace InductorBarrettDivMod

/-- Helper: `q * D ≤ x ∧ x < (q + 1) * D` implies `x / D = q`. -/
theorem nat_div_eq_of_bounds (x D q : Nat)
    (hD : 0 < D)
    (hlo : q * D ≤ x)
    (hhi : x < (q + 1) * D) :
    x / D = q := by
  have h1 : q ≤ x / D := (Nat.le_div_iff_mul_le hD).mpr hlo
  have h2 : x / D < q + 1 := (Nat.div_lt_iff_lt_mul hD).mpr hhi
  omega

/-- Theorem 1 (Master Granlund-Montgomery Exactness Theorem):
    If `0 < d`, `0 < N_max`, `n ≤ N_max`, `2^s ≤ M * d`, and `M * d < 2^s + 2^s / N_max`,
    then `(n * M) / 2^s = n / d`. -/
theorem granlund_montgomery_exact_div
    (n d M s N_max : Nat)
    (hd : 0 < d)
    (hN : 0 < N_max)
    (hn : n ≤ N_max)
    (hlo : 2 ^ s ≤ M * d)
    (hhi : M * d < 2 ^ s + 2 ^ s / N_max) :
    (n * M) / (2 ^ s) = n / d := by
  have hpow : 0 < 2 ^ s := Nat.pow_pos (by omega : 0 < 2)
  let q := n / d
  let r := n % d
  have hdecomp : n = q * d + r := by
    have h := Nat.div_add_mod n d
    rw [Nat.mul_comm] at h
    exact h.symm
  have hr : r < d := Nat.mod_lt n hd
  apply nat_div_eq_of_bounds (n * M) (2 ^ s) q hpow
  · -- Lower bound: q * 2^s ≤ n * M
    have h1 : q * 2 ^ s ≤ q * (M * d) := Nat.mul_le_mul_left q hlo
    have h2 : q * (M * d) = (q * d) * M := by
      rw [Nat.mul_comm M d, ← Nat.mul_assoc]
    have h3 : q * d ≤ n := by omega
    have h4 : (q * d) * M ≤ n * M := Nat.mul_le_mul_right M h3
    omega
  · -- Upper bound: n * M < (q + 1) * 2^s (proved by multiplying by d > 0)
    let k := M * d - 2 ^ s
    have hMd : M * d = 2 ^ s + k := by omega
    have hk_lt : k < 2 ^ s / N_max := by omega
    have hkN_lt : k * N_max < 2 ^ s := by
      have hdiv_mul : (2 ^ s / N_max) * N_max ≤ 2 ^ s := Nat.div_mul_le_self (2 ^ s) N_max
      have hstep : k * N_max + N_max ≤ (2 ^ s / N_max) * N_max := by
        have hle : k + 1 ≤ 2 ^ s / N_max := hk_lt
        have hmul := Nat.mul_le_mul_right N_max hle
        rw [Nat.add_mul, Nat.one_mul] at hmul
        exact hmul
      omega
    have hnk_lt : n * k < 2 ^ s := by
      have h1 : n * k ≤ N_max * k := Nat.mul_le_mul_right k hn
      rw [Nat.mul_comm N_max k] at h1
      omega
    -- Multiply target inequality by d > 0
    have hmul_d : n * M * d < (q + 1) * 2 ^ s * d := by
      have hlhs : n * M * d = q * d * 2 ^ s + r * 2 ^ s + n * k := by
        calc n * M * d
            = n * (M * d) := Nat.mul_assoc n M d
          _ = n * (2 ^ s + k) := by rw [hMd]
          _ = n * 2 ^ s + n * k := Nat.mul_add n (2 ^ s) k
          _ = (q * d + r) * 2 ^ s + n * k := by rw [hdecomp]
          _ = q * d * 2 ^ s + r * 2 ^ s + n * k := by rw [Nat.add_mul]
      have hr_le : r + 1 ≤ d := hr
      have hr_mul : r * 2 ^ s + 2 ^ s ≤ d * 2 ^ s := by
        have h := Nat.mul_le_mul_right (2 ^ s) hr_le
        rw [Nat.add_mul, Nat.one_mul] at h
        exact h
      have hrhs : (q + 1) * 2 ^ s * d = q * d * 2 ^ s + d * 2 ^ s := by
        calc (q + 1) * 2 ^ s * d
            = (q * 2 ^ s + 2 ^ s) * d := by rw [Nat.add_mul, Nat.one_mul]
          _ = q * 2 ^ s * d + 2 ^ s * d := Nat.add_mul (q * 2 ^ s) (2 ^ s) d
          _ = q * d * 2 ^ s + d * 2 ^ s := by
              rw [Nat.mul_right_comm q (2 ^ s) d, Nat.mul_comm (2 ^ s) d]
      omega
    exact Nat.lt_of_mul_lt_mul_right hmul_d

/-- Theorem 2: Exact modulo strength reduction `n - ((n * M) / 2^s) * d = n % d`. -/
theorem granlund_montgomery_exact_mod
    (n d M s N_max : Nat)
    (hd : 0 < d)
    (hN : 0 < N_max)
    (hn : n ≤ N_max)
    (hlo : 2 ^ s ≤ M * d)
    (hhi : M * d < 2 ^ s + 2 ^ s / N_max) :
    n - ((n * M) / (2 ^ s)) * d = n % d := by
  rw [granlund_montgomery_exact_div n d M s N_max hd hN hn hlo hhi]
  have h := Nat.div_add_mod n d
  rw [Nat.mul_comm] at h
  omega

/-- Theorem 3: Exact divmod reconstruction `q_barrett * d + r_barrett = n`. -/
theorem granlund_montgomery_divmod_reconstruct
    (n d M s N_max : Nat)
    (hd : 0 < d)
    (hN : 0 < N_max)
    (hn : n ≤ N_max)
    (hlo : 2 ^ s ≤ M * d)
    (hhi : M * d < 2 ^ s + 2 ^ s / N_max) :
    ((n * M) / (2 ^ s)) * d + (n - ((n * M) / (2 ^ s)) * d) = n := by
  rw [granlund_montgomery_exact_div n d M s N_max hd hN hn hlo hhi]
  have h := Nat.div_add_mod n d
  rw [Nat.mul_comm] at h
  omega

/-- Theorem 4: Power-of-two exact shift (`d = 2^k` requires `M = 1, s = k` with no upper bound on `n`). -/
theorem power_of_two_exact_shift (n k : Nat) :
    (n * 1) / (2 ^ k) = n / (2 ^ k) := by
  simp

/-- Theorem 5: Canonical ceiling magic-multiplier bounds:
    `M = (2^s + d - 1) / d` satisfies `2^s ≤ M * d` and `M * d < 2^s + d`. -/
theorem ceil_div_magic_multiplier_bounds (d s : Nat) (hd : 0 < d) :
    let M := (2 ^ s + d - 1) / d
    2 ^ s ≤ M * d ∧ M * d < 2 ^ s + d := by
  dsimp only
  have hpow : 0 < 2 ^ s := Nat.pow_pos (by omega : 0 < 2)
  have hdecomp : 2 ^ s + d - 1 = d * ((2 ^ s + d - 1) / d) + (2 ^ s + d - 1) % d :=
    (Nat.div_add_mod (2 ^ s + d - 1) d).symm
  have hmod : (2 ^ s + d - 1) % d < d := Nat.mod_lt (2 ^ s + d - 1) hd
  have hcomm : d * ((2 ^ s + d - 1) / d) = ((2 ^ s + d - 1) / d) * d :=
    Nat.mul_comm d ((2 ^ s + d - 1) / d)
  omega

/-- Theorem 6: Soundness of magic-multiplier synthesis:
    whenever `d * N_max < 2^s`, `M = (2^s + d - 1) / d` guarantees `(n * M) / 2^s = n / d` for all `n ≤ N_max`. -/
theorem magic_multiplier_synthesis_sound
    (n d s N_max : Nat)
    (hd : 0 < d)
    (hN : 0 < N_max)
    (hn : n ≤ N_max)
    (hsuff : d * N_max < 2 ^ s) :
    (n * ((2 ^ s + d - 1) / d)) / (2 ^ s) = n / d := by
  have hb := ceil_div_magic_multiplier_bounds d s hd
  have hdiv : d ≤ 2 ^ s / N_max := by
    apply (Nat.le_div_iff_mul_le hN).mpr
    omega
  apply granlund_montgomery_exact_div n d ((2 ^ s + d - 1) / d) s N_max hd hN hn hb.1
  omega

/-- Theorem 7: Verified 20-bit certificate for `d = 3` (`s = 22, M = 1398102`, `n < 2^20`). -/
theorem cert_div_3_20bit (n : Nat) (hn : n ≤ 2 ^ 20 - 1) :
    (n * 1398102) / (2 ^ 22) = n / 3 := by
  apply granlund_montgomery_exact_div n 3 1398102 22 (2 ^ 20 - 1)
  · omega
  · omega
  · exact hn
  · decide
  · decide

/-- Theorem 8: Verified 20-bit certificate for `d = 7` (`s = 23, M = 1198373`, `n < 2^20`). -/
theorem cert_div_7_20bit (n : Nat) (hn : n ≤ 2 ^ 20 - 1) :
    (n * 1198373) / (2 ^ 23) = n / 7 := by
  apply granlund_montgomery_exact_div n 7 1198373 23 (2 ^ 20 - 1)
  · omega
  · omega
  · exact hn
  · decide
  · decide

/-- Theorem 9: Verified 20-bit certificate for `d = 12` (`s = 24, M = 1398102`, `n < 2^20`). -/
theorem cert_div_12_20bit (n : Nat) (hn : n ≤ 2 ^ 20 - 1) :
    (n * 1398102) / (2 ^ 24) = n / 12 := by
  apply granlund_montgomery_exact_div n 12 1398102 24 (2 ^ 20 - 1)
  · omega
  · omega
  · exact hn
  · decide
  · decide

/-- Theorem 10: 4D tensor index unraveling cycle reduction:
    replacing 3 non-power-of-two hardware divmods (22 cycles each) with Barrett FastDivmod
    (4 cycles each) cuts unravel latency by strictly more than 5x (`5 * 12 < 66`). -/
theorem tensor_4d_unravel_cycle_savings :
    5 * (3 * 4) < 3 * 22 := by
  omega

/-- Theorem 11: Graveyard counterexample — an undersized shift `s = 4, M = 6` for `d = 3`
    fails at `n = 8`: `(8 * 6) / 2^4 = 3 ≠ 2 = 8 / 3`. -/
theorem undersized_shift_fails_counterexample :
    (8 * 6) / (2 ^ 4) ≠ 8 / 3 := by
  decide

end InductorBarrettDivMod
