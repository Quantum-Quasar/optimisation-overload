/-
Machine-checked Lean 4 core (`Init`) proofs for `frontier-opt-r2-oss-mamba2-ssd-duality` (Phase 2 Round 2).
Extracted from `state-spaces/mamba` (`mamba_ssm/modules/ssd_minimal.py`).
Pure Lean 4 Init only (no external libraries, no admitted goals, no custom axioms).

Formalizes:
1. Chunk decay multiplicativity (`chunk_decay_multiplicative`)
2. Affine state decomposition (`recurrence_affine_decomposition`)
3. Exact algebraic State Space Duality between sequential scalar-decay recurrence and
   lower-triangular 1-semiseparable matrix-vector product (`ssd_algebraic_duality_exact`)
4. Chunkwise state-passing decomposition exactness (`chunkwise_state_passing_exact`)
5. Chunk output decomposition `Y = Y_off + Y_diag` (`chunk_output_linearity_exact`)
6. Complete forget-gate reset exactness (`zero_decay_resets_history`)
7. Chunkwise SSD FLOP dominance `O(T * (Q + 2N))` vs naive `O(T^2)` (`ssd_flop_dominance_over_quadratic`)
8. Arithmetic intensity Tensor-Core dominance of chunk size `Q >= 2` (`ssd_arithmetic_intensity_dominance`)
9. Oversized (`Q >= T`) and degenerate (`Q = 1`) chunk graveyard bounds (`chunk_size_extremes_graveyard`)
-/

namespace Mamba2SSDDuality

/-- Sequential scalar-decay SSM recurrence `h_t = a_t * h_{t-1} + u_t` over a list
of `(a_t, u_t)` pairs (where `u_t = B_t * x_t`). -/
def recState : List (Int × Int) → Int → Int
  | [], h => h
  | (a, u) :: rest, h => recState rest (a * h + u)

/-- Cumulative scalar decay product `∏ a_k` across a chunk. -/
def chunkDecay : List (Int × Int) → Int
  | [] => 1
  | (a, _) :: rest => chunkDecay rest * a

/-- Lower-triangular 1-semiseparable matrix-vector row product `∑_j (∏_{k>j} a_k) * u_j`. -/
def semisepDot : List (Int × Int) → Int
  | [] => 0
  | (_, u) :: rest => chunkDecay rest * u + semisepDot rest

/-- Theorem 1: Cumulative chunk decay is multiplicative across concatenated chunks
(`decay_chunk` in Step 3 of `ssd_minimal.py`). -/
theorem chunk_decay_multiplicative (c1 c2 : List (Int × Int)) :
    chunkDecay (c1 ++ c2) = chunkDecay c2 * chunkDecay c1 := by
  induction c1 with
  | nil => simp [chunkDecay]
  | cons hd tl ih =>
    cases hd with
    | mk a u =>
      simp only [List.cons_append, chunkDecay, ih]
      exact Int.mul_assoc (chunkDecay c2) (chunkDecay tl) a

/-- Theorem 2: Exact affine decomposition of sequential scalar-decay recurrence.
For any chunk `steps` and initial state `h0`, the final state separates exactly into
carried initial state `chunkDecay steps * h0` plus zero-initialized intra-chunk state
`recState steps 0`. -/
theorem recurrence_affine_decomposition (steps : List (Int × Int)) (h0 : Int) :
    recState steps h0 = chunkDecay steps * h0 + recState steps 0 := by
  induction steps generalizing h0 with
  | nil => simp [recState, chunkDecay]
  | cons hd tl ih =>
    cases hd with
    | mk a u =>
      simp only [recState, chunkDecay]
      rw [Int.mul_zero, Int.zero_add, ih (a * h0 + u), ih u]
      have h1 : chunkDecay tl * (a * h0 + u) =
          chunkDecay tl * (a * h0) + chunkDecay tl * u :=
        Int.mul_add (chunkDecay tl) (a * h0) u
      have h2 : chunkDecay tl * (a * h0) = chunkDecay tl * a * h0 :=
        (Int.mul_assoc (chunkDecay tl) a h0).symm
      rw [h1, h2]
      omega

/-- Theorem 3: Exact State Space Duality (SSD) between sequential recurrence and
lower-triangular 1-semiseparable matrix-vector product (`M = L ∘ (C B^T)`). -/
theorem ssd_algebraic_duality_exact (steps : List (Int × Int)) :
    recState steps 0 = semisepDot steps := by
  induction steps with
  | nil => rfl
  | cons hd tl ih =>
    cases hd with
    | mk a u =>
      simp only [recState, semisepDot]
      rw [Int.mul_zero, Int.zero_add, recurrence_affine_decomposition tl u, ih]

/-- Theorem 4: Exact chunkwise state-passing decomposition (`c1 ++ c2`).
Running the recurrence over `c1 ++ c2` from `h0` equals passing the boundary state
`recState c1 h0` through `chunkDecay c2` (inter-chunk) plus the independent zero-state
intra-chunk recurrence `recState c2 0` (intra-chunk). -/
theorem chunkwise_state_passing_exact (c1 c2 : List (Int × Int)) (h0 : Int) :
    recState (c1 ++ c2) h0 = chunkDecay c2 * recState c1 h0 + recState c2 0 := by
  have hcat : recState (c1 ++ c2) h0 = recState c2 (recState c1 h0) := by
    induction c1 generalizing h0 with
    | nil => rfl
    | cons hd tl ih =>
      cases hd with
      | mk a u => exact ih (a * h0 + u)
  rw [hcat]
  exact recurrence_affine_decomposition c2 (recState c1 h0)

/-- Theorem 5: Chunk output linearity (`Y_chunk = Y_off + Y_diag`, Steps 4 + 1 of SSD).
Projecting the chunkwise state with readout vector `c_out` separates identically into
inter-chunk off-diagonal output plus intra-chunk diagonal output. -/
theorem chunk_output_linearity_exact (c_out : Int) (c1 c2 : List (Int × Int)) (h0 : Int) :
    c_out * recState (c1 ++ c2) h0 =
    c_out * (chunkDecay c2 * recState c1 h0) + c_out * recState c2 0 := by
  rw [chunkwise_state_passing_exact c1 c2 h0]
  exact Int.mul_add c_out (chunkDecay c2 * recState c1 h0) (recState c2 0)

/-- Theorem 6: Complete forget-gate reset exactness (`a_t = 0`).
When a step has scalar decay `0`, all prior state history is cleanly zeroed and the
recurrence outputs `u` identically. -/
theorem zero_decay_resets_history (steps : List (Int × Int)) (h0 u : Int) :
    recState (steps ++ [(0, u)]) h0 = u := by
  rw [chunkwise_state_passing_exact steps [(0, u)] h0]
  simp [chunkDecay, recState]

/-- Theorem 7: Chunkwise SSD FLOP complexity dominance `O(T * (Q + 2N))` vs naive `O(T^2)`.
Whenever sequence length `T ≥ 1` exceeds `Q + 2 * N`, chunkwise SSD performs strictly
fewer FLOPs than materializing the full `T × T` semiseparable matrix. -/
theorem ssd_flop_dominance_over_quadratic
    (T Q N : Nat) (hT : T ≥ 1) (hlong : Q + 2 * N < T) :
    T * (Q + 2 * N) < T * T := by
  exact Nat.mul_lt_mul_of_pos_left hlong (by omega)

/-- Theorem 8: Tensor-Core arithmetic intensity dominance of chunked GEMMs (`Q ≥ 2`).
Blocking `Q ≥ 2` tokens into Tensor-Core GEMMs multiplies arithmetic intensity
(FLOPs per loaded state byte) strictly above the sequential `Q = 1` recurrence. -/
theorem ssd_arithmetic_intensity_dominance
    (Q ops : Nat) (hQ : Q ≥ 2) (hops : ops ≥ 1) :
    ops < Q * ops ∧ 2 * ops ≤ Q * ops := by
  have h2 : 2 * ops ≤ Q * ops := Nat.mul_le_mul_right ops hQ
  constructor <;> omega

/-- Theorem 9: Graveyard bounds on extreme chunk sizes (`Q ≥ T` and `Q = 1`).
1. Oversized chunk `Q ≥ T`: intra-chunk quadratic cost `T * Q` is at least `T * T`
   (losing all asymptotic savings over naive `O(T^2)`).
2. Degenerate chunk `Q = 1`: number of inter-chunk sequential steps `T / 1` equals `T`
   (collapsing back to sequential memory-bound recurrence). -/
theorem chunk_size_extremes_graveyard (T Q : Nat) :
    (Q ≥ T → T * Q ≥ T * T) ∧ (T / 1 = T) := by
  constructor
  · intro hge
    exact Nat.mul_le_mul_left T hge
  · exact Nat.div_one T

end Mamba2SSDDuality
