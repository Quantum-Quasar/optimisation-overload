/-!
# Formal Proofs: Gated Linear Attention Chunkwise Parallel Scan & Backward Recomputation
Pure Lean 4.36.0 core (`Init` only, zero Mathlib, zero custom axioms).
-/

namespace GLAChunkwiseBwd

/-- Number of chunks `M = N / C`. -/
def numChunks (N C : Nat) : Nat := N / C

/-- Token-level state materialization memory (D2): `N * d * d` elements per head. -/
def tokenStateMem (N d : Nat) : Nat := N * d * d

/-- Chunk-boundary checkpoint memory (Alg1): `(N / C) * d * d` elements per head. -/
def chunkCkptMem (N C d : Nat) : Nat := (N / C) * d * d

/-- Full quadratic attention FLOPs (scaled): `2 * N * N * d`. -/
def quadraticFlops (N d : Nat) : Nat := 2 * N * N * d

/-- Chunkwise intra-chunk FLOPs: `2 * N * C * d`. -/
def intraChunkFlops (N C d : Nat) : Nat := 2 * N * C * d

/-- Chunkwise inter-chunk state FLOPs: `4 * N * d * d`. -/
def interChunkFlops (N d : Nat) : Nat := 4 * N * d * d

/-- Theorem 1: Exact `C`-fold state checkpoint memory reduction when `N = M * C` and `C >= 1`. -/
theorem exact_C_fold_state_mem_reduction (M C d : Nat) (hC : 1 ≤ C) :
    C * chunkCkptMem (M * C) C d = tokenStateMem (M * C) d := by
  unfold chunkCkptMem tokenStateMem
  rw [Nat.mul_div_cancel M (Nat.lt_of_lt_of_le Nat.zero_lt_one hC)]
  calc C * (M * d * d)
      = (C * M) * d * d := by
          rw [Nat.mul_assoc C M d, Nat.mul_assoc C (M * d) d]
    _ = (M * C) * d * d := by rw [Nat.mul_comm C M]

/-- Theorem 2: Strict state-memory reduction whenever `C >= 2`, `M >= 1`, `d >= 1`. -/
theorem chunk_ckpt_strictly_less_than_token_mem (M C d : Nat)
    (hM : 1 ≤ M) (hC : 2 ≤ C) (hd : 1 ≤ d) :
    chunkCkptMem (M * C) C d < tokenStateMem (M * C) d := by
  have hEq := exact_C_fold_state_mem_reduction M C d (by omega)
  have hPos : 0 < chunkCkptMem (M * C) C d := by
    unfold chunkCkptMem
    rw [Nat.mul_div_cancel M (by omega)]
    exact Nat.mul_pos (Nat.mul_pos (by omega) (by omega)) (by omega)
  have h2 : 2 * chunkCkptMem (M * C) C d ≤ C * chunkCkptMem (M * C) C d :=
    Nat.mul_le_mul_right _ hC
  omega

/-- Theorem 3: Exact chunk sequence conservation `C * (N / C) + N % C = N`. -/
theorem chunk_partition_exact (N C : Nat) :
    C * numChunks N C + N % C = N := by
  unfold numChunks
  exact Nat.div_add_mod N C

/-- Theorem 4: Intra-chunk FLOPs strictly beat quadratic attention whenever `C < N`. -/
theorem intra_chunk_lt_quadratic (N C d : Nat)
    (hN : 1 ≤ N) (hd : 1 ≤ d) (hCN : C < N) :
    intraChunkFlops N C d < quadraticFlops N d := by
  unfold intraChunkFlops quadraticFlops
  have h2N : 0 < 2 * N := by omega
  have h1 : 2 * N * C < 2 * N * N := Nat.mul_lt_mul_of_pos_left hCN h2N
  exact Nat.mul_lt_mul_of_pos_right h1 (by omega)

/-- Theorem 5: Concrete 64K / C=64 intra-chunk FLOPs are `1024x` smaller than quadratic attention. -/
theorem intra_chunk_64k_1024x_less (d : Nat) :
    1024 * intraChunkFlops 65536 64 d = quadraticFlops 65536 d := by
  unfold intraChunkFlops quadraticFlops
  omega

/-- Theorem 6: Log-space non-negativity of negated cumulative decay (shifted prefix sums):
    if negated prefix sum `p_j <= p_i`, then `p_i - p_j` is exact and `p_j + (p_i - p_j) = p_i`. -/
theorem logspace_shifted_prefix_additivity (p_i p_j : Nat) (hle : p_j ≤ p_i) :
    p_j + (p_i - p_j) = p_i := by
  omega

/-- Theorem 7: Shifted decay difference telescopes across three positions `k <= j <= i`. -/
theorem logspace_decay_telescoping (p_i p_j p_k : Nat) (h1 : p_k ≤ p_j) (h2 : p_j ≤ p_i) :
    (p_i - p_j) + (p_j - p_k) = p_i - p_k := by
  omega

/-- Theorem 8: At `C = 2 * d`, intra-chunk FLOPs exactly equal inter-chunk FLOPs (`4 * N * d^2`). -/
theorem balanced_chunk_size_eq_2d (N d : Nat) :
    intraChunkFlops N (2 * d) d = interChunkFlops N d := by
  unfold intraChunkFlops interChunkFlops
  calc 2 * N * (2 * d) * d
      = ((2 * N) * 2) * d * d := by rw [Nat.mul_assoc (2 * N) 2 d]
    _ = (2 * (2 * N)) * d * d := by rw [Nat.mul_comm (2 * N) 2]
    _ = (4 * N) * d * d := by rw [← Nat.mul_assoc 2 2 N]

/-- Theorem 9: Total chunkwise FLOPs (`intra + inter`) beat quadratic FLOPs whenever `C + 2 * d < N`. -/
theorem total_chunkwise_lt_quadratic (N C d : Nat)
    (hN : 1 ≤ N) (hd : 1 ≤ d) (hCond : C + 2 * d < N) :
    intraChunkFlops N C d + interChunkFlops N d < quadraticFlops N d := by
  unfold intraChunkFlops interChunkFlops quadraticFlops
  have hsum : 2 * N * C * d + 4 * N * d * d = 2 * N * (C + 2 * d) * d := by
    have h4 : 4 * N * d * d = 2 * N * (2 * d) * d := by
      calc 4 * N * d * d = (2 * 2) * N * d * d := rfl
        _ = 2 * (2 * N) * d * d := by rw [Nat.mul_assoc 2 2 N]
        _ = 2 * (N * 2) * d * d := by rw [Nat.mul_comm 2 N]
        _ = (2 * N) * 2 * d * d := by rw [Nat.mul_assoc 2 N 2]
        _ = (2 * N) * (2 * d) * d := by rw [Nat.mul_assoc (2 * N) 2 d]
    rw [h4, ← Nat.add_mul, ← Nat.mul_add]
  rw [hsum]
  have h2N : 0 < 2 * N := by omega
  have h1 : 2 * N * (C + 2 * d) < 2 * N * N := Nat.mul_lt_mul_of_pos_left hCond h2N
  exact Nat.mul_lt_mul_of_pos_right h1 (by omega)

/-- Theorem 10: Concrete 128K (`d = 128, C = 64`) checkpoint reduction is exact `64x` (`2048` vs `131072` states). -/
theorem concrete_128k_c64_ckpt_64x :
    64 * numChunks 131072 64 = 131072 ∧ numChunks 131072 64 = 2048 := by
  unfold numChunks
  omega

end GLAChunkwiseBwd
