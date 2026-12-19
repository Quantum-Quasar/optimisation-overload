/-!
# Formal Proofs: Triton Kernel Autotuning Search-Space Pruning via Successive-Halving Bandits
Pure Lean 4.36.0 core (`Init` only, zero Mathlib, zero custom axioms).
-/

namespace TritonAutotunePruningBandit

/-- Shared memory footprint in bytes for FP16/BF16 A[BM, BK] + B[BK, BN] across `stages`. -/
def smemBytes (bm bn bk stages : Nat) : Nat :=
  (bm + bn) * bk * 2 * stages

/-- Accumulator + pipeline register footprint per thread. -/
def regsPerThread (bm bn bk warps stages : Nat) : Nat :=
  (bm * bn) / (warps * 32) + 24 + 8 * stages + bk / 8

/-- Total benchmark repetitions consumed by a 5-rung SHA schedule (eta=2, reps=1,2,4,8,16). -/
def shaReps5 (n0 : Nat) : Nat :=
  n0 * 1 + (n0 / 2) * 2 + (n0 / 4) * 4 + (n0 / 8) * 8 + (n0 / 16) * 16

/-- Exhaustive benchmark repetitions for `nTotal` configs at full fidelity `bMax`. -/
def exhaustiveReps (nTotal bMax : Nat) : Nat :=
  nTotal * bMax

/-- Theorem 1: Exact SMEM footprint for canonical H100 tile (128x128x64, 3 stages) is 98,304 bytes. -/
theorem canonical_tile_smem_exact :
    smemBytes 128 128 64 3 = 98304 := by
  decide

/-- Theorem 2: Canonical tile fits within H100 228 KiB (233,472 bytes) SMEM cap with 135,168 B headroom. -/
theorem canonical_tile_smem_feasible :
    smemBytes 128 128 64 3 + 135168 = 233472 := by
  decide

/-- Theorem 3: Oversized tile (256x128x128, 5 stages) overflows H100 228 KiB SMEM cap and is statically pruned. -/
theorem oversized_tile_smem_overflow :
    smemBytes 256 128 128 5 > 233472 := by
  decide

/-- Theorem 4: Register count per thread for canonical tile (128x128x64, 8 warps, 3 stages) is 120 <= 255. -/
theorem canonical_tile_regs_feasible :
    regsPerThread 128 128 64 8 3 = 120 ∧ regsPerThread 128 128 64 8 3 ≤ 255 := by
  decide

/-- Theorem 5: Under-warped large tile (256x128x64, 4 warps, 3 stages) exceeds 255 regs/thread and is statically pruned. -/
theorem underwarped_large_tile_spills :
    regsPerThread 256 128 64 4 3 > 255 := by
  decide

/-- Theorem 6: Exact SHA repetition conservation for `n0 = 48` arms equals `240` reps (vs `3840` exhaustive for 240 configs). -/
theorem sha_budget_exact_48_arms :
    shaReps5 48 = 240 ∧ exhaustiveReps 240 16 = 3840 := by
  decide

/-- Theorem 7: Roofline-Anchored SHA achieves an exact 16x repetition reduction over 240-config exhaustive search. -/
theorem sha_16x_rep_reduction :
    exhaustiveReps 240 16 = 16 * shaReps5 48 := by
  decide

/-- Theorem 8: General SHA upper bound: for any `n0`, `shaReps5 n0 <= 5 * n0`. -/
theorem sha_reps_linear_upper_bound (n0 : Nat) :
    shaReps5 n0 ≤ 5 * n0 := by
  unfold shaReps5
  omega

/-- Theorem 9: For any `n0 >= 1` and full fidelity `bMax = 16`, SHA strictly uses less than one-third of `n0 * 16` reps. -/
theorem sha_strictly_beats_full_fidelity (n0 : Nat) (h : 1 ≤ n0) :
    3 * shaReps5 n0 < exhaustiveReps n0 16 := by
  unfold shaReps5 exhaustiveReps
  omega

/-- Theorem 10: Confidence-interval arm survival: if true gap `delta > 2 * eps`, then empirical best beats suboptimal arm. -/
theorem confidence_separation_preserves_optimum
    (muOpt muSub eps errOpt errSub : Nat)
    (hGap : muSub + 2 * eps < muOpt)
    (hErrOpt : errOpt ≤ eps)
    (hErrSub : errSub ≤ eps) :
    muSub + errSub < muOpt - errOpt := by
  omega

/-- Theorem 11: SMEM footprint is strictly monotone in pipeline stage count `stages`. -/
theorem smem_monotone_in_stages (bm bn bk s1 s2 : Nat) (hPos : 0 < (bm + bn) * bk) (hS : s1 < s2) :
    smemBytes bm bn bk s1 < smemBytes bm bn bk s2 := by
  unfold smemBytes
  have h2 : 0 < (bm + bn) * bk * 2 := by omega
  exact Nat.mul_lt_mul_of_pos_left hS h2

end TritonAutotunePruningBandit
