/-
  Machine-checked Lean 4.36.0 core (Init only, 0 sorry, 0 custom axioms) proofs for:
  checkpoint-delta-compress-async — Bitwise XOR + Exponent-Plane Delta-Compressed
  Asynchronous GPU-to-NVMe Checkpointing.
-/

namespace CheckpointDeltaCompress

/-- 1. Exact bit-for-bit losslessness of FP32 (32-bit) XOR delta encoding:
    Re-XORing the delta `curr ^^^ prev` with `prev` recovers `curr` identically. -/
theorem fp32_xor_delta_exact_involution (curr prev : BitVec 32) :
    (curr ^^^ prev) ^^^ prev = curr := by
  rw [BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]

/-- 2. Exact bit-for-bit losslessness of BF16 (16-bit) XOR delta encoding. -/
theorem bf16_xor_delta_exact_involution (curr prev : BitVec 16) :
    (curr ^^^ prev) ^^^ prev = curr := by
  rw [BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]

/-- 3. Unchanged weights or unchanged exponent planes collapse to exact zero under XOR. -/
theorem xor_unchanged_word_is_zero (w : BitVec 16) :
    w ^^^ w = 0#16 := by
  exact BitVec.xor_self

/-- 4. Exact byte-plane split & recombine identity for 16-bit BF16 XOR words:
    Splitting `d < 65536` into high byte `d / 256` (Sign+Exp) and low byte `d % 256`
    (Mantissa) and recombining `(d / 256) * 256 + (d % 256)` is bit-exact. -/
theorem bf16_plane_split_recombine_exact (d : Nat) :
    (d / 256) * 256 + d % 256 = d := by
  omega

/-- 5. Exact 4-byte plane split & recombine identity for 32-bit FP32 XOR words. -/
theorem fp32_plane_split_recombine_exact (d : Nat) :
    (d / 65536) * 65536 + ((d % 65536) / 256) * 256 + (d % 256) = d := by
  omega

/-- 6. I/O reduction factor bound: if compressed bytes `s_c` satisfy `s_c * r ≤ s_raw`,
    then `r` copies of the compressed delta fit inside a single raw checkpoint. -/
theorem delta_io_reduction_bound (s_c s_raw r : Nat) (h : s_c * r ≤ s_raw) :
    r * s_c ≤ s_raw := by
  rw [Nat.mul_comm]
  exact h

/-- 7. Asynchronous double-buffer overlap hides NVMe I/O completely whenever
    `t_io ≤ t_compute` (effective stall `t_io - t_compute = 0`). -/
theorem async_overlap_completely_hides_io (t_io t_compute : Nat) (h : t_io ≤ t_compute) :
    t_io - t_compute = 0 := by
  omega

/-- 8. Asynchronous stall is strictly smaller than synchronous stall whenever
    both I/O time and compute window are positive. -/
theorem async_stall_strictly_less_than_sync
    (t_io t_compute : Nat) (h_io : 0 < t_io) (h_c : 0 < t_compute) :
    t_io - t_compute < t_io := by
  omega

/-- 9. Periodic keyframe recovery upper bound: for any chain offset `k ≤ K`,
    recovery bytes `s_key + k * s_delta` never exceed `s_key + K * s_delta`. -/
theorem keyframe_chain_recovery_bound
    (s_key s_delta k K : Nat) (hk : k ≤ K) :
    s_key + k * s_delta ≤ s_key + K * s_delta := by
  have h1 : k * s_delta ≤ K * s_delta := Nat.mul_le_mul_right s_delta hk
  omega

/-- 10. Amortized periodic-keyframe I/O dominance: over `K ≥ 1` steps with 1 keyframe
    and `K - 1` deltas (`s_delta ≤ s_key`), total I/O never exceeds `K * s_key`. -/
theorem amortized_keyframe_io_dominance
    (s_key s_delta K : Nat) (hK : 1 ≤ K) (hd : s_delta ≤ s_key) :
    s_key + (K - 1) * s_delta ≤ K * s_key := by
  have h1 : (K - 1) * s_delta ≤ (K - 1) * s_key := Nat.mul_le_mul_left (K - 1) hd
  have h2 : s_key + (K - 1) * s_key = K * s_key := by
    have : 1 * s_key + (K - 1) * s_key = (1 + (K - 1)) * s_key := (Nat.add_mul 1 (K - 1) s_key).symm
    rw [Nat.one_mul, Nat.add_sub_of_le hK] at this
    exact this
  omega

end CheckpointDeltaCompress
