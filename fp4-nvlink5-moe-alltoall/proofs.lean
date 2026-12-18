/-
  proofs.lean — Machine-Checked Lean 4.36.0 Core Proofs for `fp4-nvlink5-moe-alltoall/`
  (Wave 17 / Extension Loop 3 — 2027+ Silicon & Fabrics).
  Pure Lean 4 core (`Init` only, zero `Mathlib`, zero `sorry`, zero custom axioms).

  Formalizes and machine-checks 8 core theorems on Blackwell NVL72 FP4/NVFP4 +
  NVLink-5 Multicast/SHARP MoE All-to-All:
    1. `nvl72_fused_had_traffic_reduction`:
       Exact wire-byte reduction of `NVL72-FusedHad-A2A` (NVFP4 blk-16 dispatch +
       FP8-blk32/1.5%-BF16 outlier combine) > 2.48x vs BF16+BF16.
    2. `nvl5_codec_crossover_slowdown_iff` & `nvl5_codec_crossover_speedup_iff`:
       Exact division-free NVLink-5 codec latency crossover M*_NVL5 separating
       tiny-packet slowdown (M < M*) from bandwidth-bound speedup (M > M*).
    3. `fused_crossover_strictly_below_sw`:
       Hardware TMA epilogue fusion (delta_fused < delta_sw) strictly expands the
       speedup regime by lowering M*_fused_NVL5 < M*_sw_NVL5.
    4. `asym_dispatch_combine_snr_separation`:
       Asymmetric (NVFP4 Dispatch + Hybrid FP8/BF16 Combine) strictly dominates
       Reversed-Asym at equal bit budget whenever Combine sensitivity w_c > w_d.
    5. `rail_aligned_dedup_strict_ib_cut`:
       Rail-aligned single-copy cross-rack IB dispatch strictly cuts IB volume
       from m_r * B to 1 * B whenever m_r >= 2 experts reside on remote rack r,
       and generalizes to sum_r (if m_r > 0 then 1 else 0) <= sum_r m_r.
    6. `rail_aligned_precombine_exact_associativity`:
       Exact associativity of intra-rack NVLS-SHARP pre-combine over any partition
       of expert outputs into racks (flat global sum == sum of rack partial sums).
    7. `ungated_nvls_multicast_bw_waste` & `ungated_nvls_top2_at_least_75pct_waste`:
       Un-gated NVLS multicast on a group of G >= 8 GPUs with sparse top-2 routing
       wastes >= 75% of NVLink-5 receive bandwidth (`4 * (G - 2) >= 3 * G`).
    8. `hierarchical_rail_beats_flat_crossrack`:
       Under the 9:1 NVLink-5 / 800G IB asymmetry and deduplication factor m >= 2,
       rail-aligned IB + NVLink-5 fanout strictly beats flat m-copy IB transfer.
-/

namespace FP4NVLink5MoEAllToAll

-- ============================================================================
-- Theorem 1: Exact NVL72-FusedHad-A2A Wire Traffic Reduction (> 2.48x vs BF16)
-- ============================================================================

/-- Scaled integer representation (units of 1/32000 byte per element) so all
    wire footprints are exact natural numbers:
      BF16 (2.0 B/elem)                = 64000
      BF16+BF16 total (4.0 B/elem)     = 128000
      NVFP4 blk-16 (0.5625 B/elem)     = 18000
      FP8 blk-32 (1.03125 B/elem)      = 33000
      Hybrid 98.5% FP8 + 1.5% BF16     = (985 * 33000 + 15 * 64000) / 1000 = 33465
      NVL72-FusedHad-A2A total         = 18000 + 33465 = 51465  (1.60828125 B/elem)
    Then 128000 / 51465 = 2.487127... > 2.48x (i.e., 248 * 51465 < 100 * 128000). -/
theorem nvl72_fused_had_traffic_reduction (N : Nat) (hN : N > 0) :
    248 * (51465 * N) < 100 * (128000 * N) := by
  have hbase : 248 * 51465 < 100 * 128000 := by decide
  have h1 : 248 * (51465 * N) = (248 * 51465) * N := by
    exact (Nat.mul_assoc 248 51465 N).symm
  have h2 : 100 * (128000 * N) = (100 * 128000) * N := by
    exact (Nat.mul_assoc 100 128000 N).symm
  rw [h1, h2]
  exact Nat.mul_lt_mul_of_pos_right hbase hN

-- ============================================================================
-- Theorem 2: Exact NVLink-5 Codec Latency Crossover M*_NVL5 (Division-Free)
-- ============================================================================

/-- Tiny-packet slowdown criterion on NVLink-5:
    Let `T_bf16(M) = alpha_nvl5 + M * b_bf16` and
    `T_fp4(M) = alpha_nvl5 + delta_codec + M * b_fp4` with `b_bf16 >= b_fp4`.
    Quantized dispatch is strictly SLOWER iff `M * (b_bf16 - b_fp4) < delta_codec`
    (i.e., `M < M*_NVL5`). -/
theorem nvl5_codec_crossover_slowdown_iff
    (alpha_nvl5 delta_codec M b_bf16 b_fp4 : Nat) (hb : b_bf16 ≥ b_fp4) :
    alpha_nvl5 + delta_codec + M * b_fp4 > alpha_nvl5 + M * b_bf16 ↔
      M * (b_bf16 - b_fp4) < delta_codec := by
  have hmul : M * (b_bf16 - b_fp4) = M * b_bf16 - M * b_fp4 :=
    Nat.mul_sub_left_distrib M b_bf16 b_fp4
  have hle : M * b_fp4 ≤ M * b_bf16 := Nat.mul_le_mul_left M hb
  rw [hmul]
  omega

/-- Bandwidth-bound speedup criterion on NVLink-5:
    Quantized dispatch is strictly FASTER iff `M * (b_bf16 - b_fp4) > delta_codec`
    (i.e., `M > M*_NVL5`). -/
theorem nvl5_codec_crossover_speedup_iff
    (alpha_nvl5 delta_codec M b_bf16 b_fp4 : Nat) (hb : b_bf16 ≥ b_fp4) :
    alpha_nvl5 + delta_codec + M * b_fp4 < alpha_nvl5 + M * b_bf16 ↔
      M * (b_bf16 - b_fp4) > delta_codec := by
  have hmul : M * (b_bf16 - b_fp4) = M * b_bf16 - M * b_fp4 :=
    Nat.mul_sub_left_distrib M b_bf16 b_fp4
  have hle : M * b_fp4 ≤ M * b_bf16 := Nat.mul_le_mul_left M hb
  rw [hmul]
  omega

-- ============================================================================
-- Theorem 3: Hardware TMA Epilogue Fusion Strictly Lowers Crossover M*_NVL5
-- ============================================================================

/-- For any message size `M` strictly inside the intermediate band
    `delta_fused < M * (b_bf16 - b_fp4) < delta_sw` (e.g., B=16..64 tokens on NVL72),
    hardware-fused TMA FWHT+NVFP4 is strictly FASTER than BF16 while standalone
    software FWHT+NVFP4 is strictly SLOWER than BF16. -/
theorem fused_crossover_strictly_below_sw
    (alpha_nvl5 delta_fused delta_sw M b_bf16 b_fp4 : Nat)
    (hb : b_bf16 ≥ b_fp4)
    (h_above_fused : M * (b_bf16 - b_fp4) > delta_fused)
    (h_below_sw : M * (b_bf16 - b_fp4) < delta_sw) :
    alpha_nvl5 + delta_fused + M * b_fp4 < alpha_nvl5 + M * b_bf16 ∧
      alpha_nvl5 + delta_sw + M * b_fp4 > alpha_nvl5 + M * b_bf16 := by
  constructor
  · exact (nvl5_codec_crossover_speedup_iff alpha_nvl5 delta_fused M b_bf16 b_fp4 hb).2 h_above_fused
  · exact (nvl5_codec_crossover_slowdown_iff alpha_nvl5 delta_sw M b_bf16 b_fp4 hb).2 h_below_sw

-- ============================================================================
-- Theorem 4: Asymmetric Dispatch/Combine SNR Separation under +/-12 sigma Outliers
-- ============================================================================

/-- When unnormalized post-SwiGLU Combine sensitivity `w_c` exceeds post-RMSNorm
    Dispatch sensitivity `w_d` (`w_c > w_d`), and NVFP4 distortion `d_fp4` exceeds
    hybrid FP8/BF16-outlier distortion `d_hyb` (`d_fp4 > d_hyb`), placing NVFP4 on
    Dispatch and Hybrid FP8/BF16 on Combine has STRICTLY LOWER total distortion than
    Reversed-Asym at identical wire budget:
      `w_d * d_fp4 + w_c * d_hyb < w_d * d_hyb + w_c * d_fp4`. -/
theorem asym_dispatch_combine_snr_separation
    (w_d w_c d_hyb d_fp4 : Nat) (hw : w_c > w_d) (hd : d_fp4 > d_hyb) :
    w_d * d_fp4 + w_c * d_hyb < w_d * d_hyb + w_c * d_fp4 := by
  have hdw : w_c - w_d > 0 := by omega
  have hdd : d_fp4 - d_hyb > 0 := by omega
  have hprod : (w_c - w_d) * (d_fp4 - d_hyb) > 0 := Nat.mul_pos hdw hdd
  have h1 : (w_c - w_d) * (d_fp4 - d_hyb) =
      w_c * (d_fp4 - d_hyb) - w_d * (d_fp4 - d_hyb) :=
    Nat.mul_sub_right_distrib w_c w_d (d_fp4 - d_hyb)
  have h2 : w_c * (d_fp4 - d_hyb) = w_c * d_fp4 - w_c * d_hyb :=
    Nat.mul_sub_left_distrib w_c d_fp4 d_hyb
  have h3 : w_d * (d_fp4 - d_hyb) = w_d * d_fp4 - w_d * d_hyb :=
    Nat.mul_sub_left_distrib w_d d_fp4 d_hyb
  have hc_le : w_c * d_hyb ≤ w_c * d_fp4 := Nat.mul_le_mul_left w_c (by omega)
  have hd_le : w_d * d_hyb ≤ w_d * d_fp4 := Nat.mul_le_mul_left w_d (by omega)
  rw [h1, h2, h3] at hprod
  omega

-- ============================================================================
-- Theorem 5: Rail-Aligned Cross-Rack IB Deduplication Cut Bound
-- ============================================================================

/-- Indicator for whether a remote rack has at least one selected expert. -/
def rackActive (m : Nat) : Nat :=
  if m > 0 then 1 else 0

/-- Total flat remote expert copies across a list of per-rack expert counts. -/
def flatRemoteCopies : List Nat → Nat
  | [] => 0
  | m :: ms => m + flatRemoteCopies ms

/-- Total rail-aligned deduplicated IB copies (at most 1 per remote rack). -/
def dedupRemoteCopies : List Nat → Nat
  | [] => 0
  | m :: ms => rackActive m + dedupRemoteCopies ms

/-- Rail-aligned deduplication NEVER increases IB volume for any expert-to-rack
    count vector `ms`: `dedupRemoteCopies ms <= flatRemoteCopies ms`. -/
theorem rail_aligned_dedup_le_flat (ms : List Nat) :
    dedupRemoteCopies ms ≤ flatRemoteCopies ms := by
  induction ms with
  | nil =>
    simp [dedupRemoteCopies, flatRemoteCopies]
  | cons m rest ih =>
    simp only [dedupRemoteCopies, flatRemoteCopies, rackActive]
    split <;> omega

/-- Whenever at least one remote rack receives `m >= 2` experts for a token,
    rail-aligned deduplication STRICTLY cuts cross-rack IB bytes (`dedup * B < flat * B`). -/
theorem rail_aligned_dedup_strict_ib_cut
    (m B : Nat) (rest : List Nat) (hm : m ≥ 2) (hB : B > 0) :
    dedupRemoteCopies (m :: rest) * B < flatRemoteCopies (m :: rest) * B := by
  have hrest : dedupRemoteCopies rest ≤ flatRemoteCopies rest :=
    rail_aligned_dedup_le_flat rest
  have hlt : dedupRemoteCopies (m :: rest) < flatRemoteCopies (m :: rest) := by
    simp only [dedupRemoteCopies, flatRemoteCopies, rackActive]
    split <;> omega
  exact Nat.mul_lt_mul_of_pos_right hlt hB

-- ============================================================================
-- Theorem 6: Exact Associativity of Intra-Rack NVLS-SHARP Pre-Combine
-- ============================================================================

/-- Sum of an `Int` list (representing exact fixed-point / integer weighted expert outputs). -/
def sumInt : List Int → Int
  | [] => 0
  | x :: xs => x + sumInt xs

/-- Exact associativity lemma: `sumInt (xs ++ ys) = sumInt xs + sumInt ys`. -/
theorem sumInt_append (xs ys : List Int) :
    sumInt (xs ++ ys) = sumInt xs + sumInt ys := by
  induction xs with
  | nil =>
    simp [sumInt]
  | cons x rest ih =>
    simp only [List.cons_append, sumInt, ih]
    omega

/-- Exact parity of hierarchical intra-rack NVLS-SHARP pre-combine:
    For ANY partition of a token's weighted expert outputs into `R` racks
    `racks : List (List Int)`, summing inside each rack first and then summing
    the rack partials across 800G IB equals the exact flat global sum. -/
theorem rail_aligned_precombine_exact_associativity (racks : List (List Int)) :
    sumInt (racks.map sumInt) = sumInt racks.flatten := by
  induction racks with
  | nil =>
    simp [sumInt]
  | cons r rs ih =>
    simp only [List.map_cons, List.flatten_cons, sumInt, sumInt_append, ih]

-- ============================================================================
-- Theorem 7: Un-Gated NVLS Multicast Bandwidth Waste on Sparse Top-2 Routing
-- ============================================================================

/-- When an NVLS multicast group of size `G` broadcasts a token of `B > 0` bytes
    that only targets `m < G` active destinations, total receive traffic `G * B`
    strictly exceeds useful unicast traffic `m * B`. -/
theorem ungated_nvls_multicast_bw_waste
    (G m B : Nat) (h : m < G) (hB : B > 0) :
    m * B < G * B :=
  Nat.mul_lt_mul_of_pos_right h hB

/-- For sparse top-2 routing (`m = 2`) over any NVLS multicast group of size `G >= 8`,
    un-gated multicast wastes at least 75% of NVLink-5 receive bandwidth:
      `4 * (G - 2) >= 3 * G`. -/
theorem ungated_nvls_top2_at_least_75pct_waste (G : Nat) (hG : G ≥ 8) :
    4 * (G - 2) ≥ 3 * G := by
  omega

-- ============================================================================
-- Theorem 8: Hierarchical Rail-Aligned IB + NVLink-5 Beats Flat Cross-Rack IB
-- ============================================================================

/-- Under Blackwell's 9:1 NVLink-5 vs 800G IB asymmetry (`t_ib >= 9 * t_nvl` per copy),
    sending 1 deduplicated copy across 800G IB + `m` intra-rack NVLink-5 fanout copies
    is strictly faster than sending `m` flat copies across 800G IB for all `m >= 2`
    and `t_nvl > 0`:
      `1 * t_ib + m * t_nvl < m * t_ib`. -/
theorem hierarchical_rail_beats_flat_crossrack
    (m t_nvl t_ib : Nat) (hm : m ≥ 2) (hnvl : t_nvl > 0) (hasym : t_ib ≥ 9 * t_nvl) :
    t_ib + m * t_nvl < m * t_ib := by
  -- Since m >= 2, (m - 1) * t_ib >= (m - 1) * (9 * t_nvl) > m * t_nvl
  -- Wait: 9*(m - 1) = 9m - 9 > m <=> 8m > 9, true for all m >= 2!
  have h1 : 9 * (m - 1) > m := by omega
  have h2 : m * t_nvl < (9 * (m - 1)) * t_nvl :=
    Nat.mul_lt_mul_of_pos_right h1 hnvl
  have h3 : (9 * (m - 1)) * t_nvl = (m - 1) * (9 * t_nvl) := by
    rw [Nat.mul_comm 9 (m - 1), Nat.mul_assoc]
  have h4 : (m - 1) * (9 * t_nvl) ≤ (m - 1) * t_ib :=
    Nat.mul_le_mul_left (m - 1) hasym
  have h5 : m * t_nvl < (m - 1) * t_ib := Nat.lt_of_lt_of_le (by rwa [← h3]) h4
  have h6 : t_ib + (m - 1) * t_ib = m * t_ib := by
    have hm1 : 1 + (m - 1) = m := by omega
    calc
      t_ib + (m - 1) * t_ib = 1 * t_ib + (m - 1) * t_ib := by rw [Nat.one_mul]
      _ = (1 + (m - 1)) * t_ib := (Nat.add_mul 1 (m - 1) t_ib).symm
      _ = m * t_ib := by rw [hm1]
  omega

end FP4NVLink5MoEAllToAll
