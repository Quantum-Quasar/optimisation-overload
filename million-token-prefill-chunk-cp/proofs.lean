/-
Machine-checked Lean 4.36.0 core proofs for `million-token-prefill-chunk-cp/`.
Pure Lean 4 core (`Init` only): zero Mathlib, zero `sorry`, zero custom axioms.

Theorems proved (9):
  1. `zigzag_exact_causal_balance` (+ `zigzag_any_two_ranks_equal`):
     PrefixAware-ZigZag-ChunkCP assigns micro-blocks `r` and `2*p - 1 - r` of size `b`
     at arbitrary prefix offset `P`, yielding exact rank-invariant doubled causal work
     `4*b*P + 4*p*b^2 + 2*b` (exact 1.000x load balance across all ranks `r1, r2 < p`).
  2. `contiguous_causal_straggler_bound`:
     Under contiguous splitting of `C = p*b` uncached tokens (`P = 0`), max rank `p - 1`
     incurs exact excess `p * W_max2 = W_tot2 + (p - 1) * p * b^2`, strictly exceeding
     the mean for all `p >= 2, b >= 1` and approaching `(2 - 1/p)x` straggler imbalance.
  3. `static_zigzag_prefix_imbalance_50pct`:
     Under Static Global Zig-Zag at 50% prefix cache hit (`k = p` cached blocks out of `2*p`),
     only back blocks `p..2*p-1` execute; max rank `0` strictly exceeds average uncached work
     with exact identity `3 * (p * wMax) + (3*p*B^2 + p*B) = 4 * wUncached` (approaching 4/3x).
  4. `static_zigzag_prefix_imbalance_75pct`:
     Under Static Global Zig-Zag at 75% prefix cache hit (`p = 2*q`, `k = 3*q` cached blocks),
     half the cluster sits 100% idle; `p * wMax > 2 * wUncached75` strictly for all `q >= 2`
     (`p >= 4`, straggler imbalance strictly > 2.0x and approaching 16/7 = 2.286x).
  5. `ulysses_kv_head_divisibility_ceiling`:
     For GQA with `H_kv > 0` KV heads and `CP > H_kv`, ceiling replication factor
     `rep = (CP + H_kv - 1) / H_kv` satisfies `rep >= 2` and `rep * H_kv >= CP > H_kv`,
     forcing at least 2x KV-head replication and HBM memory blowup.
  6. `hierarchical_2d_zero_kv_replication`:
     In 2D Hierarchical CP (`CP = U * R`) with intra-node Ulysses degree `U <= H_kv`
     and `U | H_kv`, every intra-node rank receives `H_kv / U >= 1` distinct KV heads
     with exact conservation `U * (H_kv / U) = H_kv` (zero KV replication).
  7. `ring_comm_overlap_hiding_condition`:
     Exact integer cross-multiplied compute-vs-ring-comm overlap hiding inequality:
     if `q_loc >= q_bw_part + q_lat_part` satisfying the BW and alpha-latency floors,
     then compute fully hides ring communication (`T_comp >= T_comm`).
  8. `hierarchical_2d_chunk_threshold_reduction`:
     For 2D Hierarchical CP (`CP = U * R` with `U >= 2`), the minimum global chunk size
     `C_2D = R * q_star` required to hide inter-node IB ring communication is strictly
     `U`-times smaller than 1D Ring's `C_1D = CP * q_star` (`U * C_2D = C_1D`).
  9. `tiny_chunk_alpha_latency_and_adaptive_pass_q`:
     (a) Shrinking chunk size by factor `k` multiplies total ring alpha-latency
     `M * (CP - 1) * L_layers * alpha` by exact factor `k`;
     (b) Adaptive Pass-Q / Pass-KV selection `min(b_kv * P, b_qo * C)` dominates both
     static modes and strictly reduces IB traffic whenever `b_qo * C < b_kv * P`.
-/

namespace MillionTokenPrefillChunkCP

/-- Doubled causal token-pair work of micro-block `idx` (size `b`) at prefix offset `P`:
    `2 * sum_{i = idx*b}^{(idx+1)*b - 1} (P + i + 1) = 2*b*P + 2*idx*b^2 + b*(b + 1)`. -/
def blockWork2 (P b idx : Nat) : Nat :=
  2 * b * P + 2 * idx * (b * b) + b * (b + 1)

/-- Doubled causal work of rank `r` under PrefixAware-ZigZag-ChunkCP with `p` ranks. -/
def zigzagRankWork2 (P b p r : Nat) : Nat :=
  blockWork2 P b r + blockWork2 P b (2 * p - 1 - r)

/-- Total doubled causal work of `C = p * b` uncached tokens starting at `P = 0`. -/
def totalUncachedWork2 (p b : Nat) : Nat :=
  (p * b) * (p * b + 1)

/-- Theorem 1 (Exact Prefix-Aware Zig-Zag Causal Triangle-Area Balance):
    For any rank `r < p`, micro-block size `b`, and arbitrary prefix offset `P`,
    rank `r`'s paired doubled causal work is independent of `r` and equals
    `4*b*P + 4*p*b^2 + 2*b`. -/
theorem zigzag_exact_causal_balance (P b p r : Nat) (hr : r < p) :
    zigzagRankWork2 P b p r = 4 * b * P + 4 * p * (b * b) + 2 * b := by
  unfold zigzagRankWork2 blockWork2
  have hsum : r + (2 * p - 1 - r) = 2 * p - 1 := by omega
  have hmul : 2 * r * (b * b) + 2 * (2 * p - 1 - r) * (b * b)
              = 2 * (2 * p - 1) * (b * b) := by
    calc
      2 * r * (b * b) + 2 * (2 * p - 1 - r) * (b * b)
          = (2 * r + 2 * (2 * p - 1 - r)) * (b * b) := by rw [Nat.add_mul]
      _   = (2 * (r + (2 * p - 1 - r))) * (b * b) := by rw [← Nat.mul_add]
      _   = 2 * (2 * p - 1) * (b * b) := by rw [hsum]
  have h2p : 2 * (2 * p - 1) + 2 = 4 * p := by omega
  have hbb : 2 * (2 * p - 1) * (b * b) + 2 * (b * b) = 4 * p * (b * b) := by
    calc
      2 * (2 * p - 1) * (b * b) + 2 * (b * b)
          = (2 * (2 * p - 1) + 2) * (b * b) := by rw [Nat.add_mul]
      _   = 4 * p * (b * b) := by rw [h2p]
  have hP : 2 * b * P + 2 * b * P = 4 * b * P := by
    calc
      2 * b * P + 2 * b * P = (2 * b + 2 * b) * P := by rw [← Nat.add_mul]
      _ = ((2 + 2) * b) * P := by rw [← Nat.add_mul]
      _ = 4 * b * P := by rfl
  have hdiag : b * (b + 1) = b * b + b := by
    rw [Nat.mul_add, Nat.mul_one]
  omega

/-- Corollary 1b: Any two ranks `r1, r2 < p` have strictly equal causal work (1.000x balance). -/
theorem zigzag_any_two_ranks_equal (P b p r1 r2 : Nat) (h1 : r1 < p) (h2 : r2 < p) :
    zigzagRankWork2 P b p r1 = zigzagRankWork2 P b p r2 := by
  rw [zigzag_exact_causal_balance P b p r1 h1, zigzag_exact_causal_balance P b p r2 h2]

/-- Theorem 2 (Contiguous Rank-Splitting Causal Straggler Bound):
    For `p >= 2` ranks and contiguous block size `b >= 1` (`P = 0`), rank `p - 1` satisfies
    `p * W_max2 = W_tot2 + (p - 1) * p * b^2`, strictly exceeding the mean rank work. -/
theorem contiguous_causal_straggler_bound (p b : Nat) (hp : p ≥ 2) (hb : b ≥ 1) :
    p * blockWork2 0 b (p - 1) = totalUncachedWork2 p b + (p - 1) * p * (b * b) ∧
    p * blockWork2 0 b (p - 1) > totalUncachedWork2 p b := by
  unfold blockWork2 totalUncachedWork2
  have h1 : 2 * b * 0 = 0 := by omega
  rw [h1, Nat.zero_add]
  have hdiag : b * (b + 1) = b * b + b := by rw [Nat.mul_add, Nat.mul_one]
  rw [hdiag]
  have htot : (p * b) * (p * b + 1) = p * p * (b * b) + p * b := by
    calc
      (p * b) * (p * b + 1) = (p * b) * (p * b) + p * b := by rw [Nat.mul_add, Nat.mul_one]
      _ = p * p * (b * b) + p * b := by
        rw [Nat.mul_assoc, Nat.mul_left_comm b p b, ← Nat.mul_assoc]
  have hlhs : p * (2 * (p - 1) * (b * b) + (b * b + b))
              = (2 * (p * (p - 1)) + p) * (b * b) + p * b := by
    calc
      p * (2 * (p - 1) * (b * b) + (b * b + b))
          = p * (2 * (p - 1) * (b * b)) + p * (b * b + b) := by rw [Nat.mul_add]
      _   = p * (2 * (p - 1) * (b * b)) + (p * (b * b) + p * b) := by rw [Nat.mul_add]
      _   = (p * (2 * (p - 1) * (b * b)) + p * (b * b)) + p * b := by rw [← Nat.add_assoc]
      _   = ((2 * (p * (p - 1))) * (b * b) + p * (b * b)) + p * b := by
            have hassoc : p * (2 * (p - 1) * (b * b)) = 2 * (p * (p - 1)) * (b * b) := by
              rw [← Nat.mul_assoc p (2 * (p - 1)) (b * b), Nat.mul_left_comm p 2 (p - 1)]
            rw [hassoc]
      _   = (2 * (p * (p - 1)) + p) * (b * b) + p * b := by rw [← Nat.add_mul]
  have hcoeff : 2 * (p * (p - 1)) + p = p * p + (p - 1) * p := by
    have hpsub : p * (p - 1) = (p - 1) * p := Nat.mul_comm p (p - 1)
    have hpp : (p - 1) * p + p = p * p := by
      calc
        (p - 1) * p + p = (p - 1) * p + 1 * p := by rw [Nat.one_mul]
        _ = (p - 1 + 1) * p := by rw [← Nat.add_mul]
        _ = p * p := by congr 1; omega
    omega
  have heq : p * (2 * (p - 1) * (b * b) + (b * b + b))
             = (p * b) * (p * b + 1) + (p - 1) * p * (b * b) := by
    rw [hlhs, htot, hcoeff, Nat.add_mul]
    omega
  have hpos_b2 : b * b ≥ 1 := Nat.mul_le_mul hb hb
  have hpos_p1 : p - 1 ≥ 1 := by omega
  have hpos_prod : (p - 1) * p ≥ 2 := Nat.mul_le_mul hpos_p1 hp
  have hpos_ex : (p - 1) * p * (b * b) ≥ 2 := by
    calc (p - 1) * p * (b * b) ≥ 2 * 1 := Nat.mul_le_mul hpos_prod hpos_b2
    _ = 2 := by omega
  exact ⟨heq, by omega⟩

/-- Theorem 3 (Static Global Zig-Zag Imbalance at 50% Prefix Cache Hit):
    When `k = p` of `2*p` global blocks (size `B`) are cached (`rho = 50%`),
    only back blocks `p..2*p-1` execute. Max rank `0` owns block `2*p - 1` with doubled work
    `wMax = (4*p - 1)*B^2 + B`, while total uncached doubled work is
    `wUncached = 3*p^2*B^2 + p*B`. Then `3 * (p * wMax) + (3*p*B^2 + p*B) = 4 * wUncached`
    and `p * wMax > wUncached` strictly for all `p >= 2, B >= 1` (approaching 4/3x). -/
theorem static_zigzag_prefix_imbalance_50pct (p B : Nat) (hp : p ≥ 2) (hB : B ≥ 1) :
    let wMax := blockWork2 0 B (2 * p - 1)
    let wUncached := 3 * (p * p * (B * B)) + p * B
    3 * (p * wMax) + (3 * (p * (B * B)) + p * B) = 4 * wUncached ∧
    p * wMax > wUncached := by
  intro wMax wUncached
  have hwmax : wMax = (4 * p - 1) * (B * B) + B := by
    change 2 * B * 0 + 2 * (2 * p - 1) * (B * B) + B * (B + 1) = (4 * p - 1) * (B * B) + B
    have hdiag : B * (B + 1) = B * B + B := by rw [Nat.mul_add, Nat.mul_one]
    rw [hdiag]
    have h0 : 2 * B * 0 = 0 := by omega
    rw [h0, Nat.zero_add]
    have hc : 2 * (2 * p - 1) + 1 = 4 * p - 1 := by omega
    calc
      2 * (2 * p - 1) * (B * B) + (B * B + B)
          = (2 * (2 * p - 1) * (B * B) + 1 * (B * B)) + B := by rw [Nat.one_mul, ← Nat.add_assoc]
      _   = (2 * (2 * p - 1) + 1) * (B * B) + B := by rw [← Nat.add_mul]
      _   = (4 * p - 1) * (B * B) + B := by rw [hc]
  have hpwmax : p * wMax + p * (B * B) = 4 * (p * p * (B * B)) + p * B := by
    rw [hwmax, Nat.mul_add]
    have hmul : p * ((4 * p - 1) * (B * B)) + p * (B * B) = 4 * (p * p * (B * B)) := by
      calc
        p * ((4 * p - 1) * (B * B)) + p * (B * B)
            = (p * (4 * p - 1)) * (B * B) + p * (B * B) := by rw [Nat.mul_assoc]
        _   = (p * (4 * p - 1) + p) * (B * B) := by rw [← Nat.add_mul]
        _   = (4 * (p * p)) * (B * B) := by
              congr 1
              calc
                p * (4 * p - 1) + p = p * (4 * p - 1) + p * 1 := by rw [Nat.mul_one]
                _ = p * (4 * p - 1 + 1) := by rw [← Nat.mul_add]
                _ = p * (4 * p) := by congr 1; omega
                _ = 4 * (p * p) := by rw [Nat.mul_left_comm]
        _   = 4 * (p * p * (B * B)) := by rw [Nat.mul_assoc]
    omega
  have hpos_B2 : B * B ≥ 1 := Nat.mul_le_mul hB hB
  have hpp_ge : p * p ≥ 2 * p := Nat.mul_le_mul_right p hp
  have hgt_term : p * p * (B * B) > p * (B * B) := by
    have h1 : p * p > p := by omega
    exact Nat.mul_lt_mul_of_pos_right h1 (by omega)
  have heq : 3 * (p * wMax) + (3 * (p * (B * B)) + p * B) = 4 * wUncached := by
    change 3 * (p * wMax) + (3 * (p * (B * B)) + p * B) = 4 * (3 * (p * p * (B * B)) + p * B)
    omega
  have hstrict : p * wMax > wUncached := by
    change p * wMax > 3 * (p * p * (B * B)) + p * B
    omega
  exact ⟨heq, hstrict⟩

/-- Theorem 4 (Static Global Zig-Zag Collapse at 75% Prefix Cache Hit):
    Let `p = 2 * q` (`q >= 2`, so `p >= 4`) and `75%` of `2*p = 4*q` blocks are cached
    (`3*q` cached, `q` uncached). Half the cluster (`q` ranks) sits 100% idle, total uncached
    doubled work is `wUncached75 = 7*(q*q*(B*B)) + q*B`, and max rank `0` has `wMax = (8*q - 1)*B^2 + B`.
    Prove `p * wMax > 2 * wUncached75` strictly (imbalance strictly > 2.0x, approaching 16/7 = 2.286x). -/
theorem static_zigzag_prefix_imbalance_75pct (q B : Nat) (hq : q ≥ 2) (hB : B ≥ 1) :
    let p := 2 * q
    let wMax := blockWork2 0 B (2 * p - 1)
    let wUncached75 := 7 * (q * q * (B * B)) + q * B
    p * wMax > 2 * wUncached75 := by
  intro p wMax wUncached75
  have hwmax : wMax = (8 * q - 1) * (B * B) + B := by
    change 2 * B * 0 + 2 * (2 * (2 * q) - 1) * (B * B) + B * (B + 1) = (8 * q - 1) * (B * B) + B
    have hdiag : B * (B + 1) = B * B + B := by rw [Nat.mul_add, Nat.mul_one]
    rw [hdiag]
    have h0 : 2 * B * 0 = 0 := by omega
    rw [h0, Nat.zero_add]
    have hc : 2 * (2 * (2 * q) - 1) + 1 = 8 * q - 1 := by omega
    calc
      2 * (2 * (2 * q) - 1) * (B * B) + (B * B + B)
          = (2 * (2 * (2 * q) - 1) * (B * B) + 1 * (B * B)) + B := by rw [Nat.one_mul, ← Nat.add_assoc]
      _   = (2 * (2 * (2 * q) - 1) + 1) * (B * B) + B := by rw [← Nat.add_mul]
      _   = (8 * q - 1) * (B * B) + B := by rw [hc]
  have hpwmax : p * wMax + 2 * (q * (B * B)) = 16 * (q * q * (B * B)) + 2 * (q * B) := by
    change (2 * q) * wMax + 2 * (q * (B * B)) = 16 * (q * q * (B * B)) + 2 * (q * B)
    rw [hwmax, Nat.mul_add]
    have hqb : 2 * q * B = 2 * (q * B) := Nat.mul_assoc 2 q B
    have hmul : (2 * q) * ((8 * q - 1) * (B * B)) + 2 * (q * (B * B)) = 16 * (q * q * (B * B)) := by
      calc
        (2 * q) * ((8 * q - 1) * (B * B)) + 2 * (q * (B * B))
            = ((2 * q) * (8 * q - 1)) * (B * B) + (2 * q) * (B * B) := by
              rw [Nat.mul_assoc (2 * q) (8 * q - 1) (B * B), Nat.mul_assoc 2 q (B * B)]
        _   = ((2 * q) * (8 * q - 1) + (2 * q)) * (B * B) := by rw [← Nat.add_mul]
        _   = (16 * (q * q)) * (B * B) := by
              congr 1
              calc
                (2 * q) * (8 * q - 1) + 2 * q = (2 * q) * (8 * q - 1) + (2 * q) * 1 := by rw [Nat.mul_one]
                _ = (2 * q) * (8 * q - 1 + 1) := by rw [← Nat.mul_add]
                _ = (2 * q) * (8 * q) := by congr 1; omega
                _ = (2 * 8) * (q * q) := by
                    rw [Nat.mul_assoc 2 q (8 * q), Nat.mul_left_comm q 8 q, ← Nat.mul_assoc 2 8 (q * q)]
                _ = 16 * (q * q) := by rfl
        _   = 16 * (q * q * (B * B)) := by rw [Nat.mul_assoc]
    omega
  have hpos_B2 : B * B ≥ 1 := Nat.mul_le_mul hB hB
  have hqq_gt : q * q > q := by
    have h1 : q * q ≥ 2 * q := Nat.mul_le_mul_right q hq
    omega
  have hterm_gt : q * q * (B * B) > q * (B * B) :=
    Nat.mul_lt_mul_of_pos_right hqq_gt (by omega)
  change p * wMax > 2 * (7 * (q * q * (B * B)) + q * B)
  omega

/-- Theorem 5 (Ulysses GQA KV-Head Divisibility Ceiling):
    When `CP > H_kv > 0`, ceiling KV replication `rep = (CP + H_kv - 1) / H_kv` satisfies
    `rep >= 2`, `rep * H_kv >= CP`, and `rep * H_kv > H_kv` (mandatory >= 2x KV HBM blowup). -/
theorem ulysses_kv_head_divisibility_ceiling (cp h_kv : Nat) (hh : h_kv > 0) (hcp : cp > h_kv) :
    let rep := (cp + h_kv - 1) / h_kv
    rep ≥ 2 ∧ rep * h_kv ≥ cp ∧ rep * h_kv > h_kv := by
  intro rep
  have hnum : cp + h_kv - 1 ≥ 2 * h_kv := by omega
  have hrep2 : rep ≥ 2 := by
    change (cp + h_kv - 1) / h_kv ≥ 2
    exact (Nat.le_div_iff_mul_le hh).mpr hnum
  have hdiv : rep * h_kv + (cp + h_kv - 1) % h_kv = cp + h_kv - 1 := by
    have h := Nat.div_add_mod (cp + h_kv - 1) h_kv
    rw [Nat.mul_comm] at h
    exact h
  have hmod : (cp + h_kv - 1) % h_kv < h_kv := Nat.mod_lt _ hh
  have hcov : rep * h_kv ≥ cp := by omega
  have hgt : rep * h_kv > h_kv := by omega
  exact ⟨hrep2, hcov, hgt⟩

/-- Theorem 6 (Hierarchical 2D Zero KV-Head Replication):
    When intra-node Ulysses degree `U` satisfies `0 < U <= H_kv` and `H_kv % U = 0`,
    every intra-node GPU owns `H_kv / U >= 1` distinct KV heads with exact conservation
    `U * (H_kv / U) = H_kv` (1x KV HBM footprint, zero replication). -/
theorem hierarchical_2d_zero_kv_replication (u h_kv : Nat)
    (hu : u > 0) (hle : u ≤ h_kv) (hdvd : h_kv % u = 0) :
    h_kv / u ≥ 1 ∧ u * (h_kv / u) = h_kv := by
  have hge1 : h_kv / u ≥ 1 := (Nat.le_div_iff_mul_le hu).mpr (by omega)
  have hcons : u * (h_kv / u) = h_kv := by
    have h := Nat.div_add_mod h_kv u
    rw [hdvd, Nat.add_zero] at h
    exact h
  exact ⟨hge1, hcons⟩

/-- Theorem 7 (Compute-vs-Ring-Comm Overlap Hiding Condition):
    In exact integer cross-multiplied form, let compute time per ring hop be
    `T_comp = (4*H_q*d*q_loc*k_loc) / F_eff` and ring comm time be
    `T_comm = alpha + (b_kv * k_loc) / bw`.
    Whenever `4*H_q*d*q_loc*k_loc*bw >= alpha*F_eff*bw + b_kv*k_loc*F_eff`,
    compute fully hides ring communication (`T_comp >= T_comm`). -/
theorem ring_comm_overlap_hiding_condition
    (h_q d q_loc k_loc bw alpha f_eff b_kv q_bw_part q_lat_part : Nat)
    (hq_split : q_loc ≥ q_bw_part + q_lat_part)
    (h_bw : 4 * h_q * d * q_bw_part * bw ≥ b_kv * f_eff)
    (h_lat : 4 * h_q * d * q_lat_part * k_loc * bw ≥ alpha * f_eff * bw) :
    4 * h_q * d * q_loc * k_loc * bw ≥ alpha * f_eff * bw + b_kv * k_loc * f_eff := by
  have h1 : 4 * h_q * d * q_bw_part * bw * k_loc ≥ (b_kv * f_eff) * k_loc :=
    Nat.mul_le_mul_right k_loc h_bw
  have h1' : 4 * h_q * d * q_bw_part * k_loc * bw ≥ b_kv * k_loc * f_eff := by
    have hl : 4 * h_q * d * q_bw_part * bw * k_loc = 4 * h_q * d * q_bw_part * k_loc * bw := by
      rw [Nat.mul_right_comm (4 * h_q * d * q_bw_part) bw k_loc]
    have hr : b_kv * f_eff * k_loc = b_kv * k_loc * f_eff := by
      rw [Nat.mul_right_comm b_kv f_eff k_loc]
    rw [← hl, ← hr]
    exact h1
  have hsum : 4 * h_q * d * (q_bw_part + q_lat_part) * k_loc * bw
              = 4 * h_q * d * q_bw_part * k_loc * bw + 4 * h_q * d * q_lat_part * k_loc * bw := by
    calc
      4 * h_q * d * (q_bw_part + q_lat_part) * k_loc * bw
          = (4 * h_q * d * q_bw_part + 4 * h_q * d * q_lat_part) * k_loc * bw := by rw [Nat.mul_add]
      _   = (4 * h_q * d * q_bw_part * k_loc + 4 * h_q * d * q_lat_part * k_loc) * bw := by rw [Nat.add_mul]
      _   = 4 * h_q * d * q_bw_part * k_loc * bw + 4 * h_q * d * q_lat_part * k_loc * bw := by rw [Nat.add_mul]
  have hmono : 4 * h_q * d * q_loc * k_loc * bw ≥ 4 * h_q * d * (q_bw_part + q_lat_part) * k_loc * bw := by
    have ha := Nat.mul_le_mul_left (4 * h_q * d) hq_split
    have hb := Nat.mul_le_mul_right k_loc ha
    exact Nat.mul_le_mul_right bw hb
  omega

/-- Theorem 8 (2D Hierarchical CP Exact `U`-Fold Chunk Overlap Threshold Reduction):
    With `CP = U * R` (`U >= 2`), 1D Ring requires global chunk `C_1D = CP * q_star`
    to hide IB comm, while 2D Hybrid (Ulysses-intra x Ring-inter) requires only
    `C_2D = R * q_star`, satisfying `U * C_2D = C_1D` and `C_2D < C_1D` strictly. -/
theorem hierarchical_2d_chunk_threshold_reduction (u r q_star : Nat)
    (hu : u ≥ 2) (hr : r ≥ 1) (hq : q_star ≥ 1) :
    let c_1d := (u * r) * q_star
    let c_2d := r * q_star
    u * c_2d = c_1d ∧ c_2d < c_1d := by
  intro c_1d c_2d
  have heq : u * c_2d = c_1d := by
    change u * (r * q_star) = (u * r) * q_star
    rw [Nat.mul_assoc]
  have hc2d_pos : c_2d ≥ 1 := Nat.mul_le_mul hr hq
  have hlt : c_2d < c_1d := by
    have h1 : 2 * c_2d ≤ u * c_2d := Nat.mul_le_mul_right c_2d hu
    omega
  exact ⟨heq, hlt⟩

/-- Theorem 9 (Tiny-Chunk Alpha-Latency Explosion & Adaptive Pass-Q Dominance):
    (a) Splitting chunks `k`-times smaller (`M' = k * M`) multiplies total ring alpha-latency
        `M * (CP - 1) * L_layers * alpha` by exact factor `k`.
    (b) Adaptive ring traffic `min(b_kv * P, b_qo * C)` dominates both Pass-KV and Pass-Q,
        and strictly beats Pass-KV whenever `b_qo * C < b_kv * P`. -/
theorem tiny_chunk_alpha_latency_and_adaptive_pass_q
    (m k cp layers alpha b_kv P b_qo C : Nat)
    (hcross : b_qo * C < b_kv * P) :
    (k * m) * (cp - 1) * layers * alpha = k * (m * (cp - 1) * layers * alpha) ∧
    Nat.min (b_kv * P) (b_qo * C) ≤ b_kv * P ∧
    Nat.min (b_kv * P) (b_qo * C) ≤ b_qo * C ∧
    Nat.min (b_kv * P) (b_qo * C) < b_kv * P := by
  have hlat : (k * m) * (cp - 1) * layers * alpha = k * (m * (cp - 1) * layers * alpha) := by
    simp [Nat.mul_assoc]
  have hmin1 : Nat.min (b_kv * P) (b_qo * C) ≤ b_kv * P := Nat.min_le_left _ _
  have hmin2 : Nat.min (b_kv * P) (b_qo * C) ≤ b_qo * C := Nat.min_le_right _ _
  have hstrict : Nat.min (b_kv * P) (b_qo * C) < b_kv * P := by
    exact Nat.lt_of_le_of_lt hmin2 hcross
  exact ⟨hlat, hmin1, hmin2, hstrict⟩

end MillionTokenPrefillChunkCP
