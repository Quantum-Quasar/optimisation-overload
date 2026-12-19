/-
Machine-checked Lean 4 core proofs for `dynamic-token-merging-vit-video/`
(Wave 27: Ragged-Tensor Hardware-Aligned Dynamic Token Merging & Spatiotemporal Patch Routing
for Ultra-Long Video Transformers).
Uses pure Lean 4.36.0 core (`Init`) only — zero Mathlib, zero `sorry`, zero custom axioms.

Theorems proved (10 core theorems):
  1. `token_mass_conservation_merge`:
     Merging two token clusters of sizes `s_a` and `s_b` into one cluster of size `s_a + s_b`
     strictly conserves total represented token mass (`other + s_a + s_b = other + (s_a + s_b)`).
  2. `proportional_weight_exact_scaling`:
     Replacing `s` identical tokens of unnormalized attention weight `w > 0` with one merged
     token weighted by `s * w` preserves exact total mass `other + s * w`, whereas unweighted
     merging (`1 * w`) strictly under-weights whenever `s >= 2` (`other + w < other + s * w`).
  3. `tile_aligned_zero_tail_waste`:
     Quantizing surviving tokens to `n' = (n / T) * T` for tile size `T > 0` guarantees
     `n' % T = 0` (zero partial-tile tail waste), `n' <= n`, and rounding slack `n - n' < T`.
  4. `warp_lane_full_occupancy`:
     For warp size `W = 32` and Tensor Core tile `T = 64 = 2 * W`, any tile-aligned sequence
     length `n' = m * 64` is an exact multiple of `32` (`n' % 32 = 0`), yielding 0 inactive
     tail warp lanes.
  5. `quadratic_attention_flop_reduction`:
     If dynamic token merging reduces sequence length by factor `k >= 2` (`k * n' <= n`),
     then quadratic attention FLOPs `n'^2` are reduced by at least `k^2`
     (`k * k * (n' * n') <= n * n`).
  6. `padded_batch_quadratic_waste`:
     In a heterogeneous video batch where max surviving length `n_max` exceeds a clip's
     surviving length `n_clip` by factor `r >= 2` (`r * n_clip <= n_max`), dense zero-padding
     inflates that clip's quadratic attention cost by at least `r^2`
     (`r * r * (n_clip * n_clip) <= n_max * n_max`).
  7. `ragged_cu_seqlens_strict_savings`:
     Packing two clips of lengths `n1, n2` (`n1 < n2`) contiguously into a ragged `cu_seqlens`
     buffer (`n1 + n2`) strictly saves `n2 - n1 > 0` pad tokens compared to dense padding
     to `n2` (`2 * n2`).
  8. `motion_gate_partition_conservation`:
     Partitioning `N` video tokens into `n_fg` foreground tokens (preserved 100% intact) and
     `n_bg` background tokens (merged into `n_bg_m <= n_bg` tubes) conserves total original
     patch count `n_fg + n_bg = N` and bounds surviving count `n_fg + n_bg_m <= N`.
  9. `coalesced_vs_scattered_hbm_transactions`:
     Contiguous tile-aligned ragged loads issue `1` cache-line transaction per warp (`w_count`
     total), whereas scattered unaligned gather/scatter with `c >= 2` transactions per warp
     strictly amplifies HBM transactions by factor `c` (`w_count < c * w_count` for `w_count > 0`).
  10. `spatiotemporal_tube_compression_bound`:
      Merging `F >= 2` static frames of `P_bg >= 1` background patches into `1` temporal tube
      per patch reduces background tokens from `F * P_bg` to `P_bg`, strictly saving
      `(F - 1) * P_bg >= 1` tokens.
-/

namespace DynamicTokenMergingVitVideo

/-- Quantize token count `n` down to an exact multiple of Tensor Core tile size `T`. -/
def tileAlign (n T : Nat) : Nat :=
  (n / T) * T

/-- Theorem 1 (Token Mass Conservation Under Merge):
    Merging two clusters of sizes `s_a` and `s_b` into one cluster of size `s_a + s_b`
    strictly conserves total token mass across the sequence. -/
theorem token_mass_conservation_merge
    (other s_a s_b : Nat) :
    other + s_a + s_b = other + (s_a + s_b) := by
  omega

/-- Theorem 2 (Exact Proportional Attention Scaling vs Unweighted Under-Weighting):
    Weighting a merged cluster of `s` identical tokens by `s * w` preserves exact attention
    denominator `other + s * w`, whereas unweighted merging (`other + w`) strictly
    under-weights the cluster whenever `s >= 2` and `w > 0`. -/
theorem proportional_weight_exact_scaling
    (other s w : Nat)
    (hs : 2 ≤ s)
    (hw : 0 < w) :
    other + w < other + s * w ∧ (other + s * w) - (other + w) = (s - 1) * w := by
  have h_mul : 2 * w ≤ s * w := Nat.mul_le_mul_right w hs
  have h_diff : s * w = w + (s - 1) * w := by
    have hs1 : s = 1 + (s - 1) := by omega
    calc
      s * w = (1 + (s - 1)) * w := by rw [← hs1]
      _ = 1 * w + (s - 1) * w := Nat.add_mul 1 (s - 1) w
      _ = w + (s - 1) * w := by rw [Nat.one_mul]
  omega

/-- Theorem 3 (Tile-Aligned Quantization Guarantees Zero Tail Waste):
    For any tile size `T > 0`, `n' = (n / T) * T` is an exact multiple of `T`,
    satisfies `n' <= n`, and leaves bounded slack `n - n' < T`. -/
theorem tile_aligned_zero_tail_waste
    (n T : Nat)
    (hT : 0 < T) :
    tileAlign n T % T = 0 ∧ tileAlign n T ≤ n ∧ n - tileAlign n T < T := by
  unfold tileAlign
  have h_mod : ((n / T) * T) % T = 0 := Nat.mul_mod_left (n / T) T
  have h_div : T * (n / T) + n % T = n := Nat.div_add_mod n T
  have h_comm : (n / T) * T = T * (n / T) := Nat.mul_comm (n / T) T
  have h_rem : n % T < T := Nat.mod_lt n hT
  omega

/-- Theorem 4 (Warp-Lane Full Occupancy for T = 64 Tensor Core Tiles):
    Any sequence length aligned to `T = 64` (`m * 64`) is an exact multiple of warp size
    `W = 32`, yielding `0` inactive tail warp lanes. -/
theorem warp_lane_full_occupancy
    (m : Nat) :
    (m * 64) % 32 = 0 := by
  have h : m * 64 = (m * 2) * 32 := by omega
  rw [h]
  exact Nat.mul_mod_left (m * 2) 32

/-- Theorem 5 (Quadratic Attention FLOP Reduction from Token Merging):
    If token merging reduces length by factor `k` (`k * n' <= n`), then quadratic
    attention FLOPs `n'^2` are reduced by at least `k^2` (`k * k * (n' * n') <= n * n`). -/
theorem quadratic_attention_flop_reduction
    (k n' n : Nat)
    (h_red : k * n' ≤ n) :
    (k * k) * (n' * n') ≤ n * n := by
  have h_sq : (k * n') * (k * n') ≤ n * n := Nat.mul_le_mul h_red h_red
  have h_rearr : (k * k) * (n' * n') = (k * n') * (k * n') := by
    calc
      (k * k) * (n' * n') = k * (k * (n' * n')) := Nat.mul_assoc k k (n' * n')
      _ = k * ((k * n') * n') := by rw [← Nat.mul_assoc k n' n']
      _ = k * (n' * (k * n')) := by rw [Nat.mul_comm (k * n') n']
      _ = (k * n') * (k * n') := by rw [← Nat.mul_assoc k n' (k * n')]
  rw [h_rearr]
  exact h_sq

/-- Theorem 6 (Quadratic Waste of Dense Zero-Padding on Heterogeneous Video Batches):
    If max batch length `n_max` exceeds clip length `n_clip` by factor `r` (`r * n_clip <= n_max`),
    dense zero-padding inflates that clip's quadratic attention work by at least `r^2`. -/
theorem padded_batch_quadratic_waste
    (r n_clip n_max : Nat)
    (h_ratio : r * n_clip ≤ n_max) :
    (r * r) * (n_clip * n_clip) ≤ n_max * n_max :=
  quadratic_attention_flop_reduction r n_clip n_max h_ratio

/-- Theorem 7 (Ragged `cu_seqlens` Strict Padding Savings):
    Packing clips `n1 < n2` contiguously saves `n2 - n1 > 0` pad tokens relative to dense
    zero-padding to `n2`. -/
theorem ragged_cu_seqlens_strict_savings
    (n1 n2 : Nat)
    (h_lt : n1 < n2) :
    n1 + n2 < 2 * n2 ∧ (2 * n2) - (n1 + n2) = n2 - n1 ∧ 0 < n2 - n1 := by
  omega

/-- Theorem 8 (Motion-Gated Spatiotemporal Partition Conservation):
    Partitioning `N = n_fg + n_bg` tokens into lossless foreground `n_fg` and merged
    background `n_bg_m <= n_bg` preserves all foreground tokens and reduces total tokens
    by `n_bg - n_bg_m`. -/
theorem motion_gate_partition_conservation
    (n_fg n_bg n_bg_m : Nat)
    (h_merge : n_bg_m ≤ n_bg) :
    (n_fg + n_bg_m) + (n_bg - n_bg_m) = n_fg + n_bg ∧ n_fg + n_bg_m ≤ n_fg + n_bg := by
  omega

/-- Theorem 9 (Coalesced Ragged Loads vs Scattered Unaligned HBM Transactions):
    When scattered indirect gather/scatter incurs `c >= 2` cache-line transactions per warp
    vs `1` coalesced transaction per warp for contiguous ragged packing, HBM transactions
    strictly increase for any `w_count > 0` warps. -/
theorem coalesced_vs_scattered_hbm_transactions
    (w_count c : Nat)
    (hw : 0 < w_count)
    (hc : 2 ≤ c) :
    w_count < c * w_count ∧ w_count + (c - 1) * w_count = c * w_count := by
  have h1 : 2 * w_count ≤ c * w_count := Nat.mul_le_mul_right w_count hc
  have h2 : w_count + (c - 1) * w_count = c * w_count := by
    have hc1 : c = 1 + (c - 1) := by omega
    calc
      w_count + (c - 1) * w_count = 1 * w_count + (c - 1) * w_count := by rw [Nat.one_mul]
      _ = (1 + (c - 1)) * w_count := (Nat.add_mul 1 (c - 1) w_count).symm
      _ = c * w_count := by rw [← hc1]
  omega

/-- Theorem 10 (Spatiotemporal Static Tube Compression Bound):
    Merging `F >= 2` static frames of `P_bg >= 1` background patches into `1` temporal tube
    per patch saves `(F - 1) * P_bg >= 1` tokens. -/
theorem spatiotemporal_tube_compression_bound
    (F P_bg : Nat)
    (hF : 2 ≤ F)
    (hP : 1 ≤ P_bg) :
    P_bg + (F - 1) * P_bg = F * P_bg ∧ 1 ≤ (F - 1) * P_bg := by
  have h_eq : P_bg + (F - 1) * P_bg = F * P_bg := by
    have hF1 : F = 1 + (F - 1) := by omega
    calc
      P_bg + (F - 1) * P_bg = 1 * P_bg + (F - 1) * P_bg := by rw [Nat.one_mul]
      _ = (1 + (F - 1)) * P_bg := (Nat.add_mul 1 (F - 1) P_bg).symm
      _ = F * P_bg := by rw [← hF1]
  have h_pos : 1 ≤ (F - 1) * P_bg := by
    have h1 : 1 ≤ F - 1 := by omega
    exact Nat.mul_le_mul h1 hP
  exact ⟨h_eq, h_pos⟩

/-- Calibrated Concrete Witness (Ultra-Long 128-Frame Video, 256 patches/frame = 32,768 tokens):
    Tile-aligned 4x merging reduces 32,768 -> 8,192 tokens (`8192 % 64 = 0`, `8192 % 32 = 0`),
    cutting quadratic attention FLOPs by exact 16x (`16 * 8192^2 = 32768^2`). -/
theorem calibrated_video_tome_witness :
    tileAlign 8192 64 = 8192 ∧
    8192 % 32 = 0 ∧
    16 * (8192 * 8192) = 32768 * 32768 := by
  unfold tileAlign
  omega

end DynamicTokenMergingVitVideo
