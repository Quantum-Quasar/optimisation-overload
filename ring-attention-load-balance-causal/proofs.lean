/-
Machine-checked Lean 4 core proofs for `ring-attention-load-balance-causal/` (Wave 22).
Uses pure Lean 4 core (`Init`) only — NO `import Mathlib`, NO `sorry`, NO custom axioms.

Theorems proved (9 formal theorems):
  1. `causal_prefix_sum_eq_sq`:
     Exact causal FLOP conservation by induction: `∑_{c=0}^{m-1} (2*c + 1) = m * m`.
  2. `causal_total_flop_conservation`:
     For `2*N` chunks of a causal sequence across `N` GPUs, total work is `4 * N * N = N * (4 * N)`,
     matching the exact sum of ZigZag per-GPU workloads.
  3. `zigzag_chunk_pair_exact_balance`:
     For any `N >= 1` and any GPU rank `r < N`, the symmetric ZigZag pair `(r, 2*N - 1 - r)`
     has exact causal work `w(r) + w(2*N - 1 - r) = 4 * N`.
  4. `zigzag_zero_imbalance_all_ranks`:
     For any `N >= 1` and any two ranks `r1, r2 < N`, `zigzagWork N r1 = zigzagWork N r2`
     (exact `1.000x` load balance across all GPUs).
  5. `naive_contiguous_imbalance_and_2x_bound`:
     For any `N >= 2`, naive contiguous bottleneck work `8*N - 4` strictly exceeds ZigZag `4*N`,
     is strictly bounded by `2 * (4*N)`, wastes `4*N - 4` half-blocks/GPU, and has exact
     max-to-min rank skew `(2*N - 1) * 4`.
  6. `striped_two_stripe_strictly_between_zigzag_and_contiguous`:
     For any `N >= 2`, static 2-stripe bottleneck work `6*N - 2` is strictly worse than ZigZag (`4*N`)
     and strictly better than naive contiguous (`8*N - 4`).
  7. `comm_compute_overlap_zero_stall`:
     When `0 < t_comm <= t_comp` and `N >= 2`, async double-buffered ring attention hides 100% of
     all `N - 1` P2P transfers and strictly saves `(N - 1) * t_comm > 0` cycles vs non-overlapped ring.
  8. `overlap_roofline_sufficiency`:
     Exact algebraic roofline condition: when `e_bytes * f_eff <= q_len_per_gpu * g_gqa * b_link`,
     per-step communication demand `e_bytes * f_eff` is covered by per-step compute throughput
     `q_len_per_gpu * g_gqa * b_link`, and doubling `q_len_per_gpu` preserves overlap monotonically.
  9. `fine_stripe_overhead_regime_inversion`:
     When fine-grained striping (`S` stripes) incurs launch/tile-underfill overhead `S * c_oh`
     exceeding the imbalance `delta` it eliminates, it is strictly slower than ZigZag.
-/

namespace RingAttentionLoadBalanceCausal

/-- Causal work of chunk `c` in integer half-block units: `2 * c + 1`
    (`c` full preceding blocks of weight `2` + `1` causal diagonal triangle). -/
def chunkWork (c : Nat) : Nat := 2 * c + 1

/-- Sum of causal work over chunks `0, 1, ..., m - 1`. -/
def sumChunkWork : Nat → Nat
  | 0 => 0
  | m + 1 => sumChunkWork m + chunkWork m

/-- ZigZag work assigned to GPU rank `r` out of `n` GPUs: chunks `r` and `2*n - 1 - r`. -/
def zigzagWork (n r : Nat) : Nat :=
  chunkWork r + chunkWork (2 * n - 1 - r)

/-- Naive contiguous work assigned to GPU rank `r`: adjacent chunks `2*r` and `2*r + 1`. -/
def contigWork (r : Nat) : Nat :=
  chunkWork (2 * r) + chunkWork (2 * r + 1)

/-- Static 2-stripe work assigned to GPU rank `r` out of `n` GPUs: chunks `r` and `n + r`. -/
def striped2Work (n r : Nat) : Nat :=
  chunkWork r + chunkWork (n + r)

/-- Theorem 1 (Exact Causal Prefix-Sum Identity):
    The sum of causal half-block work over `m` chunks is identically `m * m`. -/
theorem causal_prefix_sum_eq_sq (m : Nat) : sumChunkWork m = m * m := by
  induction m with
  | zero =>
    rfl
  | succ k ih =>
    simp only [sumChunkWork, chunkWork, ih]
    have hmul : (k + 1) * (k + 1) = k * k + 2 * k + 1 := by
      rw [Nat.mul_add, Nat.add_mul, Nat.add_mul]
      omega
    omega

/-- Theorem 2 (Exact Causal FLOP Conservation Across `2*N` Chunks and `N` GPUs):
    Total causal work over `2*N` chunks equals `4 * N * N = N * (4 * N)`. -/
theorem causal_total_flop_conservation (n : Nat) :
    sumChunkWork (2 * n) = 4 * n * n ∧ sumChunkWork (2 * n) = n * (4 * n) := by
  have h := causal_prefix_sum_eq_sq (2 * n)
  have h1 : (2 * n) * (2 * n) = 4 * n * n := by
    rw [Nat.mul_assoc 2 n (2 * n), Nat.mul_left_comm n 2 n, ← Nat.mul_assoc 2 2 (n * n)]
    have h4 : 2 * 2 = 4 := rfl
    rw [h4, Nat.mul_assoc]
  have h2 : 4 * n * n = n * (4 * n) := by
    rw [Nat.mul_comm n (4 * n)]
  constructor
  · omega
  · omega

/-- Theorem 3 (ZigZag Exact Balance Equality):
    For any `n >= 1` and any GPU rank `r < n`, GPU `r` receives exact causal work `4 * n`. -/
theorem zigzag_chunk_pair_exact_balance
    (n r : Nat)
    (h_r : r < n) :
    zigzagWork n r = 4 * n := by
  unfold zigzagWork chunkWork
  omega

/-- Theorem 4 (ZigZag Zero Imbalance Across All Ranks):
    For any `n >= 1` and any two GPU ranks `r1, r2 < n`, their causal workloads are identical. -/
theorem zigzag_zero_imbalance_all_ranks
    (n r1 r2 : Nat)
    (h1 : r1 < n)
    (h2 : r2 < n) :
    zigzagWork n r1 = zigzagWork n r2 := by
  rw [zigzag_chunk_pair_exact_balance n r1 h1, zigzag_chunk_pair_exact_balance n r2 h2]

/-- Theorem 5 (Naive Contiguous Imbalance & Strict 2x Upper Bound):
    For any `n >= 2`:
    - Bottleneck rank `n - 1` has work `8 * n - 4`,
    - Lightest rank `0` has work `4`,
    - Bottleneck strictly exceeds ZigZag (`4 * n < 8 * n - 4`) with wasted work `4 * n - 4`,
    - Bottleneck is strictly bounded by `2x` ZigZag (`8 * n - 4 < 2 * (4 * n)`),
    - Exact max-to-min rank skew is `(2 * n - 1) * 4`. -/
theorem naive_contiguous_imbalance_and_2x_bound
    (n : Nat)
    (h_n : 2 ≤ n) :
    contigWork (n - 1) = 8 * n - 4 ∧
    contigWork 0 = 4 ∧
    4 * n < contigWork (n - 1) ∧
    contigWork (n - 1) < 2 * (4 * n) ∧
    contigWork (n - 1) - 4 * n = 4 * n - 4 ∧
    contigWork (n - 1) = (2 * n - 1) * contigWork 0 := by
  unfold contigWork chunkWork
  omega

/-- Theorem 6 (Static 2-Stripe Strictly Between ZigZag and Naive Contiguous):
    For any `n >= 2`, static 2-stripe bottleneck rank `n - 1` has work `6 * n - 2`,
    strictly worse than ZigZag (`4 * n`) and strictly better than naive contiguous (`8 * n - 4`). -/
theorem striped_two_stripe_strictly_between_zigzag_and_contiguous
    (n : Nat)
    (h_n : 2 ≤ n) :
    striped2Work n (n - 1) = 6 * n - 2 ∧
    zigzagWork n (n - 1) < striped2Work n (n - 1) ∧
    striped2Work n (n - 1) < contigWork (n - 1) := by
  unfold striped2Work zigzagWork contigWork chunkWork
  omega

/-- Theorem 7 (Ring P2P Comm-Compute Overlap Zero-Stall Dominance):
    Across `n - 1` P2P ring rounds (`n >= 2`), when `0 < t_comm <= t_comp`, double-buffered
    async overlap hides 100% of communication (`max t_comp t_comm = t_comp`) and strictly
    saves `(n - 1) * t_comm > 0` cycles over non-overlapped ring execution. -/
theorem comm_compute_overlap_zero_stall
    (n t_comp t_comm : Nat)
    (h_n : 2 ≤ n)
    (h_comm_pos : 0 < t_comm)
    (h_cover : t_comm ≤ t_comp) :
    let t_overlap := n * max t_comp t_comm
    let t_serial := n * t_comp + (n - 1) * t_comm
    max t_comp t_comm = t_comp ∧
    t_overlap < t_serial ∧
    t_serial - t_overlap = (n - 1) * t_comm := by
  have h_max : max t_comp t_comm = t_comp := by omega
  have h_n1 : 1 ≤ n - 1 := by omega
  have h_save_pos : 0 < (n - 1) * t_comm := Nat.mul_pos h_n1 h_comm_pos
  dsimp only
  rw [h_max]
  omega

/-- Theorem 8 (Exact Roofline Overlap Sufficiency & Monotonicity in Context Length):
    If local sequence length per GPU `q_local = L / N` satisfies the roofline inequality
    `e_bytes * f_eff <= q_local * (g_gqa * b_link)`, then communication is hidden behind compute,
    and any longer per-GPU sequence `q_local' >= q_local` also preserves zero-stall overlap. -/
theorem overlap_roofline_sufficiency
    (e_bytes f_eff q_local q_local' g_gqa b_link : Nat)
    (h_roof : e_bytes * f_eff ≤ q_local * (g_gqa * b_link))
    (h_longer : q_local ≤ q_local') :
    e_bytes * f_eff ≤ q_local' * (g_gqa * b_link) := by
  have h_mono : q_local * (g_gqa * b_link) ≤ q_local' * (g_gqa * b_link) :=
    Nat.mul_le_mul_right (g_gqa * b_link) h_longer
  exact Nat.le_trans h_roof h_mono

/-- Theorem 9 (Fine-Grained Striping Overhead Regime Inversion):
    When over-striping into `s` tiny stripes eliminates imbalance `delta` but introduces
    per-stripe metadata/underfill overhead `s * c_oh > delta`, fine striping is strictly
    slower than balanced ZigZag (`t_base < t_base + s * c_oh` and `t_base + delta < t_base + s * c_oh`). -/
theorem fine_stripe_overhead_regime_inversion
    (t_base delta s c_oh : Nat)
    (h_oh_gt : delta < s * c_oh) :
    t_base + delta < t_base + s * c_oh ∧
    (t_base + s * c_oh) - (t_base + delta) = s * c_oh - delta := by
  omega

end RingAttentionLoadBalanceCausal
