/-
Machine-checked Lean 4 core proofs for `alphafold-triangle-attn-opt/` (Wave 23 / 7-Loop Ext 6/7).
Uses pure Lean 4.36.0 core (`Init`) only — zero external Mathlib, zero `sorry`, zero custom axioms.

Theorems proved (8 core theorems):
  1. `tri_attn_cubic_vs_quadratic_memory_separation`:
     For any `N >= 1, H >= 1` and tile sizes `b_r, b_c` with `b_r * b_c < N * N`,
     tiled online-softmax buffer `H * N * (b_r * b_c)` is strictly smaller than naive
     `H * N^3` logit materialization; and when `2 * b_r <= N` and `2 * b_c <= N`,
     the naive buffer is at least `4x` larger.
  2. `tri_attn_h100_oom_separation`:
     Concrete 80 GB H100 (`80_000_000_000` bytes) separation:
     - At `N = 1024, H = 4`, naive 4-tensor FP32 autograd Triangle Attention (`68.72 GB`)
       plus `12 GB` model/pair baseline exceeds `80 GB` (OOM).
     - At `N = 5120, H = 4`, even a single FP32 `[H, N, N, N]` tensor (`2,147.48 GB`)
       exceeds `26x` H100 HBM (`26 * 80 GB`).
     - By contrast, `FlashTri-DP-Chunk` at `N = 5120, c_z = 128, H = 4, d = 32, B_i = 64, B_r = 128, B_c = 32`
       plus `12 GB` baseline uses `<= 27 GB < 80 GB` (fits comfortably on a single H100!).
  3. `online_softmax_associative_invariance`:
     Exact algebraic invariance of chunked online-softmax merging: for any rescaled
     numerator/denominator states `(o1, l1)` and `(o2, l2)` with rescaling weights
     `a1, a2` and a third chunk `(o3, l3)` with `a3`, merging left-to-right
     (chunked online pass) yields the exact same scaled numerator and denominator as
     direct single-pass accumulation `(a1 * o1 + a2 * o2 + a3 * o3, a1 * l1 + a2 * l2 + a3 * l3)`.
  4. `bias_broadcast_hbm_read_amortization`:
     For axial chunk size `b_i >= 2` and `N >= 2, H >= 1`, broadcasting each loaded
     pair-bias tile across `b_i` axial rows strictly reduces total bias HBM reads
     from `N * (H * N * N)` to `((N + b_i - 1) / b_i) * (H * N * N)`.
  5. `fused_trimul_hbm_traffic_reduction`:
     For all `N >= 1, c >= 1`, `FusedTriMul-InPlace` (`4 * N^2 * c` element accesses)
     strictly reduces HBM traffic by at least `3x` (exact `14 / 4 = 3.5x`) compared
     to naive unfused Triangle Multiplicative Update (`14 * N^2 * c` accesses).
  6. `outer_product_mean_chunked_memory_reduction`:
     For `1 <= b_i < N` and `c_p >= 1`, row-chunked OuterProductMean (`b_i * N * c_p^2`)
     strictly reduces peak intermediate memory below unchunked (`N * N * c_p^2`), and
     at `N = 5120, c_p = 32, b_i = 80, e = 2` reduces OPM peak from `> 53 GB` to `< 1 GB`
     (exact `64x` reduction).
  7. `dap2d_strict_comm_reduction_over_dap1d`:
     For any 2D processor grid `P = p_r * p_c` with `p_r >= 2, p_c >= 2`, the 2D SUMMA
     communication factor `p_r + p_c - 2` is strictly smaller than the 1D AllGather
     factor `p_r * p_c - 1`. Moreover, for square grids `p_r = p_c = s >= 2`, the
     exact reduction identity `2 * (s * s - 1) = (s + 1) * (2 * s - 2)` holds
     (i.e. `V_1D / V_2D = (sqrt(P) + 1) / 2`).
  8. `roofline_arithmetic_intensity_lift`:
     If a fused chunked kernel preserves FLOPs `F > 0` while cutting HBM traffic by
     at least a factor `k >= 3` (`0 < k * b_fused <= b_naive`), then arithmetic
     intensity `F / b_fused` is lifted by at least `k`x (`k * F * b_fused <= F * b_naive`),
     strictly reducing memory-bound roofline latency when `b_fused < b_naive`.
-/

namespace AlphaFoldTriangleAttnOpt

/-- Helper lemma: Ceiling division by `b >= 2` is strictly smaller than `n` for `n >= 2`. -/
theorem ceil_div_lt_self
    (n b : Nat)
    (h_n : 2 ≤ n)
    (h_b : 2 ≤ b) :
    (n + b - 1) / b < n := by
  have h_pos : 0 < b := by omega
  rw [Nat.div_lt_iff_lt_mul h_pos]
  have h_nb : n + b ≤ n * b := by
    have h1 : 2 * (n - 2) ≤ (n - 2) * b := by
      have := Nat.mul_le_mul_left (n - 2) h_b
      omega
    have h2 : n * b = (n - 2) * b + 2 * b := by
      have hn : n = (n - 2) + 2 := by omega
      conv => lhs; rw [hn, Nat.add_mul]
    omega
  omega

/-- Theorem 1 (Exact O(N^3) vs O(N^2) Peak-Memory Separation):
    For `N >= 1, H >= 1` and tile sizes `b_r, b_c` with `b_r * b_c < N * N`,
    tiled attention buffer `H * N * (b_r * b_c)` is strictly less than naive
    `H * (N * N * N)`. Furthermore, if `2 * b_r <= N` and `2 * b_c <= N`,
    naive materialization is at least `4x` larger. -/
theorem tri_attn_cubic_vs_quadratic_memory_separation
    (N H b_r b_c : Nat)
    (h_N : 1 ≤ N)
    (h_H : 1 ≤ H)
    (h_tile_lt : b_r * b_c < N * N)
    (h_half_r : 2 * b_r ≤ N)
    (h_half_c : 2 * b_c ≤ N) :
    H * N * (b_r * b_c) < H * (N * N * N) ∧
    4 * (H * N * (b_r * b_c)) ≤ H * (N * N * N) := by
  have h_HN_pos : 0 < H * N := Nat.mul_pos h_H h_N
  have h_assoc : H * (N * N * N) = H * N * (N * N) := by
    rw [Nat.mul_assoc, Nat.mul_assoc]
  constructor
  · rw [h_assoc]
    exact Nat.mul_lt_mul_of_pos_left h_tile_lt h_HN_pos
  · have h_4tile : 4 * (b_r * b_c) ≤ N * N := by
      have h_mul := Nat.mul_le_mul h_half_r h_half_c
      have h_eq : (2 * b_r) * (2 * b_c) = 4 * (b_r * b_c) := by
        rw [Nat.mul_assoc, Nat.mul_left_comm b_r 2 b_c, ← Nat.mul_assoc 2 2, ← Nat.mul_assoc]
      omega
    rw [h_assoc]
    have h_step := Nat.mul_le_mul_left (H * N) h_4tile
    have h_comm : 4 * (H * N * (b_r * b_c)) = H * N * (4 * (b_r * b_c)) := by
      rw [Nat.mul_left_comm]
    omega

/-- Theorem 2 (Concrete H100-80GB OOM Separation at N=1024 and N=5120):
    On an 80 GB H100 (`80_000_000_000` bytes) with `12 GB` model/pair baseline:
    1. Naive 4-tensor FP32 autograd Triangle Attention at `N=1024, H=4` OOMs (`> 80 GB`).
    2. Even a single FP32 `[4, 5120, 5120, 5120]` tensor at `N=5120` exceeds `26x` H100 HBM.
    3. `FlashTri-DP-Chunk` at `N=5120, c_z=128, H=4, d=32, B_i=64, B_r=128, B_c=32`
       fits strictly inside `80 GB` (under `27 GB` total including `12 GB` baseline). -/
theorem tri_attn_h100_oom_separation :
    let h100_hbm : Nat := 80000000000
    let baseline : Nat := 12000000000
    let naive_1024 : Nat := 4 * 4 * (1024 * 1024 * 1024) * 4 + baseline
    let single_5120 : Nat := 4 * (5120 * 5120 * 5120) * 4
    let flashtri_5120 : Nat :=
      2 * (5120 * 5120 * 128 * 2)      -- input Z + output dZ (BF16)
      + (4 * 5120 * 5120 * 4)          -- FP32 pair bias
      + (5120 * 4 * 5120 * 4)          -- FP32 logsumexp for backward
      + (4 * 64 * 5120 * 4 * 32 * 2)   -- chunk Q,K,V,G (BF16)
      + (64 * 4 * 128 * 32 * 4)        -- tile buffer (FP32)
      + baseline
    h100_hbm < naive_1024 ∧
    26 * h100_hbm < single_5120 ∧
    flashtri_5120 < 27000000000 ∧
    flashtri_5120 < h100_hbm := by
  decide

/-- Online-softmax accumulator state `(o, l)` (unnormalized weighted value sum and denominator). -/
structure OnlineSoftmaxState where
  o : Int
  l : Int
deriving DecidableEq

/-- Combine two online-softmax chunk states with positive rescaling factors `a1, a2`. -/
def mergeOnline (a1 : Int) (s1 : OnlineSoftmaxState) (a2 : Int) (s2 : OnlineSoftmaxState) :
    OnlineSoftmaxState :=
  { o := a1 * s1.o + a2 * s2.o, l := a1 * s1.l + a2 * s2.l }

/-- Theorem 3 (Chunked Online-Softmax Associative Invariance):
    Merging three chunks sequentially left-to-right with relative rescaling factors
    `a1, a2` (into `m_12`) followed by `b12, a3` (into `m_123`) equals direct
    single-pass accumulation with global rescaling factors `(b12 * a1, b12 * a2, a3)`. -/
theorem online_softmax_associative_invariance
    (a1 a2 b12 a3 : Int)
    (s1 s2 s3 : OnlineSoftmaxState) :
    mergeOnline b12 (mergeOnline a1 s1 a2 s2) a3 s3 =
    { o := (b12 * a1) * s1.o + (b12 * a2) * s2.o + a3 * s3.o
    , l := (b12 * a1) * s1.l + (b12 * a2) * s2.l + a3 * s3.l } := by
  simp only [mergeOnline, Int.mul_add, Int.mul_assoc]

/-- Theorem 4 (Pair-Bias Broadcast HBM Read Amortization):
    Processing `b_i >= 2` axial rows simultaneously against each loaded 2D pair-bias
    tile strictly reduces pair-bias HBM reads from `N * (H * N^2)` to
    `ceil(N / b_i) * (H * N^2)` for all `N >= 2, H >= 1`. -/
theorem bias_broadcast_hbm_read_amortization
    (N H b_i : Nat)
    (h_N : 2 ≤ N)
    (h_H : 1 ≤ H)
    (h_bi : 2 ≤ b_i) :
    ((N + b_i - 1) / b_i) * (H * N * N) < N * (H * N * N) := by
  have h_lt : (N + b_i - 1) / b_i < N := ceil_div_lt_self N b_i h_N h_bi
  have h_pos : 0 < H * N * N := by
    have h_N_pos : 0 < N := by omega
    exact Nat.mul_pos (Nat.mul_pos h_H h_N_pos) h_N_pos
  exact Nat.mul_lt_mul_of_pos_right h_lt h_pos

/-- Theorem 5 (FusedTriMul-InPlace Strict >= 3x HBM Traffic Reduction):
    For all `N >= 1, c >= 1`, `FusedTriMul-InPlace` (`4 * N^2 * c` element accesses)
    strictly cuts HBM traffic by more than `3x` (exact `14 / 4 = 3.5x`) compared to
    naive unfused Triangle Multiplicative Update (`14 * N^2 * c` accesses). -/
theorem fused_trimul_hbm_traffic_reduction
    (N c : Nat)
    (h_N : 1 ≤ N)
    (h_c : 1 ≤ c) :
    3 * (4 * (N * N * c)) < 14 * (N * N * c) ∧
    2 * (14 * (N * N * c)) = 7 * (4 * (N * N * c)) := by
  have h_pos : 0 < N * N * c := Nat.mul_pos (Nat.mul_pos h_N h_N) h_c
  constructor
  · omega
  · omega

/-- Theorem 6 (Chunked OuterProductMean Memory Separation):
    For `1 <= b_i < N` and `c_p >= 1`, row-chunked OuterProductMean (`b_i * N * c_p^2`)
    strictly reduces peak intermediate memory below unchunked (`N^2 * c_p^2`).
    At `N = 5120, c_p = 32, b_i = 80` (BF16 = 2 bytes), unchunked exceeds `53 GB`
    while chunked is strictly under `1 GB` (exact `64x` reduction). -/
theorem outer_product_mean_chunked_memory_reduction
    (N b_i c_p : Nat)
    (h_bi_lt : b_i < N)
    (h_N : 1 ≤ N)
    (h_cp : 1 ≤ c_p) :
    b_i * (N * (c_p * c_p)) < N * (N * (c_p * c_p)) ∧
    53000000000 < 5120 * 5120 * (32 * 32) * 2 ∧
    80 * 5120 * (32 * 32) * 2 < 1000000000 ∧
    64 * (80 * 5120 * (32 * 32) * 2) = 5120 * 5120 * (32 * 32) * 2 := by
  have h_pos : 0 < N * (c_p * c_p) := Nat.mul_pos h_N (Nat.mul_pos h_cp h_cp)
  refine ⟨Nat.mul_lt_mul_of_pos_right h_bi_lt h_pos, ?_, ?_, ?_⟩
  · decide
  · decide
  · decide

/-- Theorem 7 (DAP-2D Strict Communication Reduction Over DAP-1D):
    For any 2D grid `P = p_r * p_c` with `p_r >= 2, p_c >= 2`, the 2D SUMMA
    per-GPU communication factor `(p_r + p_c - 2)` is strictly smaller than
    the 1D AllGather factor `(p_r * p_c - 1)`.
    For square grids `p_r = p_c = s >= 2`, the exact reduction ratio satisfies
    `2 * (s^2 - 1) = (s + 1) * (2 * s - 2)` (i.e., `V_1D / V_2D = (sqrt(P) + 1) / 2`). -/
theorem dap2d_strict_comm_reduction_over_dap1d
    (p_r p_c s : Nat)
    (h_pr : 2 ≤ p_r)
    (h_pc : 2 ≤ p_c)
    (h_s : 2 ≤ s) :
    p_r + p_c - 2 < p_r * p_c - 1 ∧
    2 * (s * s - 1) = (s + 1) * (2 * s - 2) := by
  constructor
  · have h_prod : (p_r - 1) * (p_c - 1) ≥ 1 := by
      have h1 : 1 ≤ p_r - 1 := by omega
      have h2 : 1 ≤ p_c - 1 := by omega
      exact Nat.mul_le_mul h1 h2
    have h_expand : p_r * p_c = (p_r - 1) * (p_c - 1) + p_r + p_c - 1 := by
      have hpr : p_r = (p_r - 1) + 1 := by omega
      have hpc : p_c = (p_c - 1) + 1 := by omega
      conv => lhs; rw [hpr, hpc, Nat.add_mul, Nat.mul_add, Nat.one_mul, Nat.mul_one]
      omega
    omega
  · have h_lhs : 2 * (s * s - 1) + 2 = 2 * (s * s) := by
      have h_ss : 1 ≤ s * s := Nat.mul_pos (by omega) (by omega)
      omega
    have h_rhs : (s + 1) * (2 * s - 2) + 2 = 2 * (s * s) := by
      have h_2s : 2 ≤ 2 * s := by omega
      have h_sub : (s + 1) * (2 * s - 2) + (s + 1) * 2 = (s + 1) * (2 * s) := by
        rw [← Nat.mul_add]
        have : (2 * s - 2) + 2 = 2 * s := by omega
        rw [this]
      have h_exp : (s + 1) * (2 * s) = 2 * (s * s) + 2 * s := by
        rw [Nat.add_mul, Nat.one_mul]
        rw [Nat.mul_left_comm s 2 s]
      omega
    omega

/-- Theorem 8 (HBM-Roofline Arithmetic-Intensity Lift):
    If a fused chunked kernel preserves FLOPs `F > 0` while cutting HBM traffic by
    at least a factor `k >= 3` (`0 < k * b_fused <= b_naive`), then the cross-multiplied
    arithmetic intensity inequality `k * (F * b_fused) <= F * b_naive` holds
    (i.e. `AI_fused >= k * AI_naive`), and `b_fused < b_naive` strictly reduces
    memory-bound roofline time. -/
theorem roofline_arithmetic_intensity_lift
    (F b_naive b_fused k : Nat)
    (h_F : 0 < F)
    (h_bf : 0 < b_fused)
    (h_k : 3 ≤ k)
    (h_red : k * b_fused ≤ b_naive) :
    k * (F * b_fused) ≤ F * b_naive ∧ F * b_fused < F * b_naive := by
  have h_lt : b_fused < b_naive := by
    have h1 : 1 * b_fused < k * b_fused := Nat.mul_lt_mul_of_pos_right (by omega) h_bf
    omega
  constructor
  · have h_mul := Nat.mul_le_mul_left F h_red
    have h_comm : k * (F * b_fused) = F * (k * b_fused) := by
      rw [Nat.mul_left_comm]
    omega
  · exact Nat.mul_lt_mul_of_pos_left h_lt h_F

end AlphaFoldTriangleAttnOpt
