/-
  Machine-Checked Pure Lean 4.36.0 Core Proofs (`Init` only, zero Mathlib,
  zero `sorry`, zero custom axioms) for:

    4D Gaussian Splatting (4DGS) Tile-Sorting, Temporal Pruning,
    Spherical-Harmonics Bandwidth Bounds & Warp-Balanced Tile Splitting

  Theorems:
    1. `transmittance_step_le`            : Single-splat transmittance monotonicity
    2. `transmittance_list_monotone`      : Multi-splat transmittance monotonicity
    3. `early_termination_tail_error_bound`: Exact telescoping transmittance early-exit error bound
    4. `porter_duff_assoc`                : Exact associativity of depth-chunked Porter-Duff `(C, T)` composition
    5. `split_sort_traffic_identity`      : Exact static/dynamic split radix-sort HBM traffic savings
    6. `split_sort_crossover_iff`         : Exact dynamic-fraction crossover `M_dyn ≤ (P - 1) * M_stat`
    7. `sh_adaptive_compression_bound`    : Universal ≥3.2x SH byte compression & 32x sub-pixel compression
    8. `tile_split_chunk_cover`           : Exact ceiling chunk coverage `L ≤ B * τ`
    9. `tile_split_makespan_upper_bound`  : Graham list-scheduling makespan bound `S * M_max ≤ W + (S - 1) * τ`
-/

namespace FourDGS

/-! ### 1. Transmittance Monotonicity & Certified Early-Termination Error Bound -/

/-- Fixed-point transmittance update: `T_next = (T * (Q - a)) / Q` for scale `Q > 0`. -/
def nextTransmittance (Q T a : Nat) : Nat :=
  (T * (Q - a)) / Q

/-- Transmittance remaining after compositing a list of splat opacities `alphas`. -/
def transmittanceAfter (Q T : Nat) : List Nat → Nat
  | [] => T
  | a :: rest => transmittanceAfter Q (nextTransmittance Q T a) rest

/-- Tail color contribution accumulated over remaining splats `(a, c)` in fixed-point. -/
def tailColorSum (Q T : Nat) : List (Nat × Nat) → Nat
  | [] => 0
  | (a, c) :: rest =>
      let w := (T * a) / Q
      let tNext := nextTransmittance Q T a
      w * c + tailColorSum Q tNext rest

/-- Helper: `⌊x / Q⌋ + ⌊y / Q⌋ ≤ ⌊(x + y) / Q⌋` for all `x y Q : Nat`. -/
private theorem nat_div_add_le (x y Q : Nat) (hQ : 0 < Q) :
    x / Q + y / Q ≤ (x + y) / Q := by
  have hx : x / Q * Q ≤ x := Nat.div_mul_le_self x Q
  have hy : y / Q * Q ≤ y := Nat.div_mul_le_self y Q
  have hsum : (x / Q + y / Q) * Q ≤ x + y := by
    rw [Nat.add_mul]
    exact Nat.add_le_add hx hy
  exact (Nat.le_div_iff_mul_le hQ).mpr hsum

/-- Theorem 1: Single-splat transmittance is monotonically non-increasing. -/
theorem transmittance_step_le (Q T a : Nat) (hQ : 0 < Q) :
    nextTransmittance Q T a ≤ T := by
  unfold nextTransmittance
  have h1 : Q - a ≤ Q := Nat.sub_le Q a
  have h2 : T * (Q - a) ≤ T * Q := Nat.mul_le_mul_left T h1
  have h3 : (T * (Q - a)) / Q ≤ (T * Q) / Q := Nat.div_le_div_right h2
  rw [Nat.mul_div_cancel T hQ] at h3
  exact h3

/-- Theorem 2: Multi-splat transmittance over any sequence of splats is monotonically non-increasing. -/
theorem transmittance_list_monotone (Q T : Nat) (hQ : 0 < Q) (alphas : List Nat) :
    transmittanceAfter Q T alphas ≤ T := by
  induction alphas generalizing T with
  | nil =>
      simp [transmittanceAfter]
  | cons a rest ih =>
      simp only [transmittanceAfter]
      exact Nat.le_trans (ih (nextTransmittance Q T a)) (transmittance_step_le Q T a hQ)

/-- Helper: Fixed-point alpha weight plus next transmittance never exceeds current transmittance. -/
private theorem weight_add_next_le (Q T a : Nat) (hQ : 0 < Q) (ha : a ≤ Q) :
    (T * a) / Q + nextTransmittance Q T a ≤ T := by
  unfold nextTransmittance
  have h1 := nat_div_add_le (T * a) (T * (Q - a)) Q hQ
  have h2 : T * a + T * (Q - a) = T * Q := by
    rw [← Nat.mul_add, Nat.add_sub_of_le ha]
  rw [h2, Nat.mul_div_cancel T hQ] at h1
  exact h1

/-- Theorem 3 (Exact Early-Termination Error Bound):
    For any remaining tail of splats with opacities `a ≤ Q` and channel colors `c ≤ C_max`,
    the omitted tail color contribution is strictly bounded by `T_k * C_max`.
    Hence stopping when `T_k ≤ ε` guarantees per-channel error `≤ ε * C_max`. -/
theorem early_termination_tail_error_bound
    (Q T_k C_max : Nat) (hQ : 0 < Q)
    (tail : List (Nat × Nat))
    (h_valid : ∀ p ∈ tail, p.1 ≤ Q ∧ p.2 ≤ C_max) :
    tailColorSum Q T_k tail ≤ T_k * C_max := by
  induction tail generalizing T_k with
  | nil =>
      simp [tailColorSum]
  | cons hd rest ih =>
      rcases hd with ⟨a, c⟩
      have h_hd : a ≤ Q ∧ c ≤ C_max := h_valid (a, c) (List.Mem.head rest)
      have h_rest : ∀ p ∈ rest, p.1 ≤ Q ∧ p.2 ≤ C_max := fun p hp =>
        h_valid p (List.Mem.tail (a, c) hp)
      simp only [tailColorSum]
      have h_ih : tailColorSum Q (nextTransmittance Q T_k a) rest ≤
          nextTransmittance Q T_k a * C_max := ih (nextTransmittance Q T_k a) h_rest
      have h_c : (T_k * a) / Q * c ≤ (T_k * a) / Q * C_max :=
        Nat.mul_le_mul_left ((T_k * a) / Q) h_hd.2
      have h_step : (T_k * a) / Q * c + tailColorSum Q (nextTransmittance Q T_k a) rest ≤
          ((T_k * a) / Q + nextTransmittance Q T_k a) * C_max := by
        rw [Nat.add_mul]
        exact Nat.add_le_add h_c h_ih
      have h_wt := weight_add_next_le Q T_k a hQ h_hd.1
      exact Nat.le_trans h_step (Nat.mul_le_mul_right C_max h_wt)

/-- Corollary 3b: If `T_k ≤ eps`, then the omitted tail color error is `≤ eps * C_max`. -/
theorem early_termination_eps_corollary
    (Q T_k eps C_max : Nat) (hQ : 0 < Q) (h_eps : T_k ≤ eps)
    (tail : List (Nat × Nat))
    (h_valid : ∀ p ∈ tail, p.1 ≤ Q ∧ p.2 ≤ C_max) :
    tailColorSum Q T_k tail ≤ eps * C_max := by
  exact Nat.le_trans
    (early_termination_tail_error_bound Q T_k C_max hQ tail h_valid)
    (Nat.mul_le_mul_right C_max h_eps)


/-! ### 2. Exact Associativity of Depth-Chunked Porter-Duff Composition -/

/-- Exact algebraic state `(C, T)` for a depth chunk in tile splitting. -/
structure PorterDuffState where
  color : Nat
  trans : Nat
  deriving Repr, DecidableEq

/-- Associative Porter-Duff over-operator: `(C1, T1) ∘ (C2, T2) = (C1 + T1 * C2, T1 * T2)`. -/
def composePD (a b : PorterDuffState) : PorterDuffState :=
  ⟨a.color + a.trans * b.color, a.trans * b.trans⟩

/-- Theorem 4: Depth-chunked Porter-Duff tile composition is strictly associative,
    guaranteeing exact equivalence between serial rasterization and parallel depth-chunk splits. -/
theorem porter_duff_assoc (a b c : PorterDuffState) :
    composePD (composePD a b) c = composePD a (composePD b c) := by
  unfold composePD
  have hc : (a.color + a.trans * b.color) + (a.trans * b.trans) * c.color =
      a.color + a.trans * (b.color + b.trans * c.color) := by
    rw [Nat.mul_add, Nat.mul_assoc, Nat.add_assoc]
  have ht : (a.trans * b.trans) * c.trans = a.trans * (b.trans * c.trans) :=
    Nat.mul_assoc a.trans b.trans c.trans
  simp [hc, ht]


/-! ### 3. Static/Dynamic Split Radix-Sort HBM Traffic & Crossover Bounds -/

/-- Total key-value pair transfers (reads + writes) for naive `P`-pass radix sort. -/
def fullSortTraffic (P M_stat M_dyn : Nat) : Nat :=
  2 * P * (M_stat + M_dyn)

/-- Total key-value pair transfers for cached static + `P`-pass dynamic sort + 1-pass merge. -/
def splitSortTraffic (P M_stat M_dyn : Nat) : Nat :=
  2 * P * M_dyn + 2 * (M_stat + M_dyn)

private theorem two_P_stat_decomp (P M_stat : Nat) (hP : 1 ≤ P) :
    2 * P * M_stat = 2 * (P - 1) * M_stat + 2 * M_stat := by
  have h1 : P = (P - 1) + 1 := (Nat.sub_add_cancel hP).symm
  calc
    2 * P * M_stat = 2 * ((P - 1) + 1) * M_stat := by rw [← h1]
    _ = (2 * (P - 1) + 2 * 1) * M_stat := by rw [Nat.mul_add]
    _ = 2 * (P - 1) * M_stat + 2 * 1 * M_stat := by rw [Nat.add_mul]
    _ = 2 * (P - 1) * M_stat + 2 * M_stat := by rw [Nat.mul_one]

/-- Theorem 5: Exact HBM traffic identity between full radix sort and static/dynamic split sort. -/
theorem split_sort_traffic_identity (P M_stat M_dyn : Nat) (hP : 1 ≤ P) :
    fullSortTraffic P M_stat M_dyn + 2 * M_dyn =
      splitSortTraffic P M_stat M_dyn + 2 * (P - 1) * M_stat := by
  unfold fullSortTraffic splitSortTraffic
  rw [Nat.mul_add (2 * P) M_stat M_dyn, Nat.mul_add 2 M_stat M_dyn, two_P_stat_decomp P M_stat hP]
  omega

/-- Theorem 6 (Exact Crossover Condition):
    Static/dynamic split sort + linear merge moves strictly fewer or equal HBM bytes than
    full per-frame `P`-pass radix sort if and only if `M_dyn ≤ (P - 1) * M_stat`
    (equivalently `f_dyn ≤ (P - 1) / P`; for `P = 6`, `f_dyn ≤ 5/6 = 83.33%`). -/
theorem split_sort_crossover_iff (P M_stat M_dyn : Nat) (hP : 1 ≤ P) :
    splitSortTraffic P M_stat M_dyn ≤ fullSortTraffic P M_stat M_dyn ↔
      M_dyn ≤ (P - 1) * M_stat := by
  unfold splitSortTraffic fullSortTraffic
  rw [Nat.mul_add (2 * P) M_stat M_dyn, Nat.mul_add 2 M_stat M_dyn, two_P_stat_decomp P M_stat hP]
  constructor
  · intro h
    have h2 : 2 * M_dyn ≤ 2 * (P - 1) * M_stat := by omega
    have h3 : 2 * M_dyn ≤ 2 * ((P - 1) * M_stat) := by
      rwa [Nat.mul_assoc] at h2
    omega
  · intro h
    have h2 : 2 * M_dyn ≤ 2 * ((P - 1) * M_stat) := Nat.mul_le_mul_left 2 h
    have h3 : 2 * M_dyn ≤ 2 * (P - 1) * M_stat := by
      rwa [← Nat.mul_assoc] at h2
    omega


/-! ### 4. Spherical Harmonics (SH) Byte-Footprint Compression Bounds -/

/-- Full FP32 degree-3 SH byte footprint for `N` splats (`48 floats * 4 B = 192 B/splat`). -/
def shFp32Bytes (N : Nat) : Nat :=
  192 * N

/-- Adaptive mixed-precision SH byte footprint for mixture `(n0, n1, n2, n3)`. -/
def shAdaptiveBytes (n0 n1 n2 n3 : Nat) : Nat :=
  6 * n0 + 12 * n1 + 36 * n2 + 60 * n3

/-- Theorem 7a (Universal Worst-Case SH Compression ≥ 3.2x):
    For ANY degree distribution `(n0, n1, n2, n3)`, adaptive SH storage satisfies
    `16 * shAdaptiveBytes ≤ 5 * shFp32Bytes` (i.e., at least `16/5 = 3.2x` compression). -/
theorem sh_adaptive_compression_bound (n0 n1 n2 n3 : Nat) :
    16 * shAdaptiveBytes n0 n1 n2 n3 ≤ 5 * shFp32Bytes (n0 + n1 + n2 + n3) := by
  unfold shAdaptiveBytes shFp32Bytes
  omega

/-- Theorem 7b (Exact 32x Compression on Sub-Pixel Degree-0 Splats):
    For distant/sub-pixel splats assigned degree-0 FP16 (`6 B`), footprint is exactly `32x` smaller. -/
theorem sh_subpixel_32x_compression (N : Nat) :
    32 * shAdaptiveBytes N 0 0 0 = shFp32Bytes N := by
  unfold shAdaptiveBytes shFp32Bytes
  omega


/-! ### 5. Warp-Balanced Tile-Splitting & Makespan Upper Bound -/

/-- Ceiling chunk count `B = ceil(L / τ)` for tile load `L` and chunk cap `τ > 0`. -/
def chunkCount (L tau : Nat) : Nat :=
  (L + tau - 1) / tau

/-- Theorem 8: Splitting a heavy tile of load `L` into `B = ceil(L / τ)` chunks covers `L`. -/
theorem tile_split_chunk_cover (L tau : Nat) (htau : 0 < tau) :
    L ≤ chunkCount L tau * tau := by
  unfold chunkCount
  have h1 : (L + tau - 1) % tau < tau := Nat.mod_lt (L + tau - 1) htau
  have h2 : tau * ((L + tau - 1) / tau) + (L + tau - 1) % tau = L + tau - 1 :=
    Nat.div_add_mod (L + tau - 1) tau
  rw [Nat.mul_comm] at h2
  omega

/-- Theorem 9 (Graham List-Scheduling Makespan Upper Bound for Split Tiles):
    Suppose `S > 0` SMs execute split depth-chunks each of size `≤ τ`, with total work `W`.
    If the bottleneck SM reaches makespan `M_max = start + last` where `last ≤ τ` was
    greedily assigned to the least-loaded SM (so all `S` SMs had load `≥ start`, giving
    `S * start + last ≤ W`), then:
      `S * M_max ≤ W + (S - 1) * τ`
    (equivalently `M_max ≤ W / S + τ`, eliminating arbitrary foreground tile skew). -/
theorem tile_split_makespan_upper_bound
    (S W start last tau : Nat)
    (hS : 1 ≤ S)
    (h_last : last ≤ tau)
    (h_greedy : S * start + last ≤ W) :
    S * (start + last) ≤ W + (S - 1) * tau := by
  have h_expand : S * (start + last) = S * start + S * last := Nat.mul_add S start last
  have h_split : S * last = last + (S - 1) * last := by
    have h1 : S = 1 + (S - 1) := by omega
    calc
      S * last = (1 + (S - 1)) * last := by rw [← h1]
      _ = 1 * last + (S - 1) * last := by rw [Nat.add_mul]
      _ = last + (S - 1) * last := by rw [Nat.one_mul]
  have h_bound : (S - 1) * last ≤ (S - 1) * tau := Nat.mul_le_mul_left (S - 1) h_last
  rw [h_expand, h_split]
  omega

end FourDGS
