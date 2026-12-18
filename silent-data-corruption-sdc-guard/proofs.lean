/-
  silent-data-corruption-sdc-guard/proofs.lean

  Machine-checked pure Lean 4.36.0 core proofs (Init only, zero Mathlib,
  0 sorry, 0 custom axioms) for Wave 22 (Reliability & Fault Tolerance Frontiers):
  Low-Overhead Algorithm-Based Fault Tolerance (ABFT) Checksums for FP8/FP4
  Tensor Core GEMMs Against Silent Data Corruption (SDC) Bit-Flips.
-/

namespace SDCGuardABFT

-- ============================================================================
-- Section 1: Exact FLOP Complexity & O(1/N) Overhead vs 2x DMR
-- ============================================================================

/-- Standard GEMM C = A * B (M x K times K x N) multiply-add FLOP count: 2*M*N*K. -/
def gemmFlops (M N K : Nat) : Nat := 2 * M * N * K

/-- Dual Modular Redundancy (DMR) extra FLOPs: full second GEMM = 2*M*N*K (100% overhead). -/
def dmrExtraFlops (M N K : Nat) : Nat := 2 * M * N * K

/-- RandProj-FP32-ABFT extra FLOPs for r sketch rows:
    P = U*A (2*r*M*K), S_ref = P*B (2*r*K*N), S_obs = U*C (2*r*M*N). -/
def abftFlops (M N K r : Nat) : Nat := 2 * r * (M * K + K * N + M * N)

/-- Block-tiled TileGuard-ABFT extra FLOPs with T tiles along M (tile height B_M, M = T*B_M):
    U_t * A_t (2*r*M*K total), P_t * B (2*r*T*K*N total), U_t * C_t (2*r*M*N total). -/
def tiledAbftFlops (M N K r T : Nat) : Nat := 2 * r * (M * K + T * K * N + M * N)

/-- Theorem 1: Exact O(1/N) relative FLOP overhead for square N x N GEMMs.
    N * abftFlops(N, N, N, r) = 3 * r * gemmFlops(N, N, N),
    i.e., abftFlops / gemmFlops = 3r / N. -/
theorem abft_overhead_exact_inv_n (N r : Nat) :
    N * abftFlops N N N r = 3 * r * gemmFlops N N N := by
  unfold abftFlops gemmFlops
  have h1 : N * N + N * N + N * N = 3 * (N * N) := by omega
  rw [h1]
  have hL : N * (2 * r * (3 * (N * N))) = 6 * r * (N * (N * N)) := by
    calc
      N * (2 * r * (3 * (N * N)))
          = N * (2 * r * 3 * (N * N)) := by rw [Nat.mul_assoc (2 * r) 3 (N * N)]
      _ = N * (6 * r * (N * N)) := by
            have h6 : 2 * r * 3 = 6 * r := by omega
            rw [h6]
      _ = 6 * r * (N * (N * N)) := by rw [Nat.mul_left_comm]
  have hR : 3 * r * (2 * N * N * N) = 6 * r * (N * (N * N)) := by
    have h2 : 2 * N * N * N = 2 * (N * (N * N)) := by
      rw [Nat.mul_assoc, Nat.mul_assoc]
    rw [h2, ← Nat.mul_assoc (3 * r) 2 (N * (N * N))]
    have h6 : 3 * r * 2 = 6 * r := by omega
    rw [h6]
  rw [hL, hR]

/-- Theorem 2: RandProj-FP32-ABFT strictly beats DMR whenever M, N, K >= 4*r (r > 0). -/
theorem abft_strictly_cheaper_than_dmr (M N K r : Nat)
    (hr : 0 < r) (hM : 4 * r ≤ M) (hN : 4 * r ≤ N) (hK : 4 * r ≤ K) :
    abftFlops M N K r < dmrExtraFlops M N K := by
  unfold abftFlops dmrExtraFlops
  have hMpos : 0 < M := by omega
  have hNpos : 0 < N := by omega
  have hKpos : 0 < K := by omega
  have hMK : 4 * r * (M * K) ≤ M * N * K := by
    have : 4 * r * (M * K) ≤ N * (M * K) := Nat.mul_le_mul_right (M * K) hN
    calc 4 * r * (M * K) ≤ N * (M * K) := this
      _ = N * M * K := by rw [Nat.mul_assoc]
      _ = M * N * K := by rw [Nat.mul_comm N M]
  have hKN : 4 * r * (K * N) ≤ M * N * K := by
    have : 4 * r * (K * N) ≤ M * (K * N) := Nat.mul_le_mul_right (K * N) hM
    calc 4 * r * (K * N) ≤ M * (K * N) := this
      _ = M * (N * K) := by rw [Nat.mul_comm K N]
      _ = M * N * K := by rw [Nat.mul_assoc]
  have hMN : 4 * r * (M * N) ≤ M * N * K := by
    have : 4 * r * (M * N) ≤ K * (M * N) := Nat.mul_le_mul_right (M * N) hK
    calc 4 * r * (M * N) ≤ K * (M * N) := this
      _ = M * N * K := by rw [Nat.mul_comm K (M * N)]
  have hMNK_pos : 0 < M * N * K := Nat.mul_pos (Nat.mul_pos hMpos hNpos) hKpos
  have hsum : 4 * (r * (M * K + K * N + M * N)) ≤ 3 * (M * N * K) := by
    have hdist : 4 * (r * (M * K + K * N + M * N)) =
        4 * r * (M * K) + 4 * r * (K * N) + 4 * r * (M * N) := by
      rw [← Nat.mul_assoc, Nat.mul_add, Nat.mul_add]
    rw [hdist]
    omega
  have hstrict : r * (M * K + K * N + M * N) < M * N * K := by omega
  have hL : 2 * r * (M * K + K * N + M * N) = 2 * (r * (M * K + K * N + M * N)) := by
    rw [Nat.mul_assoc]
  have hR : 2 * M * N * K = 2 * (M * N * K) := by
    rw [Nat.mul_assoc, Nat.mul_assoc, Nat.mul_assoc]
  omega

/-- Theorem 3: Concrete overhead certificate at N=4096, r=2:
    ABFT overhead is strictly < 0.15% (15 / 10000) and > 682x cheaper than DMR. -/
theorem abft_overhead_concrete_4096 :
    10000 * abftFlops 4096 4096 4096 2 < 15 * gemmFlops 4096 4096 4096 ∧
    682 * abftFlops 4096 4096 4096 2 < dmrExtraFlops 4096 4096 4096 := by
  decide

/-- Theorem 4: Concrete TileGuard-ABFT overhead at M=N=K=4096, r=2, T=8 tiles (B_M=512):
    Tiled ABFT overhead is strictly < 0.50% (50 / 10000) and > 204x cheaper than DMR. -/
theorem tiled_abft_overhead_concrete_4096 :
    10000 * tiledAbftFlops 4096 4096 4096 2 8 < 50 * gemmFlops 4096 4096 4096 ∧
    204 * tiledAbftFlops 4096 4096 4096 2 8 < dmrExtraFlops 4096 4096 4096 := by
  decide

-- ============================================================================
-- Section 2: Exact Checksum Linearity (u^T A) B = u^T (A B)
-- ============================================================================

/-- Finite integer sum over `Fin n`: ∑_{i=0}^{n-1} f(i). -/
def finSum : {n : Nat} → (Fin n → Int) → Int
  | 0, _ => 0
  | n + 1, f => finSum (fun i : Fin n => f i.castSucc) + f (Fin.last n)

/-- Sum of zeros is zero. -/
theorem finSum_zero {n : Nat} : finSum (fun _ : Fin n => (0 : Int)) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [finSum]
    rw [ih]
    omega

/-- Linearity of `finSum` under addition. -/
theorem finSum_add {n : Nat} (f g : Fin n → Int) :
    finSum (fun i => f i + g i) = finSum f + finSum g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    omega

/-- Linearity of `finSum` under left scalar multiplication. -/
theorem finSum_mul_left {n : Nat} (c : Int) (f : Fin n → Int) :
    finSum (fun i => c * f i) = c * finSum f := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc)]
    rw [Int.mul_add]

/-- Linearity of `finSum` under right scalar multiplication. -/
theorem finSum_mul_right {n : Nat} (f : Fin n → Int) (c : Int) :
    finSum (fun i => f i * c) = finSum f * c := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc)]
    rw [Int.add_mul]

/-- Fubini / double-sum swap over finite index sets `Fin m` and `Fin k`. -/
theorem finSum_swap {m k : Nat} (f : Fin m → Fin k → Int) :
    finSum (fun i : Fin m => finSum (fun t : Fin k => f i t)) =
    finSum (fun t : Fin k => finSum (fun i : Fin m => f i t)) := by
  induction m with
  | zero =>
    simp only [finSum]
    exact finSum_zero.symm
  | succ m ihm =>
    simp only [finSum]
    rw [ihm (fun i t => f i.castSucc t)]
    rw [← finSum_add]

/-- Vector-matrix product (u^T A)_t = ∑_i u_i * A_{i,t}. -/
def vecMat {m k : Nat} (u : Fin m → Int) (A : Fin m → Fin k → Int) : Fin k → Int :=
  fun t => finSum (fun i => u i * A i t)

/-- Matrix-matrix product (A B)_{i,j} = ∑_t A_{i,t} * B_{t,j}. -/
def matMul {m k n : Nat} (A : Fin m → Fin k → Int) (B : Fin k → Fin n → Int) :
    Fin m → Fin n → Int :=
  fun i j => finSum (fun t => A i t * B t j)

/-- Theorem 5: Exact ABFT Checksum Linearity Identity:
    For any sketch vector u ∈ Z^m, A ∈ Z^{m×k}, B ∈ Z^{k×n}, and output column j:
    ((u^T A) B)_j = (u^T (A B))_j. -/
theorem checksum_linearity_exact {m k n : Nat}
    (u : Fin m → Int) (A : Fin m → Fin k → Int) (B : Fin k → Fin n → Int)
    (j : Fin n) :
    vecMat (vecMat u A) B j = vecMat u (matMul A B) j := by
  unfold vecMat matMul
  have hL :
      finSum (fun t : Fin k => finSum (fun i : Fin m => u i * A i t) * B t j) =
      finSum (fun t : Fin k => finSum (fun i : Fin m => (u i * A i t) * B t j)) := by
    congr 1
    funext t
    rw [← finSum_mul_right]
  have hR :
      finSum (fun i : Fin m => u i * finSum (fun t : Fin k => A i t * B t j)) =
      finSum (fun i : Fin m => finSum (fun t : Fin k => u i * (A i t * B t j))) := by
    congr 1
    funext i
    rw [← finSum_mul_left]
  rw [hL, hR, finSum_swap]
  congr 1
  funext t
  congr 1
  funext i
  rw [Int.mul_assoc]

-- ============================================================================
-- Section 3: Falsification of All-Ones Checksum vs Randomized Sketch
-- ============================================================================

/-- Dot product of two length-m integer vectors. -/
def dot {m : Nat} (u v : Fin m → Int) : Int :=
  finSum (fun i => u i * v i)

/-- Indicator perturbation at two distinct indices i1 ≠ i2 with values +δ and -δ. -/
def antiSymPerturb {m : Nat} (i1 i2 : Fin m) (delta : Int) : Fin m → Int :=
  fun i => if i = i1 then delta else if i = i2 then -delta else 0

/-- Helper: `finSum` of a function that vanishes everywhere except one index `a`. -/
theorem finSum_single {m : Nat} (a : Fin m) (v : Int) :
    finSum (fun i : Fin m => if i = a then v else 0) = v := by
  induction m with
  | zero => exact Fin.elim0 a
  | succ m ih =>
    simp only [finSum]
    by_cases h : a = Fin.last m
    · subst h
      have hfn : (fun i : Fin m => if i.castSucc = Fin.last m then v else 0) = (fun _ => 0) := by
        funext i
        have hne : i.castSucc ≠ Fin.last m := by
          intro heq
          have hval := congrArg Fin.val heq
          have hlt := i.isLt
          simp only [Fin.val_castSucc, Fin.val_last] at hval
          omega
        simp [hne]
      rw [hfn, finSum_zero]
      simp
    · have ha : a.val < m := by
        have hlt := a.isLt
        have hne : a.val ≠ m := by
          intro heq
          apply h
          exact Fin.ext heq
        omega
      let a' : Fin m := ⟨a.val, ha⟩
      have hcast : a'.castSucc = a := Fin.ext rfl
      have hfn : (fun i : Fin m => if i.castSucc = a then v else 0) =
                 (fun i : Fin m => if i = a' then v else 0) := by
        funext i
        have hiff : i.castSucc = a ↔ i = a' := by
          constructor
          · intro heq
            exact Fin.ext (by simpa [a'] using congrArg Fin.val heq)
          · intro heq
            rw [heq, hcast]
        by_cases hi : i = a'
        · subst hi
          simp [hcast]
        · have hni : i.castSucc ≠ a := fun hc => hi (hiff.mp hc)
          simp [hi, hni]
      rw [hfn, ih a']
      have hlast : Fin.last m ≠ a := fun hc => h hc.symm
      simp [hlast]

/-- Helper: dot product of any vector u with an anti-symmetric dual perturbation at i1 ≠ i2. -/
theorem dot_antiSymPerturb {m : Nat} (u : Fin m → Int) (i1 i2 : Fin m)
    (hne : i1 ≠ i2) (delta : Int) :
    dot u (antiSymPerturb i1 i2 delta) = (u i1 - u i2) * delta := by
  unfold dot antiSymPerturb
  have hsplit :
      (fun i : Fin m => u i * (if i = i1 then delta else if i = i2 then -delta else 0)) =
      (fun i : Fin m => (if i = i1 then u i1 * delta else 0) +
                        (if i = i2 then -(u i2 * delta) else 0)) := by
    funext i
    by_cases h1 : i = i1
    · subst h1
      simp [hne]
    · by_cases h2 : i = i2
      · subst h2
        simp [h1, Int.mul_neg]
      · simp [h1, h2]
  rw [hsplit, finSum_add, finSum_single i1 (u i1 * delta), finSum_single i2 (-(u i2 * delta))]
  rw [Int.sub_mul]
  omega

/-- Theorem 6 (Falsification of All-Ones Checksum):
    For the all-ones vector e = (1,...,1), ANY anti-symmetric dual bit-flip (+δ at i1, -δ at i2)
    produces exact checksum residual 0, guaranteeing a 100% blind spot. -/
theorem all_ones_misses_antisymmetric_dual_flip {m : Nat} (i1 i2 : Fin m)
    (hne : i1 ≠ i2) (delta : Int) :
    dot (fun _ : Fin m => (1 : Int)) (antiSymPerturb i1 i2 delta) = 0 := by
  rw [dot_antiSymPerturb (fun _ => 1) i1 i2 hne delta]
  simp

/-- Theorem 7 (Randomized / Distinct-Weight Detection of Anti-Symmetric Dual Flips):
    Whenever the sketch weights satisfy u(i1) ≠ u(i2) and δ ≠ 0,
    the projected residual u^T Δ is strictly non-zero. -/
theorem distinct_weights_detect_antisymmetric_dual_flip {m : Nat}
    (u : Fin m → Int) (i1 i2 : Fin m) (hne : i1 ≠ i2) (delta : Int)
    (hu : u i1 ≠ u i2) (hd : delta ≠ 0) :
    dot u (antiSymPerturb i1 i2 delta) ≠ 0 := by
  rw [dot_antiSymPerturb u i1 i2 hne delta]
  intro hzero
  have hmul := Int.mul_eq_zero.mp hzero
  cases hmul with
  | inl hsub =>
    apply hu
    omega
  | inr hdz => exact hd hdz

-- ============================================================================
-- Section 4: Zero False Positives & Single-Bit-Flip Detection Separation
-- ============================================================================

/-- Integer absolute value (as Int, non-negative). -/
def iabs (x : Int) : Int := if x < 0 then -x else x

/-- Reverse triangle inequality for `iabs`: |a + b| >= |a| - |b|. -/
theorem iabs_add_ge_sub (a b : Int) : iabs a - iabs b ≤ iabs (a + b) := by
  unfold iabs
  split <;> split <;> split <;> omega

/-- Theorem 8 (Zero False-Positive Guarantee Above Higham Rounding Bound):
    If clean GEMM rounding residual r_round satisfies |r_round| <= B_higham
    and adaptive threshold tau >= B_higham, then |r_round| <= tau (no false alarm). -/
theorem zero_false_positive_above_higham_bound
    (r_round B_higham tau : Int)
    (hround : iabs r_round ≤ B_higham)
    (htau : B_higham ≤ tau) :
    iabs r_round ≤ tau := by
  omega

/-- Theorem 9 (Single-Bit-Flip Detection Separation Guarantee):
    If an SDC bit-flip induces projected checksum signal s_sdc with
    |s_sdc| > tau + B_higham while rounding noise satisfies |r_round| <= B_higham,
    then the observed residual |s_sdc + r_round| strictly exceeds tau (100% detection). -/
theorem single_bit_flip_detection_separation
    (s_sdc r_round B_higham tau : Int)
    (hround : iabs r_round ≤ B_higham)
    (hsep : tau + B_higham < iabs s_sdc) :
    tau < iabs (s_sdc + r_round) := by
  have hrev := iabs_add_ge_sub s_sdc r_round
  omega

/-- Theorem 10 (Per-Layer Rollback-on-Detect Strictly Beats Loss-Spike Checkpoint Rollback):
    Suppose a step has L GEMM layers (each costing C_layer), ABFT adds overhead
    C_abft_step per step, and an SDC occurs once every W steps.
    Per-layer ABFT+recompute wastes W * C_abft_step + C_layer over W steps,
    while loss-spike rollback wastes H_lag * L * C_layer steps upon detection.
    Concrete 100K-GPU regime: L=128 layers, C_layer=1000, C_abft_step=192 (0.15% of 128000),
    W=500 steps between SDCs, H_lag=200 steps rollback => ABFT waste 97,000 vs 25,600,000 (>263x less!). -/
theorem rollback_beats_loss_spike_concrete :
    let L := 128
    let C_layer := 1000
    let C_abft_step := 192
    let W := 500
    let H_lag := 200
    263 * (W * C_abft_step + C_layer) < H_lag * L * C_layer := by
  decide

end SDCGuardABFT
