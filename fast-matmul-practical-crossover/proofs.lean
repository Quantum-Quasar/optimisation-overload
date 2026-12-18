/-
Machine-checked Lean 4 core proofs for `fast-matmul-practical-crossover/` (Wave 12 / Loop 8).
Uses pure Lean 4.36.0 core (`Init`) only — zero external Mathlib, zero `sorry`, zero custom axioms.

Theorems proved:
  1. `strassen_2x2_exact_identity`:
     Classic 7-multiplication Strassen (18 additions) is algebraically identical to naive 2x2
     matrix multiplication over `Int` (all 4 output entries match identically).
  2. `winograd_strassen_15add_exact_identity`:
     Winograd-Strassen (7 multiplications, 15 additions) is algebraically identical to naive 2x2
     matrix multiplication over `Int` (saving 3 additions per recursion level with zero exactness loss).
  3. `strassen_mult_strict_dominance`:
     For all recursion depths `k >= 1`, `7^k < 8^k` (strict reduction in recursive leaf multiplications).
  4. `crossover_threshold_iff`:
     At recursion depth `k`, scaled Strassen total time `7^k * t_gemm + 8^k * t_add` is strictly
     less than scaled naive GEMM time `8^k * t_gemm` if and only if
     `8^k * t_add < (8^k - 7^k) * t_gemm`. Below this crossover threshold (`N <= N*(k)`),
     addition + HBM traffic overhead completely erases FLOP savings.
  5. `lw_winograd_workspace_bound`:
     For the 2-temporary-buffer in-place Winograd-Strassen schedule (`LW-Winograd-TC`),
     the normalized recursive workspace `W(k) = sum_{j=0}^{k-1} 2 * 4^j` satisfies the exact
     closed form `3 * W(k) + 2 = 2 * 4^k`, hence `3 * W(k) < 2 * 4^k` (i.e., `< (2/3) * N^2`
     for all depths `k`), and strictly beats naive 7-buffer workspace `7 * sum 4^j` for `k >= 1`.
  6. `diagonal_equilibration_exact_invariance`:
     Exact algebraic invariance of row/column diagonal equilibration used in `SS-Strassen-TC`:
     for any 2x2 equilibrated factors `a_tilde, b_tilde` and diagonal scales `da, db`,
     `da_i * (sum_k a_tilde_ik * b_tilde_kj) * db_j = sum_k (da_i * a_tilde_ik) * (b_tilde_kj * db_j)`.
  7. `decode_memory_wall_strict_slowdown`:
     In the memory-bandwidth-bound LLM decode regime (`M << N, K`), where naive GEMV/GEMM
     takes `t_weights` cycles and Strassen adds `t_extra > 0` HBM traffic without reducing
     weight reads, Strassen is strictly slower (`t_weights < t_weights + t_extra`).
-/

namespace FastMatmulPracticalCrossover

/-- Theorem 1 (Classic Strassen 2x2 Exact Algebraic Identity over `Int`):
    The 7-multiplication Strassen bilinear algorithm computes the exact 2x2 matrix product. -/
theorem strassen_2x2_exact_identity
    (a11 a12 a21 a22 b11 b12 b21 b22 : Int) :
    let m1 := (a11 + a22) * (b11 + b22)
    let m2 := (a21 + a22) * b11
    let m3 := a11 * (b12 - b22)
    let m4 := a22 * (b21 - b11)
    let m5 := (a11 + a12) * b22
    let m6 := (a21 - a11) * (b11 + b12)
    let m7 := (a12 - a22) * (b21 + b22)
    (m1 + m4 - m5 + m7 = a11 * b11 + a12 * b21) ∧
    (m3 + m5 = a11 * b12 + a12 * b22) ∧
    (m2 + m4 = a21 * b11 + a22 * b21) ∧
    (m1 - m2 + m3 + m6 = a21 * b12 + a22 * b22) := by
  dsimp only
  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

/-- Theorem 2 (Winograd-Strassen 15-Addition Exact Algebraic Identity over `Int`):
    The 7-multiplication, 15-addition Winograd-Strassen algorithm computes the exact 2x2
    matrix product while reducing per-level matrix additions from 18 to 15. -/
theorem winograd_strassen_15add_exact_identity
    (a11 a12 a21 a22 b11 b12 b21 b22 : Int) :
    let s1 := a21 + a22
    let s2 := s1 - a11
    let s3 := a11 - a21
    let s4 := a12 - s2
    let t1 := b12 - b11
    let t2 := b22 - t1
    let t3 := b22 - b12
    let t4 := t2 - b21
    let m1 := a11 * b11
    let m2 := a12 * b21
    let m3 := s4 * b22
    let m4 := a22 * t4
    let m5 := s1 * t1
    let m6 := s2 * t2
    let m7 := s3 * t3
    let u1 := m1 + m2
    let u2 := m1 + m6
    let u3 := u2 + m7
    let u4 := u2 + m5
    let u5 := u4 + m3
    let u6 := u3 - m4
    let u7 := u3 + m5
    (u1 = a11 * b11 + a12 * b21) ∧
    (u5 = a11 * b12 + a12 * b22) ∧
    (u6 = a21 * b11 + a22 * b21) ∧
    (u7 = a21 * b12 + a22 * b22) := by
  dsimp only
  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

/-- Theorem 3 (Strict Multiplication Reduction `7^k < 8^k` for `k >= 1`):
    Every recursion level `k >= 1` strictly reduces the recursive leaf multiplication count
    relative to naive 2x2 block recursion (`8^k`). -/
theorem strassen_mult_strict_dominance (k : Nat) (hk : 1 ≤ k) :
    7 ^ k < 8 ^ k := by
  induction k with
  | zero => omega
  | succ n ih =>
    cases n with
    | zero => decide
    | succ m =>
      have hprev : 7 ^ (m + 1) < 8 ^ (m + 1) := ih (by omega)
      calc
        7 ^ (m + 2) = 7 ^ (m + 1) * 7 := by rfl
        _ < 8 ^ (m + 1) * 7 := Nat.mul_lt_mul_of_pos_right hprev (by decide)
        _ < 8 ^ (m + 1) * 8 := Nat.mul_lt_mul_of_pos_left (by decide) (Nat.pow_pos (by decide))
        _ = 8 ^ (m + 2) := by rfl

/-- Theorem 4 (Exact Crossover Threshold Equivalence):
    Scaling times by `8^k` to stay in exact natural arithmetic, `k`-level Strassen
    (`7^k * t_gemm + 8^k * t_add`) is strictly faster than naive GEMM (`8^k * t_gemm`)
    if and only if `8^k * t_add < (8^k - 7^k) * t_gemm`. -/
theorem crossover_threshold_iff (k t_gemm t_add : Nat) (hk : 1 ≤ k) :
    7 ^ k * t_gemm + 8 ^ k * t_add < 8 ^ k * t_gemm ↔
    8 ^ k * t_add < (8 ^ k - 7 ^ k) * t_gemm := by
  have hlt : 7 ^ k < 8 ^ k := strassen_mult_strict_dominance k hk
  have hle : 7 ^ k ≤ 8 ^ k := Nat.le_of_lt hlt
  have hsub : (8 ^ k - 7 ^ k) * t_gemm = 8 ^ k * t_gemm - 7 ^ k * t_gemm :=
    Nat.sub_mul (8 ^ k) (7 ^ k) t_gemm
  have hmul_le : 7 ^ k * t_gemm ≤ 8 ^ k * t_gemm := Nat.mul_le_mul_right t_gemm hle
  omega

/-- Recursive normalized workspace of the 2-buffer in-place `LW-Winograd-TC` schedule
    at recursion depth `k` (in units of leaf-quadrant size `(N / 2^k)^2`). -/
def lwWorkspace : Nat → Nat
  | 0 => 0
  | k + 1 => 2 * 4 ^ k + lwWorkspace k

/-- Recursive normalized workspace of naive 7-buffer Strassen at depth `k`. -/
def naiveWorkspace : Nat → Nat
  | 0 => 0
  | k + 1 => 7 * 4 ^ k + naiveWorkspace k

/-- Theorem 5a (Exact Closed-Form Workspace Identity for `LW-Winograd-TC`):
    `3 * lwWorkspace k + 2 = 2 * 4^k` for all recursion depths `k`.
    Equivalently, `W_LW(N, k) = (2/3) * N^2 * (1 - 4^(-k)) < (2/3) * N^2`. -/
theorem lw_winograd_workspace_closed_form (k : Nat) :
    3 * lwWorkspace k + 2 = 2 * 4 ^ k := by
  induction k with
  | zero => decide
  | succ n ih =>
    simp only [lwWorkspace, Nat.pow_succ]
    omega

/-- Theorem 5b (Strict Workspace Bound `< (2/3) N^2` and 3.5x Reduction vs Naive):
    For all `k >= 1`, `3 * lwWorkspace k < 2 * 4^k` and `7 * lwWorkspace k = 2 * naiveWorkspace k`,
    proving an exact 3.5x workspace footprint reduction over naive 7-buffer Strassen. -/
theorem lw_winograd_workspace_dominance (k : Nat) (hk : 1 ≤ k) :
    3 * lwWorkspace k < 2 * 4 ^ k ∧
    7 * lwWorkspace k = 2 * naiveWorkspace k ∧
    lwWorkspace k < naiveWorkspace k := by
  have hclosed := lw_winograd_workspace_closed_form k
  have hratio : ∀ n, 7 * lwWorkspace n = 2 * naiveWorkspace n := by
    intro n
    induction n with
    | zero => decide
    | succ m ihm =>
      simp only [lwWorkspace, naiveWorkspace]
      omega
  have hr := hratio k
  have hpos : 0 < lwWorkspace k := by
    cases k with
    | zero => omega
    | succ m =>
      simp only [lwWorkspace]
      have h4 : 0 < 4 ^ m := Nat.pow_pos (by decide)
      omega
  refine ⟨by omega, hr, by omega⟩

/-- Theorem 6 (Exact Algebraic Invariance of Diagonal Equilibration in `SS-Strassen-TC`):
    Row-equilibrating `A = D_A * A_tilde` and column-equilibrating `B = B_tilde * D_B`
    preserves the exact matrix product entrywise upon rescaling `D_A * (A_tilde * B_tilde) * D_B`. -/
theorem diagonal_equilibration_exact_invariance
    (da db a1 a2 b1 b2 : Int) :
    da * (a1 * b1 + a2 * b2) * db = (da * a1) * (b1 * db) + (da * a2) * (b2 * db) := by
  grind

/-- Theorem 7 (Memory-Bandwidth Wall for LLM Decode Rectangular Shapes):
    When standard GEMV/tall-skinny GEMM is strictly weight-bandwidth bound (`t_weights`)
    and Strassen adds positive HBM addition/workspace traffic `t_extra > 0` without reducing
    weight reads, Strassen strictly degrades latency. -/
theorem decode_memory_wall_strict_slowdown (t_weights t_extra : Nat) (h : 0 < t_extra) :
    t_weights < t_weights + t_extra := by
  omega

end FastMatmulPracticalCrossover
