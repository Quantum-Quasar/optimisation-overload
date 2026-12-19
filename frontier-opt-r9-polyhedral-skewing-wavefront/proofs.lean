/-
  Polyhedral Loop Skewing & Wavefront Hyperplane Parallelization
  Pure Lean 4 Core (`Init` only) — ZERO `import Mathlib`, ZERO `sorry`, ZERO custom `axiom`s.

  Formalizes:
  1. Unimodularity (`det = 1`) & exact bijectivity of 2D skewing `(i, j) ↦ (i + j, j)`
  2. Strict dependence legality for `(1, 0)`, `(0, 1)`, `(1, 1)` and all positive dependences
  3. Zero intra-wavefront data hazards on every anti-diagonal hyperplane `t = i + j`
  4. 3D hyperplane skewing `T(i, j, k) = i + j + k` bijectivity & legality
  5. Critical-path depth collapse `M + N - 1 < M * N`, square `> N/2` speedup bound,
     and wavefront domain & width bounds (`<= min M N`).
-/

namespace PolyhedralWavefront

def det2 (a b c d : Int) : Int := a * d - b * c

def skew2D (i j : Int) : Int × Int := (i + j, j)
def unskew2D (t p : Int) : Int × Int := (t - p, p)
def schedule2D (i j : Int) : Int := i + j

def skew3D (i j k : Int) : Int × Int × Int := (i + j + k, j, k)
def unskew3D (t j k : Int) : Int × Int × Int := (t - j - k, j, k)
def schedule3D (i j k : Int) : Int := i + j + k

-- ============================================================================
-- Theorems 1–4: Unimodularity & Exact Bijectivity of Polyhedral Loop Skewing
-- ============================================================================

/-- Theorem 1 (Unimodularity of Skewing Matrix `[[1, 1], [0, 1]]` and Inverse `[[1, -1], [0, 1]]`):
    Both the forward skewing transform and its integer inverse have determinant `1`,
    preserving the integer lattice Z^2 bijectively. -/
theorem skew_matrix_unimodular :
    det2 1 1 0 1 = 1 ∧ det2 1 (-1) 0 1 = 1 := by
  unfold det2
  decide

/-- Theorem 2 (Exact Left-Inverse of Skewing Transform):
    `unskew2D (skew2D i j) = (i, j)` for all `(i, j) : Int × Int`. -/
theorem skew_unskew_left_inv (i j : Int) :
    unskew2D (skew2D i j).1 (skew2D i j).2 = (i, j) := by
  unfold skew2D unskew2D
  simp only [Prod.mk.injEq]
  exact ⟨by omega, trivial⟩

/-- Theorem 3 (Exact Right-Inverse of Skewing Transform):
    `skew2D (unskew2D t p) = (t, p)` for all `(t, p) : Int × Int`. -/
theorem skew_unskew_right_inv (t p : Int) :
    skew2D (unskew2D t p).1 (unskew2D t p).2 = (t, p) := by
  unfold skew2D unskew2D
  simp only [Prod.mk.injEq]
  exact ⟨by omega, trivial⟩

/-- Theorem 4 (Injectivity — Zero Lattice Collisions):
    Distinct 2D iteration points map to distinct skewed `(t, p)` coordinates. -/
theorem skew_injective (i1 j1 i2 j2 : Int) (h : skew2D i1 j1 = skew2D i2 j2) :
    i1 = i2 ∧ j1 = j2 := by
  unfold skew2D at h
  simp only [Prod.mk.injEq] at h
  omega

-- ============================================================================
-- Theorems 5–9: Strict Dependence Legality & Zero Intra-Wavefront Hazards
-- ============================================================================

/-- Theorem 5 (North Dependence `(1, 0)` Legality): `T(i + 1, j) > T(i, j)`. -/
theorem dep_legality_north (i j : Int) :
    schedule2D (i + 1) j > schedule2D i j := by
  unfold schedule2D
  omega

/-- Theorem 6 (West Dependence `(0, 1)` Legality): `T(i, j + 1) > T(i, j)`. -/
theorem dep_legality_west (i j : Int) :
    schedule2D i (j + 1) > schedule2D i j := by
  unfold schedule2D
  omega

/-- Theorem 7 (Northwest Dependence `(1, 1)` Legality): `T(i + 1, j + 1) > T(i, j)`. -/
theorem dep_legality_northwest (i j : Int) :
    schedule2D (i + 1) (j + 1) > schedule2D i j := by
  unfold schedule2D
  omega

/-- Theorem 8 (General Positive Dependence Vector Legality):
    For any non-negative dependence vector `(di, dj)` with `di + dj > 0`,
    `T(i + di, j + dj) > T(i, j)`. -/
theorem dep_legality_general_positive
    (i j di dj : Int)
    (_hdi : 0 <= di)
    (_hdj : 0 <= dj)
    (hPos : 0 < di + dj) :
    schedule2D (i + di) (j + dj) > schedule2D i j := by
  unfold schedule2D
  omega

/-- Theorem 9 (Zero Intra-Wavefront Data Hazards):
    If two cells `(i1, j1)` and `(i2, j2)` execute in the same wavefront
    (`T(i1, j1) = T(i2, j2)`), then `(i2, j2)` cannot depend on `(i1, j1)` via any
    positive dependence vector `(di, dj)` (`di >= 0, dj >= 0, di + dj > 0`). -/
theorem zero_intra_wavefront_hazards
    (i1 j1 i2 j2 di dj : Int)
    (hSame : schedule2D i1 j1 = schedule2D i2 j2)
    (_hdi : 0 <= di)
    (_hdj : 0 <= dj)
    (hPos : 0 < di + dj) :
    ¬ (i2 = i1 + di ∧ j2 = j1 + dj) := by
  unfold schedule2D at hSame
  intro ⟨hi, hj⟩
  omega

-- ============================================================================
-- Theorem 10: 3D Hyperplane Skewing Extension
-- ============================================================================

/-- Theorem 10 (3D Hyperplane Skewing Bijectivity & Strict Dependence Legality):
    The 3D unimodular skewing `(i, j, k) ↦ (i + j + k, j, k)` is bijective and
    strictly satisfies every positive 3D dependence `(di, dj, dk)`. -/
theorem skew3D_bijective_and_legal
    (i j k di dj dk : Int)
    (_hdi : 0 <= di) (_hdj : 0 <= dj) (_hdk : 0 <= dk)
    (hPos : 0 < di + dj + dk) :
    unskew3D (skew3D i j k).1 (skew3D i j k).2.1 (skew3D i j k).2.2 = (i, j, k) ∧
    schedule3D (i + di) (j + dj) (k + dk) > schedule3D i j k := by
  unfold skew3D unskew3D schedule3D
  simp only [Prod.mk.injEq]
  exact ⟨⟨by omega, trivial⟩, by omega⟩

-- ============================================================================
-- Theorems 11–14: Critical-Path Depth Collapse & Wavefront Parallelism Bounds
-- ============================================================================

/-- Theorem 11 (Strict Critical-Path Depth Collapse `M + N - 1 < M * N`):
    For any 2D domain with `M >= 2` and `N >= 2`, parallel wavefront depth `M + N - 1`
    is strictly smaller than sequential execution depth `M * N`. -/
theorem wavefront_depth_strictly_less_than_sequential
    (M N : Nat) (hM : 2 <= M) (hN : 2 <= N) :
    M + N - 1 < M * N := by
  have h1 : (M - 1) * (N - 1) >= 1 := by
    have a : 1 <= M - 1 := by omega
    have b : 1 <= N - 1 := by omega
    exact Nat.mul_le_mul a b
  have hExp : M * N = (M - 1) * (N - 1) + (M - 1) + (N - 1) + 1 := by
    have hM1 : M = (M - 1) + 1 := by omega
    have hN1 : N = (N - 1) + 1 := by omega
    conv => lhs; rw [hM1, hN1]
    rw [Nat.add_mul, Nat.mul_add, Nat.mul_one, Nat.one_mul]
    omega
  omega

/-- Theorem 12 (Square Grid `> N / 2` Critical-Path Speedup Guarantee):
    For any square `N x N` grid (`N >= 2`), `N * (2 * N - 1) < 2 * (N * N)`,
    proving exact critical-path speedup `N^2 / (2N - 1) > N / 2`
    (e.g., `512^2 / 1023 = 256.25x > 256x` for `N = 512`). -/
theorem wavefront_square_speedup_exceeds_half_N (N : Nat) (hN : 2 <= N) :
    N * (2 * N - 1) < 2 * (N * N) := by
  have hPos : 0 < N := by omega
  have hMul : N * (2 * N - 1) + N = 2 * (N * N) := by
    have h1 : N * (2 * N - 1) + N * 1 = N * ((2 * N - 1) + 1) := (Nat.mul_add N (2 * N - 1) 1).symm
    have h2 : (2 * N - 1) + 1 = 2 * N := by omega
    rw [Nat.mul_one] at h1
    rw [h1, h2, ← Nat.mul_assoc N 2 N, Nat.mul_comm N 2, Nat.mul_assoc 2 N N]
  omega

/-- Theorem 13 (Wavefront Domain Partition Bounds):
    Every valid grid cell `(i, j)` with `i < M` and `j < N` maps to a wavefront index
    `t = i + j` strictly within `0 <= t < M + N - 1`. -/
theorem wavefront_domain_bounds (M N i j : Nat) (hi : i < M) (hj : j < N) :
    i + j < M + N - 1 := by
  omega

/-- Theorem 14 (Wavefront Width Bounded by `min M N`):
    On any anti-diagonal `t`, the valid column range `[j_lo, j_hi]` where
    `j_lo = max 0 (t + 1 - M)` and `j_hi = min t (N - 1)` has width at most `min M N`. -/
theorem wavefront_width_bounded_by_min_MN (M N t j_lo j_hi : Nat)
    (hLo1 : t < M + j_lo)
    (hHi1 : j_hi <= t)
    (hHi2 : j_hi < N) :
    j_hi + 1 - j_lo <= min M N := by
  omega

end PolyhedralWavefront
