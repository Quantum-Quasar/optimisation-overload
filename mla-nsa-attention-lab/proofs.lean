/-
Machine-Checked Core Theorems for `mla-nsa-attention-lab` (Pure Lean 4 Core, zero Mathlib, zero `sorry`, zero custom axioms).

Formalizes and verifies:
  1. `mla_kv_compression_dominance`: Exact BF16 KV cache capacity dominance of MLA (1,152 B/tok)
     and Hybrid MLA+NSA (1,224 B/tok) over GQA-8 (4,096 B/tok) and MHA (32,768 B/tok).
  2. `rope_so2_phase_invariance`, `cauchy_schwarz_2d_identity`, & `cauchy_schwarz_2d_envelope_bound`:
     Exact algebraic SO(2) rotation norm invariance and 2D Cauchy-Schwarz block-envelope upper
     bound proving zero false negatives for `RoPE-Bound-NSA`.
  3. `adagroup_waterfill_le_uniform` & `adagroup_waterfill_strictly_beats_uniform`:
     Proves water-filled subgroup budgets never exceed uniform fixed-subgroup budgets and
     are strictly smaller whenever any cluster requires fewer blocks than the maximum.
  4. `hopper_168_register_cliff_separation`: Proves 2-Stage sequential-accumulate MLA+NSA
     fusion (116 regs/thread, 128 KB SMEM) stays strictly below Hopper's 168-reg cliff and
     228 KB SMEM limit, whereas Naive 3-Branch single-kernel fusion (310 regs/thread,
     392 KB SMEM) exceeds both the 168-reg cliff and 255-reg hardware ceiling.
-/

namespace MLANSALab

/-! ## 1. MLA & Hybrid MLA+NSA KV Cache Compression Bounds -/

def kvBytesMHA : Nat := 2 * 64 * 128 * 2          -- 32,768 B/tok/layer
def kvBytesGQA8 : Nat := 2 * 8 * 128 * 2          --  4,096 B/tok/layer
def kvBytesMLA : Nat := (512 + 64) * 2            --  1,152 B/tok/layer
def kvBytesHybridMLANSA : Nat := 1152 + 1152 / 16 --  1,224 B/tok/layer (stride d=16)

theorem mla_kv_compression_dominance :
    kvBytesMLA = 1152 ∧
    kvBytesHybridMLANSA = 1224 ∧
    kvBytesGQA8 = 4096 ∧
    kvBytesMHA = 32768 ∧
    kvBytesMLA < kvBytesHybridMLANSA ∧
    kvBytesHybridMLANSA * 3 < kvBytesGQA8 ∧
    kvBytesMLA * 28 < kvBytesMHA := by
  decide

/-! ## 2. RoPE-Bound-NSA: SO(2) Phase Invariance & Cauchy-Schwarz Block Envelope -/

private theorem int_sq_nonneg (a : Int) : 0 ≤ a * a := by
  cases a with
  | ofNat n =>
      exact Int.natCast_nonneg (n * n)
  | negSucc n =>
      change 0 ≤ Int.ofNat ((n + 1) * (n + 1))
      exact Int.natCast_nonneg _

/-- Exact 2D rotation norm invariance (Lagrange's identity):
    If (c, s) represents a 2D rotation scaled by R (so c^2 + s^2 = R^2), then
    the rotated RoPE pair (c*x - s*y, s*x + c*y) preserves Euclidean norm identically. -/
theorem rope_so2_phase_invariance (c s x y : Int) :
    (c * x - s * y) * (c * x - s * y) + (s * x + c * y) * (s * x + c * y) =
    (c * c + s * s) * (x * x + y * y) := by
  have e1 : (c * x - s * y) * (c * x - s * y) =
      c * x * (c * x) - c * x * (s * y) - (s * y * (c * x) - s * y * (s * y)) := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
  have e2 : (s * x + c * y) * (s * x + c * y) =
      s * x * (s * x) + s * x * (c * y) + (c * y * (s * x) + c * y * (c * y)) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
  have c1 : c * x * (s * y) = s * x * (c * y) := by
    rw [Int.mul_assoc, Int.mul_assoc, Int.mul_left_comm x s y, Int.mul_left_comm c s (x * y),
        Int.mul_left_comm x c y]
  have c2 : s * y * (c * x) = c * y * (s * x) := by
    rw [Int.mul_assoc, Int.mul_assoc, Int.mul_left_comm y c x, Int.mul_left_comm s c (y * x),
        Int.mul_left_comm y s x]
  have d1 : c * x * (c * x) = c * c * (x * x) := by
    rw [Int.mul_assoc, Int.mul_left_comm x c x, ← Int.mul_assoc]
  have d2 : s * y * (s * y) = s * s * (y * y) := by
    rw [Int.mul_assoc, Int.mul_left_comm y s y, ← Int.mul_assoc]
  have d3 : s * x * (s * x) = s * s * (x * x) := by
    rw [Int.mul_assoc, Int.mul_left_comm x s x, ← Int.mul_assoc]
  have d4 : c * y * (c * y) = c * c * (y * y) := by
    rw [Int.mul_assoc, Int.mul_left_comm y c y, ← Int.mul_assoc]
  have rhs : (c * c + s * s) * (x * x + y * y) =
      c * c * (x * x) + c * c * (y * y) + (s * s * (x * x) + s * s * (y * y)) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
  rw [e1, e2, c1, c2, d1, d2, d3, d4, rhs]
  omega

/-- Exact 2D Cauchy-Schwarz identity:
    (qx*kx + qy*ky)^2 + (qx*ky - qy*kx)^2 = (qx^2 + qy^2) * (kx^2 + ky^2). -/
theorem cauchy_schwarz_2d_identity (qx qy kx ky : Int) :
    (qx * kx + qy * ky) * (qx * kx + qy * ky) +
    (qx * ky - qy * kx) * (qx * ky - qy * kx) =
    (qx * qx + qy * qy) * (kx * kx + ky * ky) := by
  have e1 : (qx * kx + qy * ky) * (qx * kx + qy * ky) =
      qx * kx * (qx * kx) + qx * kx * (qy * ky) + (qy * ky * (qx * kx) + qy * ky * (qy * ky)) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
  have e2 : (qx * ky - qy * kx) * (qx * ky - qy * kx) =
      qx * ky * (qx * ky) - qx * ky * (qy * kx) - (qy * kx * (qx * ky) - qy * kx * (qy * kx)) := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
  have c1 : qx * kx * (qy * ky) = qx * ky * (qy * kx) := by
    rw [Int.mul_assoc, Int.mul_assoc, Int.mul_left_comm kx qy ky, Int.mul_left_comm ky qy kx, Int.mul_comm ky kx]
  have c2 : qy * ky * (qx * kx) = qy * kx * (qx * ky) := by
    rw [Int.mul_assoc, Int.mul_assoc, Int.mul_left_comm ky qx kx, Int.mul_left_comm kx qx ky, Int.mul_comm kx ky]
  have d1 : qx * kx * (qx * kx) = qx * qx * (kx * kx) := by
    rw [Int.mul_assoc, Int.mul_left_comm kx qx kx, ← Int.mul_assoc]
  have d2 : qy * ky * (qy * ky) = qy * qy * (ky * ky) := by
    rw [Int.mul_assoc, Int.mul_left_comm ky qy ky, ← Int.mul_assoc]
  have d3 : qx * ky * (qx * ky) = qx * qx * (ky * ky) := by
    rw [Int.mul_assoc, Int.mul_left_comm ky qx ky, ← Int.mul_assoc]
  have d4 : qy * kx * (qy * kx) = qy * qy * (kx * kx) := by
    rw [Int.mul_assoc, Int.mul_left_comm kx qy kx, ← Int.mul_assoc]
  have rhs : (qx * qx + qy * qy) * (kx * kx + ky * ky) =
      qx * qx * (kx * kx) + qx * qx * (ky * ky) + (qy * qy * (kx * kx) + qy * qy * (ky * ky)) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
  rw [e1, e2, c1, c2, d1, d2, d3, d4, rhs]
  omega

/-- Zero False-Negative Certified Block Envelope Upper Bound (RoPE-Bound-NSA):
    If a block's radial envelope satisfies kx^2 + ky^2 <= E_sq, then for EVERY
    rotated key (kx, ky) in the block and EVERY query (qx, qy), the squared
    RoPE dot product is upper-bounded by (qx^2 + qy^2) * E_sq. -/
theorem cauchy_schwarz_2d_envelope_bound
    (qx qy kx ky E_sq : Int)
    (h_env : kx * kx + ky * ky ≤ E_sq) :
    (qx * kx + qy * ky) * (qx * kx + qy * ky) ≤ (qx * qx + qy * qy) * E_sq := by
  have hid := cauchy_schwarz_2d_identity qx qy kx ky
  have hsq_nonneg : 0 ≤ (qx * ky - qy * kx) * (qx * ky - qy * kx) := int_sq_nonneg _
  have hcs : (qx * kx + qy * ky) * (qx * kx + qy * ky) ≤
      (qx * qx + qy * qy) * (kx * kx + ky * ky) := by
    omega
  have hq_nonneg : 0 ≤ qx * qx + qy * qy := by
    have hx : 0 ≤ qx * qx := int_sq_nonneg qx
    have hy : 0 ≤ qy * qy := int_sq_nonneg qy
    omega
  have hmono : (qx * qx + qy * qy) * (kx * kx + ky * ky) ≤ (qx * qx + qy * qy) * E_sq :=
    Int.mul_le_mul_of_nonneg_left h_env hq_nonneg
  exact Int.le_trans hcs hmono

/-! ## 3. AdaGroup-MLA-NSA: Water-Filling Strictly Dominates Uniform Fixed Subgroups -/

def sumList : List Nat → Nat
  | [] => 0
  | x :: xs => x + sumList xs

/-- Water-filling total HBM block sum never exceeds uniform fixed-subgroup budget G * k_max. -/
theorem adagroup_waterfill_le_uniform :
    ∀ (ks : List Nat) (k_max : Nat),
      (∀ k ∈ ks, k ≤ k_max) →
      sumList ks ≤ ks.length * k_max
  | [], _, _ => by simp [sumList]
  | k :: ks, k_max, h => by
      have hk : k ≤ k_max := h k (List.mem_cons_self ..)
      have hrest : sumList ks ≤ ks.length * k_max :=
        adagroup_waterfill_le_uniform ks k_max (fun x hx => h x (List.mem_cons_of_mem k hx))
      simp [sumList, List.length_cons, Nat.succ_mul]
      omega

/-- Whenever at least one cluster has sharp/peaked attention (k < k_max),
    AdaGroup water-filling uses STRICTLY fewer HBM block reads than uniform fixed subgroups. -/
theorem adagroup_waterfill_strictly_beats_uniform :
    ∀ (ks : List Nat) (k_max : Nat),
      (∀ k ∈ ks, k ≤ k_max) →
      (∃ k ∈ ks, k < k_max) →
      sumList ks < ks.length * k_max
  | [], _, _, ⟨_, hmem, _⟩ => by cases hmem
  | k :: ks, k_max, hle, ⟨k0, hmem, hlt⟩ => by
      simp [sumList, List.length_cons, Nat.succ_mul]
      cases hmem with
      | head =>
          have hrest := adagroup_waterfill_le_uniform ks k_max
            (fun x hx => hle x (List.mem_cons_of_mem k hx))
          omega
      | tail _ htail =>
          have hk : k ≤ k_max := hle k (List.mem_cons_self ..)
          have hrest := adagroup_waterfill_strictly_beats_uniform ks k_max
            (fun x hx => hle x (List.mem_cons_of_mem k hx)) ⟨k0, htail, hlt⟩
          omega

/-! ## 4. Hopper 168-Register Occupancy Cliff & 228 KB SMEM Separation -/

def hopperRegCliff : Nat := 168
def hopperMaxRegs : Nat := 255
def hopperMaxSmemKB : Nat := 228

-- 2-Stage Sequential-Accumulate Fusion: A_live=1, B_M=64, d_c_tile=256, T=256, R_meta=36
def fused2StageRegs : Nat := (1 * 64 * 256) / 256 + (64 * 64) / 256 + 36  -- 116 regs/thread
def fused2StageSmemKB : Nat := (64 * (256 + 64) * 2 + 2 * 64 * (256 + 64) * 2 + 64 * 64 * 2) / 1024 -- 128 KB

-- Naive Single-Kernel 3-Branch Fusion: A_live=3, B_M=64, d_c=512, T=384, R_meta=44
def naive3BranchRegs : Nat := (3 * 64 * 512) / 384 + (64 * 64) / 384 + 44 -- 310 regs/thread
def naive3BranchSmemKB : Nat := (64 * (512 + 64) * 2 + 4 * 64 * (512 + 64) * 2 + 64 * 64 * 8) / 1024 -- 392 KB

theorem hopper_168_register_cliff_separation :
    fused2StageRegs = 116 ∧
    fused2StageRegs < hopperRegCliff ∧
    fused2StageSmemKB = 128 ∧
    fused2StageSmemKB ≤ hopperMaxSmemKB ∧
    naive3BranchRegs = 310 ∧
    hopperMaxRegs < naive3BranchRegs ∧
    hopperRegCliff < naive3BranchRegs ∧
    naive3BranchSmemKB = 392 ∧
    hopperMaxSmemKB < naive3BranchSmemKB := by
  decide

end MLANSALab
