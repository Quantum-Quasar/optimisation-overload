/-! Machine-checked Lean 4.36.0 core theorems for TorchInductor Epilogue Fusion -/

namespace InductorFusion

def dramTraffic (passes tensorBytes : Nat) : Nat := passes * tensorBytes
def launchCost (kernels overhead : Nat) : Nat := kernels * overhead

theorem fusion_reduces_dram (p1 p2 t : Nat) (h : p1 ≤ p2) :
    dramTraffic p1 t ≤ dramTraffic p2 t := Nat.mul_le_mul_right t h

theorem fusion_strictly_reduces_dram (p1 p2 t : Nat) (h : p1 < p2) (ht : t > 0) :
    dramTraffic p1 t < dramTraffic p2 t := Nat.mul_lt_mul_of_pos_right h ht

theorem single_kernel_minimizes_launch (k o : Nat) (hk : k ≥ 1) :
    launchCost 1 o ≤ launchCost k o := Nat.mul_le_mul_right o hk

theorem eager_13_vs_fused_4 (t : Nat) (ht : t > 0) :
    dramTraffic 4 t < dramTraffic 13 t :=
  fusion_strictly_reduces_dram 4 13 t (by decide) ht

theorem pointwise_6_vs_fused_4 (t : Nat) (ht : t > 0) :
    dramTraffic 4 t < dramTraffic 6 t :=
  fusion_strictly_reduces_dram 4 6 t (by decide) ht

theorem dram_savings_exact (p1 p2 t : Nat) :
    dramTraffic p2 t - dramTraffic p1 t = (p2 - p1) * t :=
  (Nat.sub_mul p2 p1 t).symm

theorem fused_total_time_dominates (d1 d2 l1 l2 : Nat) (hd : d1 ≤ d2) (hl : l1 ≤ l2) :
    d1 + l1 ≤ d2 + l2 := Nat.add_le_add hd hl

theorem zero_tensor_zero_traffic (p : Nat) : dramTraffic p 0 = 0 := Nat.mul_zero p

theorem launch_zero_overhead (k : Nat) : launchCost k 0 = 0 := Nat.mul_zero k

theorem recompute_saves_one_pass (p t : Nat) (hp : p ≥ 1) :
    dramTraffic (p - 1) t + t = dramTraffic p t := by
  simp [dramTraffic]
  have h1 : (p - 1) * t + 1 * t = (p - 1 + 1) * t := (Nat.add_mul (p - 1) 1 t).symm
  rw [Nat.one_mul] at h1
  rw [h1, Nat.sub_add_cancel hp]

end InductorFusion
