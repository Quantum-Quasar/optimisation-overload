/-! Machine-checked Lean 4.36.0 core theorems for CUDA cp.async Pipeline Depth -/

namespace CudaCpAsync

def hiddenCycles (stages mmaCycles : Nat) : Nat := (stages - 1) * mmaCycles
def stallCycles (gmemLat stages mmaCycles : Nat) : Nat := gmemLat - hiddenCycles stages mmaCycles
def smemUsed (stages tileKb : Nat) : Nat := stages * tileKb

theorem sync_one_stage_hides_zero (mma : Nat) : hiddenCycles 1 mma = 0 := by
  simp [hiddenCycles]

theorem sync_full_stall (gmem mma : Nat) : stallCycles gmem 1 mma = gmem := by
  simp [stallCycles, hiddenCycles]

theorem hidden_monotone_in_stages (s1 s2 mma : Nat) (h : s1 ≤ s2) :
    hiddenCycles s1 mma ≤ hiddenCycles s2 mma :=
  Nat.mul_le_mul_right mma (Nat.sub_le_sub_right h 1)

theorem stall_antitone_in_stages (gmem s1 s2 mma : Nat) (h : s1 ≤ s2) :
    stallCycles gmem s2 mma ≤ stallCycles gmem s1 mma :=
  Nat.sub_le_sub_left (hidden_monotone_in_stages s1 s2 mma h) gmem

theorem zero_stall_when_little_law_met (gmem stages mma : Nat) (h : gmem ≤ hiddenCycles stages mma) :
    stallCycles gmem stages mma = 0 :=
  Nat.sub_eq_zero_of_le h

theorem smem_monotone_stages (s1 s2 tileKb : Nat) (h : s1 ≤ s2) :
    smemUsed s1 tileKb ≤ smemUsed s2 tileKb :=
  Nat.mul_le_mul_right tileKb h

theorem smem_feasible_bound (s tileKb cap : Nat) (h : s * tileKb ≤ cap) :
    smemUsed s tileKb ≤ cap := h

theorem zero_spill_strictly_better (mma stall spill : Nat) (hs : spill > 0) :
    mma + stall < mma + stall + spill := Nat.lt_add_of_pos_right hs

theorem effective_cycles_ge_mma (mma stall spill : Nat) :
    mma ≤ mma + stall + spill := by
  exact Nat.le_trans (Nat.le_add_right mma stall) (Nat.le_add_right _ spill)

theorem occupancy_reduces_stall (stall occ : Nat) (_ho : occ ≥ 1) :
    stall / occ ≤ stall := Nat.div_le_self stall occ

end CudaCpAsync
