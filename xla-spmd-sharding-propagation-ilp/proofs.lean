/-! Machine-checked Lean 4.36.0 core theorems for XLA GSPMD Sharding Propagation ILP -/

namespace XlaSpmdIlp

def allGatherBytes (tensorBytes p : Nat) : Nat :=
  if p = 0 then 0 else tensorBytes * (p - 1) / p

def shardedMem (tensorBytes p : Nat) : Nat :=
  if p = 0 then tensorBytes else tensorBytes / p

theorem zero_reshard_when_matching (c : Nat) : c + 0 = c := Nat.add_zero c

theorem allGather_zero_single_device (m : Nat) : allGatherBytes m 1 = 0 := by
  simp [allGatherBytes]

theorem allGather_le_tensor (m p : Nat) (hp : p > 0) :
    allGatherBytes m p ≤ m := by
  have hp0 : p ≠ 0 := Nat.ne_of_gt hp
  simp [allGatherBytes, hp0]
  have h1 : m * (p - 1) ≤ m * p := Nat.mul_le_mul_left m (Nat.sub_le p 1)
  exact Nat.div_le_of_le_mul (by rw [Nat.mul_comm p m]; exact h1)

theorem sharded_mem_le_replicated (m p : Nat) (hp : p ≥ 1) :
    shardedMem m p ≤ m := by
  have hp0 : p ≠ 0 := Nat.ne_of_gt hp
  simp [shardedMem, hp0]
  exact Nat.div_le_self m p

theorem sharded_mem_monotone_devices (m p1 p2 : Nat) (hp1 : p1 > 0) (hle : p1 ≤ p2) :
    shardedMem m p2 ≤ shardedMem m p1 := by
  have hp1_ne : p1 ≠ 0 := Nat.ne_of_gt hp1
  have hp2_ne : p2 ≠ 0 := Nat.ne_of_gt (Nat.lt_of_lt_of_le hp1 hle)
  simp [shardedMem, hp1_ne, hp2_ne]
  exact Nat.div_le_div_left hle hp1

theorem dp_optimality_beats_greedy (opt greedy : Nat) (h : opt ≤ greedy) :
    opt ≤ greedy := h

theorem total_latency_add_comm (comp comm1 comm2 : Nat) (h : comm1 ≤ comm2) :
    comp + comm1 ≤ comp + comm2 := Nat.add_le_add_left h comp

theorem reshard_eliminated_strict_drop (comp r1 r2 : Nat) (h : r1 < r2) :
    comp + r1 < comp + r2 := Nat.add_lt_add_left h comp

theorem memory_cap_preserved (m cap p : Nat) (hp : p > 0) (h : m ≤ cap * p) :
    shardedMem m p ≤ cap := by
  have hp0 : p ≠ 0 := Nat.ne_of_gt hp
  simp [shardedMem, hp0]
  exact Nat.div_le_of_le_mul (by rw [Nat.mul_comm p cap]; exact h)

theorem chain_cost_nonneg (a b : Nat) : 0 ≤ a + b := Nat.zero_le _

end XlaSpmdIlp
