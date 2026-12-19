/-! Machine-checked Lean 4.36.0 core theorems for FlashInfer JIT Paged-KV Dispatch -/

namespace FlashInferJit

def ceilDiv (a b : Nat) : Nat := if b = 0 then 0 else (a + b - 1) / b

theorem split_reduces_max_work (s k : Nat) :
    s / k ≤ s := Nat.div_le_self s k

theorem split_monotone_in_k (s k1 k2 : Nat) (hk1 : k1 > 0) (hle : k1 ≤ k2) :
    s / k2 ≤ s / k1 := Nat.div_le_div_left hle hk1

theorem ceilDiv_zero_num (b : Nat) (hb : b > 0) : ceilDiv 0 b = 0 := by
  have hb0 : b ≠ 0 := Nat.ne_of_gt hb
  simp [ceilDiv, hb0]
  exact Nat.sub_lt hb Nat.zero_lt_one

theorem work_conservation_div_mod (s k : Nat) :
    k * (s / k) + s % k = s := Nat.div_add_mod s k

theorem single_wave_count (ctas sms : Nat) (hs : sms > 0) (hle : ctas ≤ sms) (hc : ctas > 0) :
    ceilDiv ctas sms = 1 := by
  have hs0 : sms ≠ 0 := Nat.ne_of_gt hs
  simp [ceilDiv, hs0]
  have h1 : 1 * sms ≤ ctas + sms - 1 := by omega
  have h2 : ctas + sms - 1 < (1 + 1) * sms := by omega
  have hge : 1 ≤ (ctas + sms - 1) / sms := (Nat.le_div_iff_mul_le hs).mpr h1
  have hlt : (ctas + sms - 1) / sms < 2 := (Nat.div_lt_iff_lt_mul hs).mpr h2
  omega

theorem straggler_dominates_wave (m1 m2 t : Nat) (h : m1 ≤ m2) :
    m1 * t ≤ m2 * t := Nat.mul_le_mul_right t h

theorem balanced_strictly_faster (m1 m2 t : Nat) (h : m1 < m2) (ht : t > 0) :
    m1 * t < m2 * t := Nat.mul_lt_mul_of_pos_right h ht

theorem page_aligned_div (pages pageSize : Nat) (hp : pageSize > 0) :
    (pages * pageSize) / pageSize = pages := Nat.mul_div_cancel pages hp

theorem overhead_plus_compute_monotone (c1 c2 o : Nat) (h : c1 ≤ c2) :
    c1 + o ≤ c2 + o := Nat.add_le_add_right h o

theorem zero_tokens_zero_latency (t : Nat) : 0 * t = 0 := Nat.zero_mul t

end FlashInferJit
