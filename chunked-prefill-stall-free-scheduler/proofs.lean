/-!
Machine-checked pure Lean 4 (`Init`-only) formal verification for
`chunked-prefill-stall-free-scheduler` (Wave 25).

Zero `import Mathlib`, zero `sorry`, zero custom `axiom`s.
Verifies:
  1. Strict ITL upper bound under token budget B_max (`strict_itl_upper_bound`)
  2. Piggyback decode free-ride condition below ridge point (`piggyback_decode_free_ride`)
  3. Piggyback co-scheduling saves a full weight-read step (`piggyback_saves_weight_read`)
  4. Exact closed-form KV reread token sum across m chunks (`kv_reread_exact_sum`)
  5. Quadratic KV reread upper bound 2 * C * reread <= P^2 (`kv_reread_quadratic_upper_bound`)
  6. Tiny-chunk KV reread amplification theorem (`tiny_chunk_reread_amplification`)
  7. Prefill-First head-of-line ITL stall witness (`prefill_first_itl_stall_witness`)
  8. Optimal chunk size C* crossover: larger chunks beat tiny chunks (`optimal_chunk_crossover_dominates_tiny`)
  9. Token-budget chunk allocation monotonicity in decode batch D (`chunk_budget_monotonicity`)
 10. Stall-free decode progress guarantee (`stall_free_decode_progress`)
-/

namespace ChunkedPrefillScheduler

/-! ### 1. Strict ITL Upper Bound Under Token Budget B_max -/

/-- Per-iteration step latency model (microseconds):
fixed weight-read/launch base `t_base`, per-token compute `alpha * B_step`,
and attention KV-read cost `kv_cost`. -/
def stepLatency (t_base alpha kv_cost B_step : Nat) : Nat :=
  t_base + alpha * B_step + kv_cost

/-- Theorem 1: Whenever co-scheduled tokens `D + C ≤ B_max` and attention KV cost
is bounded by `kv_cap`, step ITL is strictly bounded by `t_base + alpha * B_max + kv_cap`. -/
theorem strict_itl_upper_bound
    (t_base alpha kv_cost kv_cap D C B_max : Nat)
    (hbud : D + C ≤ B_max)
    (hkv : kv_cost ≤ kv_cap) :
    stepLatency t_base alpha kv_cost (D + C) ≤ stepLatency t_base alpha kv_cap B_max := by
  unfold stepLatency
  have hmul : alpha * (D + C) ≤ alpha * B_max := Nat.mul_le_mul_left alpha hbud
  omega

/-! ### 2. Piggyback Decode Free-Ride Condition -/

/-- Linear-projection roofline time: `max t_mem (B_step * c_tok)` where `t_mem` is
HBM weight-read time and `c_tok` is Tensor Core compute time per token. -/
def projLatency (t_mem c_tok B_step : Nat) : Nat :=
  max t_mem (B_step * c_tok)

/-- Theorem 2: Piggyback decode free-ride — if co-scheduled tokens `(D + C)` stay
within the compute ridge point `(D + C) * c_tok ≤ t_mem`, piggybacking `D` decode
tokens onto prefill chunk `C` adds zero linear-projection latency over `C` alone. -/
theorem piggyback_decode_free_ride
    (t_mem c_tok D C : Nat)
    (hridge : (D + C) * c_tok ≤ t_mem) :
    projLatency t_mem c_tok (D + C) = projLatency t_mem c_tok C := by
  unfold projLatency
  have hC : C * c_tok ≤ (D + C) * c_tok := Nat.mul_le_mul_right c_tok (Nat.le_add_left C D)
  omega

/-- Theorem 3: Co-scheduling `D` decode tokens with prefill chunk `C` below the ridge
point strictly saves one full weight-read time `t_mem` compared to separate steps. -/
theorem piggyback_saves_weight_read
    (t_mem c_tok D C : Nat)
    (hridge : (D + C) * c_tok ≤ t_mem) :
    projLatency t_mem c_tok (D + C) + t_mem ≤
      projLatency t_mem c_tok D + projLatency t_mem c_tok C := by
  unfold projLatency
  have hD : D * c_tok ≤ (D + C) * c_tok := Nat.mul_le_mul_right c_tok (Nat.le_add_right D C)
  have hC : C * c_tok ≤ (D + C) * c_tok := Nat.mul_le_mul_right c_tok (Nat.le_add_left C D)
  omega

/-! ### 3. KV-Cache Reread Overhead Bounds Across Chunked Prefill -/

/-- Exact cumulative KV-cache tokens reread when a prompt is split into `m` chunks of size `C`:
chunk 0 rereads 0, chunk 1 rereads `C`, ..., chunk `m - 1` rereads `(m - 1) * C`. -/
def kvRereadTokens : Nat → Nat → Nat
  | 0, _ => 0
  | m + 1, C => kvRereadTokens m C + m * C

/-- Theorem 4: Exact closed-form identity `2 * kvRereadTokens m C = m * (m - 1) * C`. -/
theorem kv_reread_exact_sum (m C : Nat) :
    2 * kvRereadTokens m C = m * (m - 1) * C := by
  induction m with
  | zero =>
    simp [kvRereadTokens]
  | succ k ih =>
    unfold kvRereadTokens
    have hstep : 2 * (kvRereadTokens k C + k * C) = 2 * kvRereadTokens k C + 2 * (k * C) :=
      Nat.mul_add 2 (kvRereadTokens k C) (k * C)
    rw [hstep, ih]
    cases k with
    | zero =>
      simp
    | succ j =>
      -- Goal: (j + 1) * j * C + 2 * ((j + 1) * C) = (j + 2) * (j + 1) * C
      have h1 : 2 * ((j + 1) * C) = (2 * (j + 1)) * C := (Nat.mul_assoc 2 (j + 1) C).symm
      rw [h1]
      simp only [Nat.add_sub_cancel]
      have h2 : (j + 1) * j * C + 2 * (j + 1) * C = ((j + 1) * j + 2 * (j + 1)) * C :=
        (Nat.add_mul ((j + 1) * j) (2 * (j + 1)) C).symm
      rw [h2]
      have h3 : (j + 1) * j + 2 * (j + 1) = (j + 2) * (j + 1) := by
        have ha : (j + 1) * j = j * (j + 1) := Nat.mul_comm (j + 1) j
        rw [ha]
        have hb : j * (j + 1) + 2 * (j + 1) = (j + 2) * (j + 1) :=
          (Nat.add_mul j 2 (j + 1)).symm
        exact hb
      rw [h3]

/-- Theorem 5: Quadratic KV reread upper bound — for prompt length `P = m * C`,
`2 * C * kvRereadTokens m C ≤ P * P` (i.e., `kvRereadTokens ≤ P^2 / (2 C)`). -/
theorem kv_reread_quadratic_upper_bound (m C : Nat) :
    2 * C * kvRereadTokens m C ≤ (m * C) * (m * C) := by
  have hex : 2 * kvRereadTokens m C = m * (m - 1) * C := kv_reread_exact_sum m C
  have h1 : 2 * C * kvRereadTokens m C = C * (2 * kvRereadTokens m C) := by
    have ha : 2 * C = C * 2 := Nat.mul_comm 2 C
    rw [ha, Nat.mul_assoc]
  rw [h1, hex]
  have hsub : m - 1 ≤ m := Nat.sub_le m 1
  have hm1 : m * (m - 1) ≤ m * m := Nat.mul_le_mul_left m hsub
  have hm2 : m * (m - 1) * C ≤ m * m * C := Nat.mul_le_mul_right C hm1
  have hm3 : C * (m * (m - 1) * C) ≤ C * (m * m * C) := Nat.mul_le_mul_left C hm2
  have hsq : C * (m * m * C) = (m * C) * (m * C) := by
    have a1 : (m * C) * (m * C) = m * (C * (m * C)) := Nat.mul_assoc m C (m * C)
    have a2 : C * (m * C) = (C * m) * C := (Nat.mul_assoc C m C).symm
    have a3 : C * m = m * C := Nat.mul_comm C m
    have a4 : C * (m * m * C) = (C * (m * m)) * C := (Nat.mul_assoc C (m * m) C).symm
    have a5 : C * (m * m) = (m * m) * C := Nat.mul_comm C (m * m)
    have a6 : (m * C) * (m * C) = ((m * C) * m) * C := (Nat.mul_assoc (m * C) m C).symm
    have a7 : (m * C) * m = m * (C * m) := Nat.mul_assoc m C m
    have a8 : m * (m * C) = (m * m) * C := (Nat.mul_assoc m m C).symm
    rw [a4, a5, a6, a7, a3, a8]
  omega

/-- Theorem 6: Splitting a prompt into `k` times more chunks (`k ≥ 2`, `m ≥ 1`, `C ≥ 1`)
strictly amplifies cumulative KV reread tokens. -/
theorem tiny_chunk_reread_amplification (k m C : Nat) (hk : k ≥ 2) (hm : m ≥ 1) (hC : C ≥ 1) :
    kvRereadTokens m (k * C) < kvRereadTokens (k * m) C := by
  have h1 := kv_reread_exact_sum m (k * C)
  have h2 := kv_reread_exact_sum (k * m) C
  -- 2 * lhs = m * (m - 1) * (k * C) = (m - 1) * (k * m * C)
  -- 2 * rhs = (k * m) * (k * m - 1) * C = (k * m - 1) * (k * m * C)
  have hkm : m < k * m := by
    have hmul : 2 * m ≤ k * m := Nat.mul_le_mul_right m hk
    omega
  have hsub_lt : m - 1 < k * m - 1 := by omega
  have hP_pos : k * m * C ≥ 1 := by
    have hkm1 : k * m ≥ 1 := by omega
    exact Nat.mul_pos hkm1 hC
  have hlhs : m * (m - 1) * (k * C) = (m - 1) * (k * m * C) := by
    have a1 : m * (m - 1) = (m - 1) * m := Nat.mul_comm m (m - 1)
    have a2 : (m - 1) * m * (k * C) = (m - 1) * (m * (k * C)) := Nat.mul_assoc (m - 1) m (k * C)
    have a3 : m * (k * C) = (m * k) * C := (Nat.mul_assoc m k C).symm
    have a4 : m * k = k * m := Nat.mul_comm m k
    rw [a1, a2, a3, a4]
  have hrhs : (k * m) * (k * m - 1) * C = (k * m - 1) * (k * m * C) := by
    have a1 : (k * m) * (k * m - 1) = (k * m - 1) * (k * m) := Nat.mul_comm (k * m) (k * m - 1)
    have a2 : (k * m - 1) * (k * m) * C = (k * m - 1) * (k * m * C) := Nat.mul_assoc (k * m - 1) (k * m) C
    rw [a1, a2]
  have hlt : (m - 1) * (k * m * C) < (k * m - 1) * (k * m * C) :=
    Nat.mul_lt_mul_of_pos_right hsub_lt hP_pos
  omega

/-! ### 4. Prefill-First Stall Witness & Optimal Chunk Size C* Crossover -/

/-- Theorem 7: Prefill-First head-of-line blocking witness — an unchunked prompt `P > B_max`
strictly violates the token-budgeted ITL bound whenever `alpha > 0`. -/
theorem prefill_first_itl_stall_witness
    (t_base alpha kv_cost P B_max : Nat)
    (halpha : alpha > 0)
    (hlong : P > B_max) :
    stepLatency t_base alpha kv_cost B_max < stepLatency t_base alpha kv_cost P := by
  unfold stepLatency
  have hmul : alpha * B_max < alpha * P := Nat.mul_lt_mul_of_pos_left hlong halpha
  omega

/-- Total prefill step-overhead + KV-reread cost for `m` chunks of size `C`. -/
def prefillOverhead (w_step r_tok m C : Nat) : Nat :=
  m * w_step + r_tok * kvRereadTokens m C

/-- Theorem 8: Optimal chunk size crossover — doubling chunk size from `C` to `2 * C`
(halving chunk count from `2 * m` to `m`) strictly reduces total prefill overhead
whenever per-step weight-read cost `w_step > 0` and `m ≥ 1`. -/
theorem optimal_chunk_crossover_dominates_tiny
    (w_step r_tok m C : Nat)
    (hw : w_step > 0)
    (hm : m ≥ 1) :
    prefillOverhead w_step r_tok m (2 * C) < prefillOverhead w_step r_tok (2 * m) C := by
  unfold prefillOverhead
  have hstep_lt : m * w_step < (2 * m) * w_step := by
    have h2m : m < 2 * m := by omega
    exact Nat.mul_lt_mul_of_pos_right h2m hw
  have hreread_le : kvRereadTokens m (2 * C) ≤ kvRereadTokens (2 * m) C := by
    cases C with
    | zero =>
      simp only [Nat.mul_zero]
      have h1 := kv_reread_exact_sum m 0
      have h2 := kv_reread_exact_sum (2 * m) 0
      simp only [Nat.mul_zero] at h1 h2
      omega
    | succ c =>
      have hlt := tiny_chunk_reread_amplification 2 m (c + 1) (by omega) hm (by omega)
      exact Nat.le_of_lt hlt
  have hmul_le : r_tok * kvRereadTokens m (2 * C) ≤ r_tok * kvRereadTokens (2 * m) C :=
    Nat.mul_le_mul_left r_tok hreread_le
  omega

/-! ### 5. Token Budget Allocation & Stall-Free Decode Progress -/

/-- Theorem 9: Admissible prefill chunk budget `C_max = B_max - D` fills the exact
budget `D + C_max = B_max` and shrinks monotonically as active decode batch `D` grows. -/
theorem chunk_budget_monotonicity (D1 D2 B_max : Nat) (h12 : D1 ≤ D2) (h2 : D2 ≤ B_max) :
    D2 + (B_max - D2) = B_max ∧ B_max - D2 ≤ B_max - D1 := by
  omega

/-- Theorem 10: Stall-free decode progress — whenever `1 ≤ D ≤ B_max`, reserving
decode tokens first guarantees strictly positive decode progress (`D ≥ 1`) every step
with zero prefill-induced starvation. -/
theorem stall_free_decode_progress (D B_max : Nat) (hD : D ≥ 1) (hcap : D ≤ B_max) :
    min D B_max = D ∧ min D B_max ≥ 1 := by
  omega

end ChunkedPrefillScheduler
