/-
Machine-checked Lean 4 core (`Init`) proofs for `cxl3-pooled-memory-coherency-overhead` (Wave 33).
Pure Lean 4 Init only (no external libraries, no admitted goals, no custom axioms).

Formalizes:
1. Zero back-invalidation (`BI-SnpInv`) traffic for immutable read-only KV pages (`immutable_kv_zero_back_invalidation`)
2. Multi-host coherent RW back-invalidation storm super-linear scaling (`coherency_storm_superlinear_scaling`)
3. NUMA / CXL 3.0 hop latency amortization bound under hot-tier hit rate (`numa_latency_amortization_bound`)
4. Multi-host pool capacity statistical multiplexing savings & conservation (`pool_capacity_multiplexing_factor`)
5. Hot-page promotion exact break-even reuse count (`hot_page_promotion_breakeven_reuse`)
6. Naive unthrottled migration thrashing latency inversion (`unthrottled_migration_thrashing_inversion`)
7. CXL 3.0 link bandwidth headroom conservation under zero BI snoops (`cxl_link_bandwidth_conservation`)
8. Read-only KV pinning strict latency dominance over coherent RW sharing (`ro_pinning_vs_rw_latency_dominance`)
-/

namespace CXL3PooledMemoryCoherency

/-- Back-invalidation (`BI-SnpInv`) message count for `writes` updates to cachelines
shared across `sharers` CXL 3.0 hosts. -/
def biSnoopTraffic (writes sharers : Nat) : Nat :=
  writes * (sharers - 1)

/-- Theorem 1: Zero back-invalidation traffic for immutable read-only KV pages.
When KV prefix pages are sealed read-only (`writes = 0`), CXL 3.0 `BI-SnpInv` traffic is
identically `0`, strictly less than coherent read-write sharing whenever `writes_rw ≥ 1`
and `sharers ≥ 2`. -/
theorem immutable_kv_zero_back_invalidation
    (writes_rw sharers : Nat)
    (hw : writes_rw ≥ 1)
    (hs : sharers ≥ 2) :
    biSnoopTraffic 0 sharers = 0 ∧
    biSnoopTraffic 0 sharers < biSnoopTraffic writes_rw sharers := by
  unfold biSnoopTraffic
  constructor
  · simp
  · have hs1 : 1 ≤ sharers - 1 := by omega
    have hpos : 1 * 1 ≤ writes_rw * (sharers - 1) := Nat.mul_le_mul hw hs1
    omega

/-- Theorem 2: Multi-host coherent RW back-invalidation storm super-linear scaling.
If `H ≥ 3` hosts each perform `w ≥ 1` coherent writes to shared KV metadata/pages
cached by all `H` hosts, total BI-SnpInv traffic `H * w * (H - 1)` strictly exceeds
linear per-host write volume `H * w` (growing quadratically `O(H^2)`). -/
theorem coherency_storm_superlinear_scaling
    (H w : Nat) (hH : H ≥ 3) (hw : w ≥ 1) :
    H * w < biSnoopTraffic (H * w) H ∧
    2 * (H * w) ≤ biSnoopTraffic (H * w) H := by
  unfold biSnoopTraffic
  have hH1 : 1 ≤ H := by omega
  have hhw : 1 * 1 ≤ H * w := Nat.mul_le_mul hH1 hw
  have hge2 : H - 1 ≥ 2 := by omega
  have h2 : 2 * (H * w) ≤ (H * w) * (H - 1) := by
    rw [Nat.mul_comm 2 (H * w)]
    exact Nat.mul_le_mul_left (H * w) hge2
  constructor <;> omega

/-- Theorem 3: NUMA / CXL 3.0 hop latency amortization bound.
Given local tier latency `L_loc`, remote CXL 3.0 hop latency `L_cxl > L_loc`, and
hot-tier hit rates `a1 < a2 ≤ D` (denominator `D ≥ 1`):
1. Higher local hit rate strictly lowers average access latency numerator:
   `a2 * L_loc + (D - a2) * L_cxl < a1 * L_loc + (D - a1) * L_cxl`.
2. Any positive hit rate (`a2 ≥ 1`) strictly improves upon pure remote CXL latency `D * L_cxl`. -/
theorem numa_latency_amortization_bound
    (a1 a2 D L_loc L_cxl : Nat)
    (hlat : L_loc < L_cxl)
    (hinc : a1 < a2)
    (hle : a2 ≤ D) :
    a2 * L_loc + (D - a2) * L_cxl < a1 * L_loc + (D - a1) * L_cxl ∧
    a2 * L_loc + (D - a2) * L_cxl < D * L_cxl := by
  have hdiff : D - a1 = (D - a2) + (a2 - a1) := by omega
  have ha2 : a2 = a1 + (a2 - a1) := by omega
  have hl : a2 * L_loc = a1 * L_loc + (a2 - a1) * L_loc := by
    conv => lhs; rw [ha2]
    exact Nat.add_mul a1 (a2 - a1) L_loc
  have hr : (D - a1) * L_cxl = (D - a2) * L_cxl + (a2 - a1) * L_cxl := by
    conv => lhs; rw [hdiff]
    exact Nat.add_mul (D - a2) (a2 - a1) L_cxl
  have hstep : (a2 - a1) * L_loc < (a2 - a1) * L_cxl :=
    Nat.mul_lt_mul_of_pos_left hlat (by omega)
  have h1 : a2 * L_loc + (D - a2) * L_cxl < a1 * L_loc + (D - a1) * L_cxl := by
    omega
  have h2 : a2 * L_loc + (D - a2) * L_cxl < D * L_cxl := by
    have hsplit : a2 * L_cxl + (D - a2) * L_cxl = D * L_cxl := by
      rw [← Nat.add_mul, Nat.add_sub_cancel' hle]
    have hlt : a2 * L_loc < a2 * L_cxl := Nat.mul_lt_mul_of_pos_left hlat (by omega)
    omega
  exact ⟨h1, h2⟩

/-- Theorem 4: Multi-host pool capacity statistical multiplexing factor & conservation.
Across `H` hosts with per-host peak KV demand `P_peak`, isolated DRAM requires
`H * P_peak`. A shared CXL 3.0 pool of size `M_pool = H * P_avg + M_burst` satisfying
`M_pool < H * P_peak` achieves exact memory conservation `(M_pool + saved = H * P_peak)`
and strict positive memory reduction (`saved ≥ 1`). -/
theorem pool_capacity_multiplexing_factor
    (H P_avg P_peak M_burst : Nat)
    (hsave : H * P_avg + M_burst < H * P_peak) :
    (H * P_avg + M_burst) + (H * P_peak - (H * P_avg + M_burst)) = H * P_peak ∧
    H * P_peak - (H * P_avg + M_burst) ≥ 1 := by
  constructor <;> omega

/-- Theorem 5: Hot-page promotion exact break-even reuse count.
Promoting a KV page from CXL 3.0 to local tier pays DMA migration cost `C_mig` and saves
`L_cxl - L_loc` latency on each of `r` subsequent reuses.
Promotion strictly beats reading from CXL (`C_mig + r * L_loc < r * L_cxl`)
if and only if `C_mig < r * (L_cxl - L_loc)`. -/
theorem hot_page_promotion_breakeven_reuse
    (C_mig r L_loc L_cxl : Nat) (hlat : L_loc ≤ L_cxl) :
    C_mig + r * L_loc < r * L_cxl ↔
    C_mig < r * (L_cxl - L_loc) := by
  have hsplit : r * (L_cxl - L_loc) + r * L_loc = r * L_cxl := by
    rw [← Nat.mul_add, Nat.sub_add_cancel hlat]
  omega

/-- Theorem 6: Naive unthrottled migration thrashing latency inversion (graveyard theorem).
Promoting a cold page whose reuse count `r` falls below break-even (`r * (L_cxl - L_loc) < C_mig`)
makes total latency `C_mig + r * L_loc` strictly worse than leaving the page in CXL (`r * L_cxl`). -/
theorem unthrottled_migration_thrashing_inversion
    (C_mig r L_loc L_cxl : Nat)
    (hlat : L_loc ≤ L_cxl)
    (hcold : r * (L_cxl - L_loc) < C_mig) :
    r * L_cxl < C_mig + r * L_loc := by
  have hsplit : r * (L_cxl - L_loc) + r * L_loc = r * L_cxl := by
    rw [← Nat.mul_add, Nat.sub_add_cancel hlat]
  omega

/-- Theorem 7: CXL 3.0 link bandwidth headroom conservation under zero BI snoops.
Eliminating back-invalidation traffic (`B_bi ≥ 1 → 0`) strictly increases available
CXL 3.0 link bandwidth headroom for KV reads and hot-page migrations. -/
theorem cxl_link_bandwidth_conservation
    (B_cap B_kv B_bi : Nat)
    (hfit : B_kv + B_bi ≤ B_cap)
    (hbi : B_bi ≥ 1) :
    B_cap - (B_kv + B_bi) < B_cap - B_kv ∧
    (B_cap - B_kv) - (B_cap - (B_kv + B_bi)) = B_bi := by
  constructor <;> omega

/-- Theorem 8: Read-only KV pinning strict latency dominance over coherent RW sharing.
When coherent RW sharing incurs positive BI-SnpInv stall `L_bi ≥ 1` on top of CXL hop
latency `L_cxl`, read-only immutable KV access (`L_cxl`) strictly dominates RW sharing,
and hot-tier pinning (`a ≥ 1`, `L_loc < L_cxl`) widens the latency advantage further. -/
theorem ro_pinning_vs_rw_latency_dominance
    (a D L_loc L_cxl L_bi : Nat)
    (ha : a ≥ 1)
    (hle : a ≤ D)
    (hlat : L_loc < L_cxl)
    (hbi : L_bi ≥ 1) :
    a * L_loc + (D - a) * L_cxl < D * L_cxl ∧
    D * L_cxl < D * (L_cxl + L_bi) := by
  have h1 : a * L_loc + (D - a) * L_cxl < D * L_cxl := by
    have hsplit : a * L_cxl + (D - a) * L_cxl = D * L_cxl := by
      rw [← Nat.add_mul, Nat.add_sub_cancel' hle]
    have hlt : a * L_loc < a * L_cxl := Nat.mul_lt_mul_of_pos_left hlat ha
    omega
  have h2 : D * L_cxl < D * (L_cxl + L_bi) := by
    have hD : D ≥ 1 := by omega
    exact Nat.mul_lt_mul_of_pos_left (by omega) hD
  exact ⟨h1, h2⟩

end CXL3PooledMemoryCoherency
