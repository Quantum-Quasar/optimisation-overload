/-!
# Formal Roofline, Crossover & Thermal Proofs for HBM-PIM GEMV Offload
(`pim-hbm-gemv-offload`)

Pure Lean 4 `Init`-core formalization (zero `import Mathlib`, zero `sorry`,
zero custom `axiom`s) proving 8 theorems:

1. `pim_bw_speedup_ceiling`: Idealized memory-bound PIM speedup equals the internal/external HBM bandwidth ratio `alpha = bw_int / bw_ext` (`tGpu = alpha * tPim`).
2. `pim_speedup_with_overhead_le_alpha`: Adding non-negative activation-broadcast / readback overhead `tComm` strictly preserves the bandwidth speedup ceiling (`tGpu ≤ alpha * (tPim + tComm)`).
3. `batch_crossover_exact_inequality`: Exact batch-size crossover inequality `2 * B * bwExt ≤ bwWeight * pPim ↔ B ≤ (bwWeight * pPim) / (2 * bwExt)` for `bwExt > 0`.
4. `pim_regression_past_crossover`: Strictly past crossover (`B > (bwWeight * pPim) / (2 * bwExt)`), naive all-batch PIM compute time strictly exceeds GPU memory time (`2 * B * bwExt > bwWeight * pPim`).
5. `unstriped_reduction_traffic_blowup`: For `R ≥ 2` K-split reduction groups and `outBytes > 0`, un-striped partial-sum traffic `R * outBytes` strictly exceeds bank-striped zero-reduction output traffic `outBytes`.
6. `hybrid_router_dominance`: `HybPIM-BatchRouter` latency `min tPim tGpu` never regresses relative to either Pure PIM or Pure GPU (`min tPim tGpu ≤ tPim ∧ min tPim tGpu ≤ tGpu`).
7. `hybrid_router_strict_regime_split`: When `tPim < tGpu` (decode `B ≤ B*_PIM`), router strictly beats GPU (`min tPim tGpu < tGpu`); when `tGpu ≤ tPim` (prefill / `B > B*_PIM`), router matches GPU (`min tPim tGpu = tGpu`).
8. `thermal_power_envelope_feasibility`: Active PIM channel count `k` drawing `pCh > 0` W each atop baseline DRAM power `pDram ≤ pCap` stays inside stack thermal cap `pCap` iff `k ≤ (pCap - pDram) / pCh`.
-/

namespace PimHbmGemvOffload

/-- Theorem 1: Idealized internal-vs-external HBM bandwidth speedup ceiling.
    If `bwInt = alpha * bwExt` (`bwExt > 0`), `tPim * bwInt = bytes`, and
    `tGpu * bwExt = bytes`, then `tGpu = alpha * tPim`. -/
theorem pim_bw_speedup_ceiling (bytes bwExt alpha tPim tGpu : Nat)
    (hExtPos : 0 < bwExt)
    (hPim : tPim * (alpha * bwExt) = bytes)
    (hGpu : tGpu * bwExt = bytes) :
    tGpu = alpha * tPim := by
  have h1 : tGpu * bwExt = (alpha * tPim) * bwExt := by
    rw [hGpu, ← hPim, Nat.mul_left_comm, Nat.mul_assoc]
  exact Nat.eq_of_mul_eq_mul_right hExtPos h1

/-- Theorem 2: Non-negative broadcast/reduction communication overhead `tComm`
    cannot lift speedup above the internal/external bandwidth multiplier `alpha`. -/
theorem pim_speedup_with_overhead_le_alpha (tPim tGpu tComm alpha : Nat)
    (hIdeal : tGpu = alpha * tPim) :
    tGpu ≤ alpha * (tPim + tComm) := by
  rw [hIdeal, Nat.mul_add]
  exact Nat.le_add_right _ _

/-- Theorem 3: Exact batch-size crossover inequality `B*_PIM = (bwWeight * pPim) / (2 * bwExt)`.
    PIM compute time `≤` GPU memory time iff `B ≤ B*_PIM`. -/
theorem batch_crossover_exact_inequality (B bwExt bwWeight pPim : Nat)
    (hExtPos : 0 < bwExt) :
    2 * B * bwExt ≤ bwWeight * pPim ↔ B ≤ (bwWeight * pPim) / (2 * bwExt) := by
  have hDenPos : 0 < 2 * bwExt := by omega
  have hcomm : 2 * B * bwExt = B * (2 * bwExt) := by
    rw [Nat.mul_comm 2 B, Nat.mul_assoc]
  rw [hcomm]
  exact (Nat.le_div_iff_mul_le hDenPos).symm

/-- Theorem 4: Strict PIM regression past batch crossover `B > B*_PIM`. -/
theorem pim_regression_past_crossover (B bwExt bwWeight pPim : Nat)
    (hExtPos : 0 < bwExt)
    (hPast : (bwWeight * pPim) / (2 * bwExt) < B) :
    bwWeight * pPim < 2 * B * bwExt := by
  have hiff := batch_crossover_exact_inequality B bwExt bwWeight pPim hExtPos
  have hnot : ¬ (2 * B * bwExt ≤ bwWeight * pPim) := by
    intro hle
    have hble := hiff.mp hle
    omega
  omega

/-- Theorem 5: Un-striped K-split cross-bank partial-sum traffic strictly exceeds
    bank-striped zero-reduction output traffic whenever `R ≥ 2` and `outBytes > 0`. -/
theorem unstriped_reduction_traffic_blowup (R outBytes : Nat)
    (hR : 2 ≤ R) (hOut : 0 < outBytes) :
    outBytes < R * outBytes := by
  have h1 : 2 * outBytes ≤ R * outBytes := Nat.mul_le_mul_right outBytes hR
  omega

/-- Theorem 6: `HybPIM-BatchRouter` latency `min tPim tGpu` dominates both Pure PIM and Pure GPU. -/
theorem hybrid_router_dominance (tPim tGpu : Nat) :
    min tPim tGpu ≤ tPim ∧ min tPim tGpu ≤ tGpu := by
  exact ⟨Nat.min_le_left tPim tGpu, Nat.min_le_right tPim tGpu⟩

/-- Theorem 7: Strict regime split of `HybPIM-BatchRouter`:
    beats GPU in decode (`tPim < tGpu`), matches GPU in prefill / large-batch (`tGpu ≤ tPim`). -/
theorem hybrid_router_strict_regime_split (tPim tGpu : Nat) :
    (tPim < tGpu → min tPim tGpu < tGpu) ∧ (tGpu ≤ tPim → min tPim tGpu = tGpu) := by
  constructor
  · intro hlt
    rw [Nat.min_eq_left (Nat.le_of_lt hlt)]
    exact hlt
  · intro hle
    exact Nat.min_eq_right hle

/-- Theorem 8: Thermal power envelope feasibility bound.
    `k` active PIM channels drawing `pCh > 0` W atop `pDram ≤ pCap` stay within
    thermal envelope `pCap` iff `k ≤ (pCap - pDram) / pCh`. -/
theorem thermal_power_envelope_feasibility (k pCh pDram pCap : Nat)
    (hChPos : 0 < pCh) (hBase : pDram ≤ pCap) :
    pDram + k * pCh ≤ pCap ↔ k ≤ (pCap - pDram) / pCh := by
  have hsub : pDram + k * pCh ≤ pCap ↔ k * pCh ≤ pCap - pDram := by omega
  rw [hsub]
  exact (Nat.le_div_iff_mul_le hChPos).symm

end PimHbmGemvOffload
