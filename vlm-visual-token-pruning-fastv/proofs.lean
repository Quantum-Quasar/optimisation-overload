/-!
# Formal Proofs: Early-Layer Attention-Guided Visual Token Pruning (FastV)
Pure Lean 4.36.0 core (`Init` only, zero Mathlib, zero custom axioms).
-/

namespace VlmVisualTokenPruningFastV

/-- Effective token-layer cost across `L` layers with pruning at layer `K` from `nFull` to `nPruned`. -/
def tokenLayerCost (L K nFull nPruned : Nat) : Nat :=
  K * nFull + (L - K) * nPruned

/-- Full dense token-layer cost without pruning. -/
def denseTokenLayerCost (L nFull : Nat) : Nat :=
  L * nFull

/-- Theorem 1: Pruning at layer `K < L` with `nPruned < nFull` strictly reduces token-layer cost. -/
theorem fastv_strictly_reduces_cost (L K nFull nPruned : Nat)
    (hK : K < L) (hn : nPruned < nFull) :
    tokenLayerCost L K nFull nPruned < denseTokenLayerCost L nFull := by
  unfold tokenLayerCost denseTokenLayerCost
  have hsplit : L * nFull = K * nFull + (L - K) * nFull := by
    rw [← Nat.add_mul]
    have hadd : K + (L - K) = L := by omega
    rw [hadd]
  rw [hsplit]
  have hlt : (L - K) * nPruned < (L - K) * nFull :=
    Nat.mul_lt_mul_of_pos_left hn (by omega)
  omega

/-- Theorem 2: Exact token-layers saved by FastV is `(L - K) * (nFull - nPruned)`. -/
theorem fastv_exact_savings (L K nFull nPruned : Nat)
    (hK : K ≤ L) (hn : nPruned ≤ nFull) :
    denseTokenLayerCost L nFull - tokenLayerCost L K nFull nPruned =
      (L - K) * (nFull - nPruned) := by
  unfold tokenLayerCost denseTokenLayerCost
  have hsplit : L * nFull = K * nFull + (L - K) * nFull := by
    rw [← Nat.add_mul]
    have hadd : K + (L - K) = L := by omega
    rw [hadd]
  have hsub : (L - K) * (nFull - nPruned) = (L - K) * nFull - (L - K) * nPruned :=
    Nat.mul_sub_left_distrib (L - K) nFull nPruned
  have hle : (L - K) * nPruned ≤ (L - K) * nFull := Nat.mul_le_mul_left (L - K) hn
  rw [hsplit, hsub]
  omega

/-- Theorem 3: Zero pruning (`nPruned = nFull`) recovers exact dense cost. -/
theorem zero_pruning_exact_identity (L K nFull : Nat) (hK : K ≤ L) :
    tokenLayerCost L K nFull nFull = denseTokenLayerCost L nFull := by
  unfold tokenLayerCost denseTokenLayerCost
  rw [← Nat.add_mul]
  have hadd : K + (L - K) = L := by omega
  rw [hadd]

/-- Theorem 4: Concrete 32-layer VLM (`N_v=1024, N_t=64`, `K=2`, 25% keep -> `N_p=320`) saves > 65%. -/
theorem fastv_k2_saves_over_65pct :
    100 * tokenLayerCost 32 2 1088 320 < 35 * denseTokenLayerCost 32 1088 := by
  decide

/-- Theorem 5: High-res 32-layer VLM (`N_v=2304, N_t=64`, `K=2`, 25% keep -> `N_p=640`) saves > 67%. -/
theorem fastv_highres_saves_over_67pct :
    100 * tokenLayerCost 32 2 2368 640 < 33 * denseTokenLayerCost 32 2368 := by
  decide

/-- Theorem 6: Dead End D3 — Late pruning at `K=24` of 32 layers cannot save even 25% of cost. -/
theorem late_prune_k24_cannot_reach_25pct :
    75 * denseTokenLayerCost 32 1088 < 100 * tokenLayerCost 32 24 1088 320 := by
  decide

/-- Theorem 7: Earlier pruning (`K1 <= K2`) always costs less than or equal to later pruning. -/
theorem earlier_prune_monotone (L K1 K2 nFull nPruned : Nat)
    (h12 : K1 ≤ K2) (h2L : K2 ≤ L) (hn : nPruned ≤ nFull) :
    tokenLayerCost L K1 nFull nPruned ≤ tokenLayerCost L K2 nFull nPruned := by
  unfold tokenLayerCost
  have hsplit1 : K2 * nFull = K1 * nFull + (K2 - K1) * nFull := by
    rw [← Nat.add_mul]
    have hadd : K1 + (K2 - K1) = K2 := by omega
    rw [hadd]
  have hsplit2 : (L - K1) * nPruned = (K2 - K1) * nPruned + (L - K2) * nPruned := by
    rw [← Nat.add_mul]
    have hadd : (K2 - K1) + (L - K2) = L - K1 := by omega
    rw [hadd]
  have hle : (K2 - K1) * nPruned ≤ (K2 - K1) * nFull := Nat.mul_le_mul_left (K2 - K1) hn
  rw [hsplit1, hsplit2]
  omega

/-- Theorem 8: Spatial-Anchor budget conservation (`anchorK + attnK = totalKept`). -/
theorem spatial_anchor_budget_conservation (totalKept anchorK : Nat) (h : anchorK ≤ totalKept) :
    anchorK + (totalKept - anchorK) = totalKept := by
  omega

/-- Theorem 9: Quadratic attention FLOPs reduction when keeping 25% of visual tokens (`16x` attn drop). -/
theorem quarter_tokens_16x_attention_reduction (n : Nat) :
    16 * (n * n) = (4 * n) * (4 * n) := by
  have h1 : (4 * n) * (4 * n) = 4 * (n * (4 * n)) := Nat.mul_assoc 4 n (4 * n)
  have h2 : n * (4 * n) = 4 * (n * n) := by
    rw [← Nat.mul_assoc, Nat.mul_comm n 4, Nat.mul_assoc]
  rw [h1, h2, ← Nat.mul_assoc 4 4 (n * n)]

/-- Theorem 10: Token-layer cost is monotone in kept token count `nPruned`. -/
theorem cost_monotone_in_kept (L K nFull p1 p2 : Nat) (h : p1 ≤ p2) :
    tokenLayerCost L K nFull p1 ≤ tokenLayerCost L K nFull p2 := by
  unfold tokenLayerCost
  have hmul : (L - K) * p1 ≤ (L - K) * p2 := Nat.mul_le_mul_left (L - K) h
  omega

end VlmVisualTokenPruningFastV
