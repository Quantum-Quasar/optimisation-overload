# Ledger: Modality-Aware MoE Routing & Token-Budget Allocation for Early-Fusion Omni Models
- **Directory:** `omni-modal-early-fusion-routing/`
- **Audit Section(s):** `Wave 47 — Modality-Aware MoE Expert Routing & Token-Budget Allocation for Unified Early-Fusion Omni Models`
- **Verification Contract:** `python3 omni-modal-early-fusion-routing/verify.py` (`PASS`)
- **Last Updated:** Wave 47 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`ModSinkhorn-MoE`** (Modality-Stratified Sinkhorn-Equilibrium Routing) | `[PROMISING]` | **`0.0000`** minority drop (vs `0.5850` F1), **`0.0033`** load CV, **`1.00`** cross-modal fusion, **`4.41x`** lower semantic loss vs F1 (`0.2281` vs `1.0055`) | **Yes** (`2.22e-16` row / `7.11e-15` col Sinkhorn FP64 parity; 8 Lean 4 theorems) | Breaks when micro-batch has $N_m < E/2$ minority tokens (requires cross-microbatch smoothing) |
| **`InfoBudget-Omni`** (Information-Density Adaptive Token-Budget Allocator + ModSinkhorn) | `[PROMISING]` | **`2.19x`** MoE FLOPs reduction (`0.456x` ratio), **`0.0000`** minority drop, **`1.00`** fusion, **`4.57x`** lower loss vs F1 (`0.2199` vs `1.0055`) & **`3.48x`** vs F3 (`0.7652`) | **Yes** (`0` minority drops; Lean Theorem 4 FLOPs certificate) | Gains narrow on ultra-high-motion video where $>90\%$ of patches exceed novelty threshold |
| **`Global-TopK-Unconstrained`** (F1) | `[NOT PROMISING]` | `58.50%` minority Text+Audio drop rate, `1.0055` semantic loss (`4.41x` worse) | Yes | Visual token flood (`87.5%` of sequence) saturates hot experts and starves minority modalities (`global_topk_minority_starvation`) |
| **`Hard-Modality-Siloed-MoE`** (F2) | `[NOT PROMISING]` | `0.00` cross-modal fusion, `0.9215` expert load CV, `0.7049` semantic loss (`3.09x` worse) | Yes | Disjoint static silos block cross-modal grounding and idle up to 75% of experts (`siloed_moe_idle_waste`) |
| **`Uniform-Random-Token-Pruning`** (F3) | `[NOT PROMISING]` | `50.20%` minority drop rate, `0.7652` semantic loss (`3.48x` worse than Algo 2) | Yes | Modality-blind pruning destroys dense Text+Audio tokens equally with static video background (`uniform_pruning_destroys_minority`) |

## Reusable Verified Primitives (For Other Problems)
- **`sinkhorn_balanced_assignment` (`omni-modal-early-fusion-routing/simulator.py`)**: FP64 doubly-scaled Sinkhorn-Knopp optimal transport router (`2.22e-16` row error, `7.11e-15` column error) reusable across any MoE load-balancing or multi-tenant expert scheduling lab.
- **`stratified_floor_zero_drop` & `infobudget_strict_flops_reduction` (`omni-modal-early-fusion-routing/proofs.lean`)**: Machine-checked Lean 4.36.0 zero-drop capacity and bypass-FLOPs reduction certificates.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `regime_inversion`
  - **`strategy`:** Standard global Top-2 MoE routing with fixed per-expert capacity factor `1.0` (`Global-TopK-Unconstrained`).
  - **`breaks_at`:** When visual tokens exceed `87.5%` of an interleaved Omni sequence (`896/1024`), hot experts saturate before Text/Audio tokens are served, causing `58.50%` minority drop rate and `4.41x` semantic loss degradation (`1.0055` vs `0.2281`).
  - **`salvage`:** Top-2 expert affinity scoring remains optimal *after* per-modality Sinkhorn balancing (`ModSinkhorn-MoE`).
  - **`closeness`:** Only viable when all modalities have balanced token counts (`25%` each) or capacity factor exceeds `3.0` (which bloats All-to-All communication 3x).
- **`kind`:** `counterexample`
  - **`strategy`:** Partitioning $E=16$ experts into 4 static disjoint modality silos (`Hard-Modality-Siloed-MoE`).
  - **`breaks_at`:** Cross-modal expert co-activation drops to `0.00` (eliminating early-fusion alignment) and skewed 64/64/256/640 batches spike expert load CV to `0.9215` (wasting up to 75% of experts on unimodal bursts).
  - **`salvage`:** Modality-specific specialist bias terms can still be added *softly* inside shared Sinkhorn routing without hard partitioning.
  - **`closeness`:** Only acceptable in late-fusion encoder-only pipelines where cross-modal alignment is deferred to a separate cross-attention stack.
- **`kind`:** `false_step`
  - **`strategy`:** Uniform 50% random token pruning (`Uniform-Random-Token-Pruning`) to meet a 2x FLOPs cap.
  - **`breaks_at`:** Randomly discards `50.20%` of dense Text+Audio tokens (`6x`–`10x` higher semantic density than static video patches), inflating semantic loss `3.48x` (`0.7652` vs `0.2199`).
  - **`salvage`:** Bypassing low-novelty visual patches via a `0.05x` residual gate (`InfoBudget-Omni`) achieves an even stronger `2.19x` FLOPs cut (`0.456x`) with `0.0000` minority drops.
  - **`closeness`:** Only safe when applied strictly to redundant homogeneous visual patches after modality-aware novelty filtering.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `InfoBudget-Omni` with FP8/FP4 All-to-All expert dispatch to cut multimodal MoE communication bandwidth >4x.
- [ ] Extend `ModSinkhorn-MoE` with dynamic online temperature annealing for streaming 100k-token audio-video contexts.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 47 (Omni-Modal Early-Fusion MoE Routing):** `[Empirical Note — Promising]` `ModSinkhorn-MoE` + `InfoBudget-Omni` eliminates minority Text+Audio token drops (`0.0000` vs `0.5850` global Top-2), cuts MoE FLOPs `2.19x` (`0.456x` ratio), maintains `1.00` cross-modal fusion and `0.0033`–`0.0208` load CV, and reduces semantic loss `4.57x` vs global Top-2 (`0.2199` vs `1.0055`), `3.21x` vs hard silos, and `3.48x` vs uniform pruning (8 Lean 4 theorems verified). `[Empirical Note — Not Promising]` Global Top-2 drops `58.5%` of Text/Audio tokens, hard silos kill cross-modal fusion (`0.00`, `0.9215` CV), and uniform pruning destroys `50.2%` of minority tokens.
