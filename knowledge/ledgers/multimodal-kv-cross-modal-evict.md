# Ledger: Multimodal KV-Cache Cross-Modal Visual-vs-Text Eviction Budget Allocation
- **Directory:** `multimodal-kv-cross-modal-evict/`
- **Audit Section(s):** `Wave 79 — Multimodal KV-Cache Cross-Modal Visual-vs-Text Eviction Budget Allocation`
- **Verification Contract:** `python3 multimodal-kv-cross-modal-evict/verify.py` (`PASS`), `/usr/bin/lean multimodal-kv-cross-modal-evict/proofs.lean` (`PASS`), `pytest -q multimodal-kv-cross-modal-evict/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 79 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`CrossModal-Lagrange-BudgetAlloc`** | `[PROMISING]` | `75%` KV memory reduction (`4.0x`) with `>=75%` text retention and `>1.5x` lower L2 error than proportional split. | Bounded (`<1e-13` at 100% KV) | Pure global top-k can under-allocate earlier images if recent image dominates attention |
| **`CrossModal-DualSink-AnchorH2O`** | `[PROMISING]` | `75%` KV memory reduction (`4.0x`) with `>=0.95` multi-image recall, `>=75%` text retention, and certified L2 error bound. | Bounded (`<1e-13` at 100% KV) | Prevents whole-image amnesia across 4–8 images/frames |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving KV conservation, `4x` compression, D1 text starvation, and marginal-gain swap optimality. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Proportional-UniformSplit-Evict`** | `[NOT PROMISING]` | Evicts `>=70%` of text KV, inflating attention L2 error by `>1.5x`. | Lossy | Ignores massive per-token semantic density asymmetry between text and vision |
| **Dead End D2: `VisionSelfAttn-Only-Evict`** | `[NOT PROMISING]` | Collapses cross-modal visual recall below `0.35`. | Lossy | Vision-to-vision self-attention favors uniform background patches over queried objects |
| **Dead End D3: `TextOnly-GreedyPin-ZeroVisual`** | `[NOT PROMISING]` | Collapses multi-image recall below `0.35`. | Lossy | Recency-only visual tail wipes out earlier images in multi-image context |

## Reusable Verified Primitives (For Other Problems)
- **`select_dual_sink_anchor_h2o` + `_evaluate_kept_subset`** (`multimodal-kv-cross-modal-evict/simulator.py`): Dual-modality sink+anchor KV budget allocator + certified L2 bound `2*(1-mass_S)*max||V||_2`.
- **Lean 4.36.0 Cross-Modal KV Theorems (`multimodal-kv-cross-modal-evict/proofs.lean`)**: 10 zero-dependency theorems (`kv_eviction_exact_conservation`, `proportional_split_starves_text_concrete`, `marginal_gain_swap_strictly_improves`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D1 — Partition a 25% KV cache budget proportionally to raw visual/text input lengths ($B_v/B = N_v/N$).
  - **`breaks_at`:** When visual tokens are 80–90% of prefill length, proportional splitting evicts `75%` of text tokens (`<=30%` text retention), inflating text-query attention L2 error by `>1.5x`.
  - **`salvage`:** Within-modality attention ranking remains valid once cross-modal budget partitioning is corrected.
  - **`closeness`:** Equalize marginal attention mass across modalities (`CrossModal-Lagrange-BudgetAlloc`).
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D2 — Score visual KV tokens using vision-to-vision self-attention instead of text-to-vision cross-modal attention.
  - **`breaks_at`:** Uniform background/border patches exhibit high vision self-similarity (`0.75–0.99`) while small queried foreground objects score `<0.18`, collapsing cross-modal visual recall `< 0.35`.
  - **`salvage`:** Visual token eviction at 75%+ compression is safe when ranked strictly by text-to-vision attention + per-image anchors.
  - **`closeness`:** Switch scoring to text-to-vision attention (`CrossModal-DualSink-AnchorH2O`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `CrossModal-DualSink-AnchorH2O` with `FastV-SpatialAnchor-Budgeted` (`vlm-visual-token-pruning-fastv/`) for end-to-end prefill+decode VLM memory/compute compression.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 79 (Multimodal KV Cross-Modal Eviction):** `[Empirical Note — Promising]` `CrossModal-Lagrange-BudgetAlloc` and `CrossModal-DualSink-AnchorH2O` achieve `75%` (`4.0x`) KV compression with `>=0.95` multi-image recall, `>=75%` text retention, certified L2 attention bounds, and `10` Lean 4.36.0 proofs (`multimodal-kv-cross-modal-evict/`).
- **Wave 79:** `[Empirical Note — Not Promising / Falsified]` Length-proportional modality splitting (`>1.5x` L2 error, `<=30%` text retention), vision-self-attention eviction (`<0.35` recall), and text-greedy recency-tail eviction (`<0.35` recall) are falsified (`multimodal-kv-cross-modal-evict/`).
