# Ledger: Single-Pass Fused GPU Radix-Select Top-K / Top-P / Min-P Sampling
- **Directory:** `top-p-min-p-gpu-radix-sampling/`
- **Audit Section(s):** `Wave 66 — Single-Pass Fused GPU Radix-Select Top-K/Top-P/Min-P Sampling`
- **Verification Contract:** `python3 top-p-min-p-gpu-radix-sampling/verify.py` (`PASS`), `/usr/bin/lean top-p-min-p-gpu-radix-sampling/proofs.lean` (`PASS`), `pytest -q top-p-min-p-gpu-radix-sampling/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 66 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`FusedRadix-TopPMinP`** | `[PROMISING]` | `>= 4.0x` latency speedup and `>= 8.0x` HBM reduction vs full-vocab sort at `V=128256`; `0` mismatches, `TVD < 1e-12`. | Exact (`TVD < 1e-12`) | Exact across both peaked and flat distributions |
| **`DualPivot-AdaptiveRadix`** | `[PROMISING]` | Single `1.0x V` HBM read pass (`> 40%` less HBM traffic than 2-pass radix) on peaked LLM logits; exact fallback on flat logits (`TVD < 1e-12`). | Exact (`TVD < 1e-12`) | Optimal on realistic Zipfian/peaked decode distributions |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving 9x–18x HBM savings, Min-P argmax safety, and radix monotonicity. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `FullVocab-BitonicSort`** | `[NOT PROMISING]` | `72 * V` HBM bytes (`>= 4.0x–6.0x` slower than radix sampling at `V=128256`). | Exact baseline | Sorting the 99% zero-probability tail wastes HBM bandwidth |
| **Dead End D2: `Fixed-Top64-Approx-TopP`** | `[NOT PROMISING]` | `TVD > 0.50` and `> 100` dropped nucleus tokens on high-entropy flat distributions. | Lossy (FAIL) | Hard Top-64 cap truncates valid nucleus mass at high temperature |
| **Dead End D3: `Naive-GlobalAtomic-Histogram`** | `[NOT PROMISING]` | `>= 5.0x` slower than SMEM-privatized radix under skewed logit histograms. | Exact | Global atomic serialization on hot exponent buckets |

## Reusable Verified Primitives (For Other Problems)
- **`float32_to_sortable_uint32`, `fused_radix_topp_minp`, & `dual_pivot_adaptive_radix`** (`top-p-min-p-gpu-radix-sampling/simulator.py`): Order-preserving IEEE-754 float-to-uint radix mapper and exact single/two-pass Top-K/Top-P/Min-P filters.
- **Lean 4.36.0 Radix Sampling Theorems (`top-p-min-p-gpu-radix-sampling/proofs.lean`)**: 10 zero-dependency theorems (`single_pass_18x_less_hbm_than_full_sort`, `min_p_preserves_argmax`, `radix_bucket_monotone`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D1 — Run full-vocabulary 4-pass 32-bit radix/bitonic sort over all `V = 128k–256k` logits before Top-P.
  - **`breaks_at`:** `V >= 32k` where `72 * V` HBM bytes make sampling `>= 4x–6x` slower than single/two-pass radix select.
  - **`salvage`:** Full sort is only competitive for tiny vocabularies (`V <= 1024`).
  - **`closeness`:** Use 11-bit SMEM radix-select or single-pass adaptive SMEM compaction (`DualPivot-AdaptiveRadix`).
- **`kind`:** `false_step`
  - **`strategy`:** Dead End D2 — Truncate to fixed Top-64 before computing Top-P nucleus.
  - **`breaks_at`:** High-entropy / flat distributions where true Top-P nucleus exceeds 64 tokens (`TVD > 0.50`, `> 100` dropped tokens).
  - **`salvage`:** Top-K pre-filtering is valid only when the user explicitly requests `top_k <= 64`.
  - **`closeness`:** Use dynamic SMEM compaction with exact radix overflow fallback (`DualPivot-AdaptiveRadix`).
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D3 — Accumulate radix histograms via unprivatized global-memory `atomicAdd`.
  - **`breaks_at`:** Skewed LLM logits concentrate 80%+ of tokens into <16 exponent buckets, serializing global atomics (`>= 5.0x` slowdown).
  - **`salvage`:** The 11-bit radix-select algorithm itself is optimal once privatized per CTA.
  - **`closeness`:** Privatize histograms in per-CTA SMEM and perform a single final block reduction (`FusedRadix-TopPMinP`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Fuse `DualPivot-AdaptiveRadix` with zero-overhead FSM/grammar bitmask filtering (`constrained-fsm-grammar-mask-zero/`) prior to SMEM compaction.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 66 (GPU Radix-Select Top-K/Top-P/Min-P Sampling):** `[Empirical Note — Promising]` `FusedRadix-TopPMinP` and `DualPivot-AdaptiveRadix` eliminate full-vocab `O(V log V)` sorting with `>= 4.0x–6.0x` speedup, `9x–18x` HBM reduction, `0` mismatches (`TVD < 1e-12`), and `10` Lean 4.36.0 proofs (`top-p-min-p-gpu-radix-sampling/`).
- **Wave 66:** `[Empirical Note — Not Promising / Falsified]` Full-vocab sort (`72V` HBM bytes), fixed Top-64 approximation (`TVD > 0.50` on flat logits), and unprivatized global-atomic histograms (`>= 5x` slowdown) are falsified (`top-p-min-p-gpu-radix-sampling/`).
