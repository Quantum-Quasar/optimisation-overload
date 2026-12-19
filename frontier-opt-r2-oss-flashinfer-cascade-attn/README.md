# FlashInfer Cascade Attention: Multi-Level Shared-Prefix LSE-Merging

Extracted from [`flashinfer-ai/flashinfer`](https://github.com/flashinfer-ai/flashinfer) (commit `a0c02d1`):
- `flashinfer/cascade.py` — `merge_state`, `merge_state_in_place`, `merge_states`, `MultiLevelCascadeAttentionWrapper`
- `include/flashinfer/attention/cascade.cuh` — `MergeStateKernel` & `MergeStateInPlaceKernel` (base-2 LSE with `s_max` shift and `-inf` empty-state NaN guard)

## Core Algorithm

When `B` decode queries share a common prefix of length `L_shared` (and optionally `G` intermediate document/RAG prefixes of length `L_doc`) plus unique suffixes `L_unique`:
1. Compute attention over the shared prefix as a **single batched GEMM** (`[B, H, D] × [L_shared, H, D]`), reading shared KV from HBM **once** instead of `B` times (`B×` HBM reduction on the shared prefix).
2. Compute per-query attention over each unique suffix `(O_unique, LSE_unique)`.
3. Merge `(O_a, LSE_a)` and `(O_b, LSE_b)` using FlashInfer's exact, overflow-free, associative base-2 LSE merge:
   $$s_{\max} = \max(s_a, s_b), \quad w_a = 2^{s_a - s_{\max}}, \quad w_b = 2^{s_b - s_{\max}}$$
   $$O_{ab} = \frac{w_a O_a + w_b O_b}{w_a + w_b}, \quad s_{ab} = s_{\max} + \log_2(w_a + w_b)$$

## Verified Metrics (`sim.py` — FP64 Equivalence & H100 SXM Decode Roofline)

- **FP64 Exact Numerical Equivalence vs Unified Attention:**
  - 2-level Cascade max absolute error: **`4.44e-16`** (`< 1e-12`)
  - 3-level Cascade max absolute error: **`5.55e-16`** (`< 1e-12`)
  - Left- vs right-associative 3-level merge error: **`2.22e-16`** (`< 1e-12`)
  - Empty-state (`LSE = -inf`) NaN guard: **PASS** (zero NaNs)

- **H100 SXM (`3.35 TB/s`, Llama-3-70B GQA, `L_shared = 8192`, `L_sys = 4096`, `L_doc = 4096`, `G = 4`, `L_unique = 256`):**

| Batch `B` | Standard KV Tok | 2-Level KV Tok (HBM Red.) | 3-Level KV Tok (HBM Red.) | Standard (us) | 2-Level (Speedup) | 3-Level (Speedup) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8,448 | 8,448 (1.00×) | 8,448 (1.00×) | 12.2 | 24.2 (0.50×) | 36.2 (0.34×) |
| 4 | 33,792 | 9,216 (3.67×) | 21,504 (1.57×) | 48.6 | 25.3 (1.92×) | 54.9 (0.88×) |
| 16 | 135,168 | 12,288 (11.00×) | 24,576 (5.50×) | 194.4 | 29.7 (6.55×) | 59.4 (3.28×) |
| 64 | 540,672 | 24,576 (22.00×) | 36,864 (14.67×) | 777.7 | 47.4 (16.42×) | 77.0 (10.10×) |
| **128** | **1,081,344** | **40,960 (26.40×)** | **53,248 (20.31×)** | **1,555.5** | **70.9 (21.93×)** | **100.6 (15.46×)** |

## Lean 4 Formal Theorem Inventory (`proofs.lean` — Pure `Init`, 10 Theorems)

1. `merge_state_assoc` — Strict associativity of `(O₁, Z₁) ⊕ (O₂, Z₂)`.
2. `merge_state_comm` — Commutativity (KV segment order independence).
3. `merge_state_empty_identity` — Two-sided identity of empty state `(0, 0)` (FlashInfer `-inf` guard).
4. `merge_equals_unified_concat` — Structural induction proof that `eval(K₁ ++ K₂) = eval(K₁) ⊕ eval(K₂)`.
5. `normalized_weighted_average_identity` — Exact weighted-average numerator/denominator identity `(Z₁ O₁ + Z₂ O₂, Z₁ + Z₂)`.
6. `three_level_cascade_unified` — 3-level tree merge `(sys ⊕ doc) ⊕ uniq = eval(sys ++ doc ++ uniq)`.
7. `cascade_2level_strict_hbm_reduction` — Proves `L_shared + B·L_unique < B·(L_shared + L_unique)` for `B ≥ 2, L_shared > 0`.
8. `cascade_2level_exact_savings` — Exact KV read savings `(B - 1)·L_shared` (`B×` shared-prefix reduction).
9. `cascade_3level_beats_2level_shared_doc` — 3-level strictly beats 2-level when `G < B` and `L_doc > 0`.
10. `cascade_zero_savings_at_unit_batch_or_no_prefix` — Zero savings at `B = 1` or `L_shared = 0`.

## Reproduction

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
