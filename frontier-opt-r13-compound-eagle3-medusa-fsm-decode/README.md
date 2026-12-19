# Round 13 Grand Finale Compounding: SGLang FSM + Medusa Optimal Tree DP + EAGLE-3 Tree-Attention Decoder

Fuses three orthogonal, **100% mathematically lossless** LLM decoding optimizations into a single structured-generation super-kernel:

1. **SGLang Compressed-FSM Jump-Forward:** Precomputes maximal singular-edge chains in the JSON/tool-call grammar FSM and emits all deterministic boilerplate tokens (`{"tool":"...","include_meta":...}`) with **0 target forward passes**.
2. **Medusa Optimal Tree DP:** Maximizes exact expected accepted tokens `E[L(T)] = 1 + sum_{v in T} P(path(v))` over a `K`-node draft budget, focusing 100% of branching capacity on non-deterministic value/free-text states while fusing deterministic FSM bridges onto tree edges.
3. **EAGLE-3 Single-Pass Tree-Attention Verification:** Verifies all `K` draft nodes (plus fused FSM bridges) in **ONE** target forward pass using an exact ancestor-only causal attention mask (`M[u, v] = 1 iff v in Anc(u)`) and depth-indexed positions, paired with lossless rejection sampling.

## Verified Headline Metrics (`sim.py` & `verify.py`)

### 1. 4-Way Compounded Ablation (Structured JSON Tool-Call Suite, 270 Total Tokens)

| Task | Tokens | Base Passes | +FSM Only | +Medusa/EAGLE-3 Tree | **Compounded (All 3)** | `S_fsm` | `S_tree` | **`S_compound`** | Bit-Exact Match |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `search_docs_call` | 60 | 60 | 10 | 13 | **3** | 6.00x | 4.62x | **20.00x** | True |
| `analytics_pipeline_call` | 68 | 68 | 11 | 15 | **4** | 6.18x | 4.53x | **17.00x** | True |
| `deploy_service_call` | 60 | 60 | 8 | 13 | **2** | 7.50x | 4.62x | **30.00x** | True |
| `risk_audit_call` | 82 | 82 | 14 | 17 | **3** | 5.86x | 4.82x | **27.33x** | True |
| **TOTAL / OVERALL** | **270** | **270** | **43** | **58** | **12** | **6.28x** | **4.66x** | **22.50x** | **True (0 violations)** |

### 2. Core Algorithmic Verification Diagnostics

- **Medusa Optimal Tree DP (`K = 12` draft nodes):**
  - Linear Chain `E[L]`: `2.4557` tokens/pass
  - Fixed-Branch (`b = 2`) `E[L]`: `3.2582` tokens/pass
  - **Optimal Medusa DP `E[L]`:** `3.3797` tokens/pass (strictly optimal)
- **EAGLE-3 Single-Pass Tree-Attention Parity:** `1.998e-15` max logit error vs. path-by-path autoregressive evaluation (`< 1e-12` PASS), compared to `1.650e+00` sibling leakage error for a broken standard lower-triangular causal mask.
- **Lossless Speculative Rejection Sampling:** `1.220e-16` max Total Variation distance across 50 random `(p, q)` pairs.
- **Schema & JSON Soundness:** `0` schema violations, 100% valid JSON across all decoders.

## Formal Verification (`proofs.lean`)

Pure Lean 4 (`Init` only — **0 `Mathlib`**, **0 `sorry`**, **0 custom axioms**) containing **16 theorems** (15 main + 1 helper `sumInt_add`), including:
- `fsm_singular_edge_distribution_invariance` & `fsm_compressed_chain_zero_passes`
- `speculative_rejection_sampling_exact_lossless` & `speculative_total_rejection_mass_conservation`
- `compounded_lossless_invariance`
- `medusa_tree_expected_tokens_additive`, `medusa_path_prob_monotone_prefix_closed`, & `medusa_optimal_tree_dominates_linear_chain`
- `eagle3_tree_mask_causal` & `eagle3_single_pass_verifies_all_k_nodes`
- `multiplicative_forward_pass_collapse`, `compounded_dominates_both_components`, & `ablation_strict_ordering`
- `fsm_zero_schema_violation_soundness` & `concrete_json_toolcall_compounding_bound`

## Quick Verification

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
