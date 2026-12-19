# EAGLE-3 Dynamic Confidence-Pruned Speculative Draft Tree & Single-Pass Tree-Attention Verification

Extracted from [`SafeAILab/EAGLE`](https://github.com/SafeAILab/EAGLE) (commit `cb7e084`):
- `eagle/model/cnets.py::topK_genrate` — dynamic confidence-pruned draft tree construction (`total_tokens=63`, `depth`, `top_k`).
- `eagle/model/utils.py::generate_tree_buffers` — topological `(depth, path)` sorting and binary ancestor `tree_mask` construction.
- `eagle/model/utils.py::tree_decoding` & `evaluate_posterior` — single-pass tree-attention verification and lossless speculative rejection sampling.

## Algorithm Overview

1. **Dynamic Confidence-Pruned Draft Tree (`build_eagle3_dynamic_tree`):**
   Expands the highest cumulative-confidence frontier nodes up to budget $K=63$ and depth $6$, branching wide on high-entropy tokens and extending deep on sharp tokens.
2. **Single-Pass Tree-Attention Verification (`build_tree_attention_mask` + `single_pass_tree_attention`):**
   Flattens all $K+1$ tree nodes into one target LLM forward pass using a binary ancestor mask (`mask[i, j] = 1` iff node $j$ is a prefix/ancestor of node $i$). Every node computes the **exact** same causal attention output as an independent forward pass over its root-to-node path, with zero sibling KV leakage.
3. **Lossless Speculative Rejection Sampling (`verify_tree_lossless` & `verify_single_step_rejection_sampler`):**
   Verifies drafted branches against the target distribution $p$ using exact rejection sampling (`accept w.p. min(1, p/q)`, residual `max(0, p - q)/Z`), preserving the target LLM's exact marginal distribution with zero quality degradation.

## Verified Headline Metrics (`python3 sim.py`)

### 1. Single-Pass Tree-Attention Equivalence & Distribution Parity

| Check | EAGLE-3 Tree Verification | Graveyard Baseline |
| :--- | ---: | ---: |
| Tree-Attention Max Abs Error vs Per-Path GT | **`4.44e-16`** (exact) | `1.718e+00` (`naive_causal_mask` sibling leak) |
| Target Distribution Parity TVD ($N=30{,}000$) | **`0.0062`** (lossless) | `0.1401` (`lossy_threshold_graveyard`, 22.6× worse) |

### 2. Accepted Tokens per Single Target Forward Pass (400 passes)

| Policy | Mean Accepted Tokens / Pass | Speedup vs AR | Target Passes per 500 Tokens | Draft Budget $K$ |
| :--- | ---: | ---: | ---: | ---: |
| `autoregressive` | 1.00 | 1.00× | 500 | 0 |
| `linear_speculative_L6` | 2.22 | 2.22× | 225 | 6 |
| `static_balanced_tree_3x3` | 2.98 | 2.98× | 168 | 39 |
| **`eagle3_dynamic_tree_K63`** | **4.06** | **4.06×** | **124** | **63** |

## Formal Lean 4 Proofs (`proofs.lean`)

**14 pure Lean 4 `Init` theorems** (**0 `Mathlib`**, **0 `sorry`**, **0 custom `axiom`s**) in namespace `Eagle3TreeVerify`:
- **Tree-Mask Causal Ancestor Soundness (7 theorems):** `treeMask_refl`, `treeMask_root`, `treeMask_trans`, `treeMask_causal_depth`, `treeMask_antisymm`, **`treeMask_sibling_isolation`**, and **`treeMask_subtree_isolation`**.
- **Lossless Rejection-Sampling Marginal Identity (4 theorems):** **`rejection_sampling_pointwise_lossless`**, `residual_mass_eq_sub`, and **`total_rejection_eq_total_residual`**.
- **Branching Dominance & Single-Pass Speedup (3 theorems):** `tree_branch_strictly_dominates_single_candidate`, **`branching_dominates_linear_at_fixed_budget`**, and `tree_single_pass_speedup_bound`.

## Reproduction Commands

```bash
# 1. Verify all 14 Lean 4 Init theorems
/home/spark/.elan/bin/lean proofs.lean

# 2. Run simulator benchmarks
python3 sim.py

# 3. Run full verification suite (exits 0)
python3 verify.py

# 4. Run pytest suite (7 tests)
python3 -m pytest -q
```
