# Graveyard — Rejected Naive Designs for Speculative Tree Verification

All quantitative failure modes below are deterministically reproduced in `sim.py` and verified by `verify.py`.

---

## 1. `[NOT PROMISING]` Standard Lower-Triangular Causal Mask on Flattened Tree (`naive_causal_mask`)
- **Idea:** Flatten the $K$ draft tree tokens in topological order and feed them through the target LLM with a standard lower-triangular causal attention mask instead of constructing a tree-ancestor mask (`generate_tree_buffers` / `tree_mask`).
- **Why it breaks (`breaks_at`: first branching node with $\ge 2$ children):** A lower-triangular mask lets sibling branch `(1,)` attend to sibling branch `(0,)` (and its subtree), injecting cross-branch KV contamination into hidden states and corrupting target logits.
- **Verified witness:** `naive_causal_mask` suffers `1.718` max absolute attention error vs per-path ground truth, whereas `eagle3_tree_mask` achieves **`4.44e-16`** (exact machine-precision equivalence). Formally prohibited by Lean 4 theorems `treeMask_sibling_isolation` and `treeMask_subtree_isolation`.

## 2. `[NOT PROMISING]` Lossy Thresholded Tree Acceptance (`lossy_threshold_graveyard`)
- **Idea:** Skip residual rejection sampling (`max(0, p - q)`) and accept any draft token whose target probability exceeds a fixed threshold (`p_target[x] >= 0.05`) to inflate acceptance length.
- **Why it breaks (`breaks_at`: any non-greedy sampling temperature $T > 0$ where draft $q \ne p$):** Over-accepting draft tokens distorts the marginal output distribution away from the target LLM $p$, violating lossless speculative decoding guarantees.
- **Verified witness (`N=30,000` draws):** `lossy_threshold_graveyard` exhibits **`TVD = 0.1401`** (**22.6× worse**), whereas exact speculative rejection sampling achieves **`TVD = 0.0062`** (exact target distribution, formally proven by `rejection_sampling_pointwise_lossless` and `total_rejection_eq_total_residual`).

## 3. `[NOT PROMISING]` Fixed Linear Speculative Decoding (`linear_speculative_L6`)
- **Idea:** Draft only a single top-1 chain of length $L=6$ without branching.
- **Why it breaks (`breaks_at`: moderate/high-entropy tokens where $p_{\text{top1}} < 0.7$):** A single mismatch at depth 1 discards the entire remaining chain (depths 2..6), capping throughput at `2.22 tok/pass` (`225` target passes per 500 tokens vs `124` passes for EAGLE-3 dynamic tree). Formally explained by Lean 4 theorem `branching_dominates_linear_at_fixed_budget`.

## 4. `[NOT PROMISING]` Static Balanced Draft Tree (`static_balanced_tree_3x3`)
- **Idea:** Use a fixed uniform fanout tree (fanout $3$, depth $3$, $39$ nodes) regardless of draft confidence.
- **Why it breaks (`breaks_at`: mixed sharp + branching decoding regimes):** Uniform fanout wastes verification slots on low-probability leaves at sharp positions while hard-capping maximum acceptance at `depth + 1 = 4`, achieving only `2.98 tok/pass` vs `4.06 tok/pass` (**1.36× higher**) for `eagle3_dynamic_tree_K63` which reallocates budget dynamically up to depth 6.
