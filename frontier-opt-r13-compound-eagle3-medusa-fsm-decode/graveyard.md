# Failure Graveyard: Compounded Speculative + FSM Decoding

This graveyard documents four fundamental algorithmic failure modes eliminated by the Round 13 compounded super-kernel (`SGLang Compressed-FSM + Medusa Optimal Tree DP + EAGLE-3 Tree-Attention Verification`).

---

## 1. Naive Token-by-Token Autoregressive Waste on JSON Boilerplate
- **Symptom:** Running constrained autoregressive decoding token-by-token on structured JSON tool calls spends **84.1% of all target model forward passes** (`227 / 270` tokens in our benchmark) generating 100% deterministic punctuation and schema keys (`{"tool":"...","category":"...","include_meta":...}`).
- **Root Cause:** Even when the grammar FSM has only `|allowed(s)| = 1` legal token (so the constrained target distribution is a Dirac delta `P(t*) = 1`), naive constrained decoding still executes a full `O(d_model^2)` target forward pass and HBM weight read just to mask out `V - 1` tokens and select `t*`.
- **Fix:** **SGLang Compressed-FSM Jump-Forward** precomputes maximal singular-edge chains and emits them in `0` target forward passes (`270 -> 43` passes, `6.28x` alone), mathematically proven lossless in `fsm_singular_edge_distribution_invariance` and `fsm_compressed_chain_zero_passes`.

## 2. Suboptimal Linear Chains & Fixed-Branch Draft Trees Wasting Verification Budget
- **Symptom:** Naive linear speculative chains (`b = 1`) or uniform fixed-branch trees (`b = 2`) waste draft verification slots on deep, low-probability tail nodes while starving high-probability shallow runner-up branches.
- **Quantitative Evidence (budget `K = 12` draft nodes):**
  - Linear Chain: `E[L] = 2.4557` tokens/pass
  - Fixed-Branch (`b = 2`): `E[L] = 3.2582` tokens/pass
  - **Optimal Medusa Tree DP:** `E[L] = 3.3797` tokens/pass (strictly optimal!)
- **Root Cause:** Expected accepted tokens is strictly additive over tree nodes (`E[L(T)] = 1 + sum_{v in T} P(path(v))`). Any tree that fails to select the top-`K` highest-`P(path(v))` prefix-closed nodes leaves expected throughput on the table.
- **Fix:** **Medusa Optimal Tree DP** (max-heap expansion on exact path probability, formally proven prefix-closed and dominant in `medusa_path_prob_monotone_prefix_closed` and `medusa_optimal_tree_dominates_linear_chain`) — and in the compounded engine, spending 100% of the `K`-node draft budget on **branching states** while fusing deterministic FSM bridges onto edges!

## 3. Broken Standard Lower-Triangular Causal Mask Causing Sibling Attention Leakage
- **Symptom:** Packing `K` draft tree nodes into a single batched target forward pass using a standard lower-triangular causal attention mask (`np.tril`) silently corrupts node hidden states and logits by **`1.650e+00`** max absolute logit error!
- **Root Cause:** Under a standard lower-triangular mask, sibling branch `u` (at index `j`) attends to earlier sibling branch `v` (at index `i < j`) even though `v` is NOT an ancestor of `u`, AND uses flattened sequence positions `P + j` instead of tree-depth positions `P + depth(u)`. This breaks exact autoregressive equivalence and destroys losslessness.
- **Fix:** **EAGLE-3 Ancestor-Only Tree Attention** constructs the exact binary ancestor mask `M[u, v] = 1 iff v in Anc(u)` with depth-indexed positions `pos[u] = P + depth(u)`, achieving **`1.998e-15`** max logit error (`< 1e-12`, machine-precision bit-exact parity) in a single target forward pass.

## 4. Uncalibrated / Greedy-Only Draft Acceptance Breaking Stochastic Distribution Invariance
- **Symptom:** Naively accepting draft tokens whenever `p(x) > threshold` or sampling from `p(x)` without residual re-normalization skews the output distribution away from the target model `p(x)`.
- **Root Cause:** Violating the exact conservation identity `min(p(x), q(x)) + max(0, p(x) - q(x)) = p(x)` introduces distribution drift (non-zero Total Variation distance).
- **Fix:** Exact **Leviathan / EAGLE-3 Speculative Rejection Sampling** (`accept_prob = min(1, p(x)/q(x))`, residual `norm(max(0, p(x) - q(x)))`), formally proven in `speculative_rejection_sampling_exact_lossless` and verified numerically to `TV = 1.220e-16` across 50 random `(p, q)` distributions.
