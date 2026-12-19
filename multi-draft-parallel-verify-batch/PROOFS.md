# Formal Proofs & Derivations: Batched Heterogeneous-Draft Speculative Verification

## 1. Exact Lossless Distribution Preservation ($\text{TVD} = 0$)

For any session $i$ with draft distribution $q_i$ and target distribution $p_i$, Leviathan-Chen rejection sampling accepts draft token $x \sim q_i$ with probability $\min(1, p_i(x)/q_i(x))$ and otherwise resamples from $r_i(x) = \max(0, p_i(x) - q_i(x)) / (1 - \beta_i)$ where $\beta_i = \sum_x \min(p_i(x), q_i(x))$. The output distribution is identically:
$$P_{\text{out}}(x) = \min(p_i(x), q_i(x)) + (1 - \beta_i) \frac{\max(0, p_i(x) - q_i(x))}{1 - \beta_i} = p_i(x)$$
so $\text{TVD}(P_{\text{out}}, p_i) = 0$ identically across every heterogeneous session (`5.6e-17` FP64 machine precision in `verify.py`).

## 2. Concave Water-Filling Optimality under Shared Target Ridge Budget

For session $i$ with acceptance rate $\alpha_i \in (0, 1)$, drafting $k_i$ tokens yields expected committed tokens:
$$f_i(k_i) = 1 + \sum_{j=1}^{k_i} \alpha_i^j$$
The marginal gain $\Delta f_i(k_i) = f_i(k_i + 1) - f_i(k_i) = \alpha_i^{k_i + 1}$ is strictly decreasing in $k_i$ (discrete concavity). Therefore, subject to the shared Tensor Core ridge budget $\sum_{i=1}^B (k_i + 1) \le M_{\text{ridge}}$, greedily assigning each next draft token to $\arg\max_i \alpha_i^{k_i + 1}$ (`Dynamic-MarginalYield-Waterfill`) is **globally optimal** for expected committed tokens per shared forward pass.

## 3. Why Serialized and Uniform-Padded Baselines Fail (`breaks_at`)

- **Serialized-PerClass (`shared_pass_beats_serialized_weights`):** Splitting $B=24$ sessions into $G=3$ class passes multiplies the HBM weight-load floor by $G$ ($3 \times 14.0 = 42.0\text{ ms}$), collapsing throughput to `1,421.5 tok/s` — **slower than no speculation at all (`1,679.7 tok/s`)**.
- **Uniform-MaxK-Padded (`witness_b24_hetero_batch`):** Uniform $K=7$ packs $24 \times 8 = 192 > M_{\text{ridge}} = 160$ tokens, wasting `61.4%` of verified tokens on low-$\alpha$ creative sessions.

## 4. Machine-Checked Lean 4 Theorems (`proofs.lean`)

All 9 theorems compile cleanly in pure Lean 4.36.0 core with zero `sorry` and zero custom axioms.
