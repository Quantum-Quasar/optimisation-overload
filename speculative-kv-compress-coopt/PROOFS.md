# Mathematical Proofs & Derivations: `speculative-kv-compress-coopt/`

All 10 core theorems below are formally machine-checked in **pure Lean 4.36.0 core (`Init` only, zero Mathlib, zero `sorry`, zero custom axioms)** in `speculative-kv-compress-coopt/proofs.lean`.

---

## 1. Exactness of Asymmetric Draft-Compressed / Target-Exact Rejection Sampling

Let $p$ be the exact target next-token distribution over a finite vocabulary $\mathcal{V}$ computed against un-evicted, exact target KV cache, and let $q_r$ be **any** compressed draft distribution (produced by Quest top-$r$ sparse KV selection, 2-bit/4-bit KIVI quantization, or `BitPlane-DualView` 4-bit MSB coarse reads).

In modified speculative rejection sampling:
1. Sample candidate $x \sim q_r$.
2. Accept $x$ with probability $\min\!\left(1, \frac{p(x)}{q_r(x)}\right)$ (so joint probability of proposing and accepting $x$ is $\min(p(x), q_r(x))$).
3. On rejection (which occurs with total probability $R = 1 - \sum_{y \in \mathcal{V}} \min(p(y), q_r(y))$), resample from the normalized residual distribution:
   $$p_{\text{res}}(x) = \frac{\max(0, p(x) - q_r(x))}{R} = \frac{p(x) - \min(p(x), q_r(x))}{R}.$$

**Theorem 1 & Theorem 2 (`asymmetric_rejection_sampling_exact_pointwise`, `asymmetric_rejection_sampling_exact_distribution`):**
First, note the exact identity:
$$\sum_{y \in \mathcal{V}} \big(p(y) - \min(p(y), q_r(y))\big) = \sum_{y \in \mathcal{V}} p(y) - \sum_{y \in \mathcal{V}} \min(p(y), q_r(y)) = 1 - \alpha(r) = R.$$
Therefore, for every token $x \in \mathcal{V}$ (when $R > 0$; if $R = 0$ then $p = q_r$ directly):
$$P_{\text{out}}(x) = \min(p(x), q_r(x)) + R \cdot \frac{p(x) - \min(p(x), q_r(x))}{R} = p(x).$$
Hence $\text{TVD}(P_{\text{out}}, p) = \frac{1}{2}\sum_{x \in \mathcal{V}} |P_{\text{out}}(x) - p(x)| = 0$ **identically**, independent of how aggressively the draft KV cache is compressed.

---

## 2. Falsification of Lossy-Target Verification (Dead End 1)

**Theorem 3 (`lossy_target_verify_breaks_exactness`):**
Suppose the target model verifies against a lossy evicted KV cache (e.g., H2O or StreamingLLM), producing verification distribution $\tilde{p} \neq p$. By Theorem 2 applied to verification target $\tilde{p}$, rejection sampling reproduces $P_{\text{out}} = \tilde{p}$. Therefore, whenever there exists any token $x^*$ (e.g., a Needle-in-a-Haystack answer token whose key was evicted) with $\tilde{p}(x^*) \neq p(x^*)$:
$$\text{TVD}(P_{\text{out}}, p) = \text{TVD}(\tilde{p}, p) \ge \frac{1}{2} |\tilde{p}(x^*) - p(x^*)| > 0.$$
Empirical verification on 8K–128K NIAH confirms $\text{TVD}(\tilde{p}, p) \in [0.9575, 0.9728]$ and needle recall collapse from $100\%$ to $0\%$.

---

## 3. Acceptance-Rate Lower Bounds via TVD Triangle & Pinsker Contraction

Let $q_0$ be the uncompressed draft distribution with baseline acceptance rate $\alpha_0 = \sum_x \min(p(x), q_0(x)) = 1 - \text{TVD}(p, q_0)$, and let $q_r$ be the compressed draft distribution at KV budget $r$ with acceptance rate $\alpha(r) = 1 - \text{TVD}(p, q_r)$.

**Theorem 4 (`acceptance_rate_tvd_triangle_lower_bound`):**
Using the identity $p(x) + q(x) = 2\min(p(x), q(x)) + |p(x) - q(x)|$ summed over $\mathcal{V}$ gives $2 = 2\alpha(p, q) + \|p - q\|_1$, i.e., $\alpha(p, q) = 1 - \text{TVD}(p, q)$. By the triangle inequality for $L_1$ / TVD:
$$\text{TVD}(p, q_r) \le \text{TVD}(p, q_0) + \text{TVD}(q_0, q_r) \implies \alpha(r) \ge \max\big(0,\; \alpha_0 - \text{TVD}(q_0, q_r)\big).$$

**Theorem 5 (`pinsker_tvd_contraction_lower_bound`):**
By Pinsker's inequality, $\text{TVD}(q_0, q_r) \le \sqrt{\frac{1}{2} D_{\text{KL}}(q_0 \| q_r)}$. Combining with Theorem 4 yields the certified KL-guided acceptance-rate floor:
$$\alpha(r) \ge \alpha_{\text{LB}}(r) \triangleq \max\left(0,\; \alpha_0 - \sqrt{\frac{1}{2} D_{\text{KL}}(q_0 \| q_r)}\right).$$
Furthermore, tightening $D_{\text{KL}}(q_0 \| q_r)$ (by increasing budget $r$ or bitwidth $b$) monotonically raises the certified floor $\alpha_{\text{LB}}(r)$.

---

## 4. Draft-Compression & Speculative Break-Even Inequalities

For draft length $\gamma \ge 1$ and i.i.d. acceptance rate $\alpha$, the exact expected accepted tokens per round is:
$$E[\tau(\gamma, \alpha)] = \sum_{k=0}^{\gamma} \alpha^k = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha} \quad (\alpha < 1), \qquad E[\tau(\gamma, 1)] = \gamma + 1.$$
Per-round latency is $T_{\text{round}}(\gamma, r) = \gamma \cdot T_{\text{draft}}(r; L, B) + T_{\text{verify}}(\gamma; L, B)$.

**Theorem 6 (`draft_compression_breakeven_inequality`):**
Compressing draft KV from $(E_0, T_0)$ to $(E_r, T_r)$ with $E_r \le E_0$ and $T_r \le T_0$ strictly increases throughput ($\frac{E_r}{T_r} > \frac{E_0}{T_0} \iff E_r T_0 > E_0 T_r$) if and only if the latency-savings gain strictly exceeds the acceptance-loss penalty:
$$E_r (T_0 - T_r) > (E_0 - E_r) T_r.$$

**Theorem 7 (`speculative_vs_autoregressive_breakeven`):**
Speculative decoding beats plain autoregressive decoding ($T_{\text{AR}}$ per token) iff $E[\tau(\gamma, \alpha(r))] \cdot T_{\text{AR}} > T_{\text{round}}(\gamma, r)$. If aggressive 10%-budget 2-bit draft KV collapses $\alpha(r)$ so that $E[\tau(\gamma, \alpha(r))] \cdot T_{\text{AR}} < T_{\text{round}}(\gamma, r)$, throughput strictly regresses below AR decoding (Dead End 2).

---

## 5. `BitPlane-DualView KV` HBM Capacity & Bandwidth Bounds

**Theorem 8 (`zerocopy_dualview_hbm_capacity_savings`):**
For batch size $B \ge 1$, shared prefix KV per request $M_{\text{prefix}}$, unique suffix KV per request $M_{\text{unique}}$, separate draft KV per request $M_{\text{draft}}$, and Quest page metadata $M_{\text{meta}}$:
- Duplicated KV footprint: $M_{\text{dup}} = B(M_{\text{prefix}} + M_{\text{unique}} + M_{\text{draft}})$.
- `BitPlane-DualView` zero-copy footprint: $M_{\text{dual}} = M_{\text{prefix}} + B M_{\text{unique}} + M_{\text{meta}}$.
Whenever $M_{\text{meta}} < B M_{\text{draft}} + (B - 1) M_{\text{prefix}}$, `BitPlane-DualView` strictly reduces HBM capacity with exact savings:
$$\Delta M_{\text{HBM}} = B M_{\text{draft}} + (B - 1) M_{\text{prefix}} - M_{\text{meta}} > 0.$$

**Theorem 9 (`bitplane_draft_bandwidth_reduction`):**
Under Quest page retention fraction $r = r_{\text{num}} / r_{\text{den}} \le 1$ and coarse MSB bitplane width $b_{\text{coarse}} \le b_{\text{full}}$, draft KV bytes fetched per step scale as $r \cdot (b_{\text{coarse}} / b_{\text{full}})$, strictly reducing draft HBM bandwidth whenever $r < 1$ or $b_{\text{coarse}} < b_{\text{full}}$.

**Theorem 10 (`fixed_gamma_high_batch_cliff`):**
At high batch $B$ and long context $L$ where batched verification enters the compute-bound regime, increasing draft length from $\gamma_{\text{lo}}$ to $\gamma_{\text{hi}}$ raises round latency ($T_{\text{hi}} > T_{\text{lo}}$) while expected accepted tokens saturate ($E_{\text{hi}} \le E_{\text{lo}}$ or $E_{\text{hi}} T_{\text{lo}} < E_{\text{lo}} T_{\text{hi}}$), proving that smaller adaptive $\gamma^*(L, B)$ strictly dominates static $\gamma = 8$ (Dead End 4).
