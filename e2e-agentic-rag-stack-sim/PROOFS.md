# Formal Mathematical Proofs & Derivations (`e2e-agentic-rag-stack-sim`)

> **Machine-Checked Formalization:** All core algebraic, monotonicity, and stability inequalities below are machine-checked in pure Lean 4 core (`e2e-agentic-rag-stack-sim/proofs.lean`, `/usr/bin/lean` v4.36.0, zero `import Mathlib`, zero `sorry`, zero custom `axiom`s).

---

## 1. Theorem 1 — Union-Bound End-to-End Accuracy Preservation

Consider an end-to-end multi-turn agentic multimodal RAG pipeline consisting of $M$ potentially lossy optimization stages:
1. Retrieval approximation (`AR-RaBitQ` / `Seismic` / `Hybrid-BMW`) with failure event $E_{\text{ret}}$ and $\Pr(E_{\text{ret}}) \le \epsilon_{\text{ret}}$,
2. Visual token pruning (`ST-Submod-VLM + Rev-Delta-Paging`) with failure event $E_{\text{vlm}}$ and $\Pr(E_{\text{vlm}}) \le \epsilon_{\text{vlm}}$,
3. Semantic tool-cache staleness (`SemCache`) with $T$-turn DAG failure event $E_{\text{cache}}$ and $\Pr(E_{\text{cache}}) \le \epsilon_{\text{cache}}$,
4. Model cascade deferral risk (`Split-CRC 3T Cascade`) with failure event $E_{\text{casc}}$ and $\Pr(E_{\text{casc}}) \le \epsilon_{\text{casc}}$.

Let $Y_{\text{oracle}} \in \{0,1\}$ denote the correctness of the unoptimized exact oracle pipeline (exact retrieval, full visual tokens, no cache staleness, always-frontier 400B) with $\text{Acc}_{\text{oracle}} = \Pr(Y_{\text{oracle}} = 1)$.

**Theorem 1 (Distribution-Free Union-Bound Accuracy Preservation).** *For any arbitrary joint dependence structure among $(E_1, \dots, E_M)$ and $Y_{\text{oracle}}$, if $\sum_{i=1}^M \epsilon_i \le \epsilon_{\text{total}}$, then the end-to-end task accuracy satisfies:*
$$\text{Acc}_{\text{E2E}} = \Pr\!\left(Y_{\text{oracle}} = 1 \;\wedge\; \bigcap_{i=1}^M E_i^c\right) \;\ge\; \text{Acc}_{\text{oracle}} - \sum_{i=1}^M \epsilon_i \;\ge\; \text{Acc}_{\text{oracle}} - \epsilon_{\text{total}}.$$

**Proof.** By Boole's inequality (union bound):
$$\Pr\!\left(\bigcup_{i=1}^M E_i\right) \le \sum_{i=1}^M \Pr(E_i) \le \sum_{i=1}^M \epsilon_i \le \epsilon_{\text{total}}.$$
Since $\{Y_{\text{oracle}} = 1\} \subseteq \left(\{Y_{\text{oracle}} = 1\} \cap \bigcap_{i=1}^M E_i^c\right) \cup \bigcup_{i=1}^M E_i$, subadditivity yields:
$$\Pr(Y_{\text{oracle}} = 1) \le \text{Acc}_{\text{E2E}} + \Pr\!\left(\bigcup_{i=1}^M E_i\right) \le \text{Acc}_{\text{E2E}} + \sum_{i=1}^M \epsilon_i.$$
Rearranging gives $\text{Acc}_{\text{E2E}} \ge \text{Acc}_{\text{oracle}} - \sum_{i=1}^M \epsilon_i \ge \text{Acc}_{\text{oracle}} - \epsilon_{\text{total}}$. $\square$

*Lean 4 verification:* `multi_stage_additive_error_union_bound` and `riskbudget_4stage_budget_valid` in `proofs.lean`.

---

## 2. Theorem 2 — KKT Optimality of `RiskBudget-AgentRAG` & Strict Suboptimality of Equal-Budget Splitting

Let each active stage $i \in \{1, \dots, M\}$ have a strictly convex, strictly decreasing compute/dollar cost function of its error allowance $\epsilon_i \in [\epsilon_i^{\min}, \epsilon_i^{\max}]$:
$$C_i(\epsilon_i) = c_{i,0} + \frac{a_i}{\epsilon_i^{\beta_i}}, \qquad a_i > 0,\;\; \beta_i > 0.$$
We solve the convex optimization problem:
$$\min_{\epsilon_1, \dots, \epsilon_M} \; \sum_{i=1}^M C_i(\epsilon_i) \qquad \text{subject to} \quad \sum_{i=1}^M \epsilon_i \le \epsilon_{\text{total}}, \quad \epsilon_i^{\min} \le \epsilon_i \le \epsilon_i^{\max}.$$

**Theorem 2 (KKT Marginal-Cost Equalization & Closed-Form Cauchy–Schwarz Dominance).**
1. *(General KKT Optimality):* Because $C_i''(\epsilon_i) = a_i \beta_i (\beta_i + 1) \epsilon_i^{-(\beta_i + 2)} > 0$, the objective is strictly convex on a compact convex polytope and admits a unique global minimizer $\epsilon^*$. For every interior stage ($\epsilon_i^{\min} < \epsilon_i^* < \epsilon_i^{\max}$), there exists a unique Lagrange multiplier $\lambda^* > 0$ such that:
   $$-C_i'(\epsilon_i^*) = \frac{a_i \beta_i}{(\epsilon_i^*)^{\beta_i + 1}} = \lambda^* \quad \Longleftrightarrow \quad \epsilon_i^*(\lambda^*) = \text{clip}_{[\epsilon_i^{\min}, \epsilon_i^{\max}]}\!\left(\left(\frac{a_i \beta_i}{\lambda^*}\right)^{\frac{1}{\beta_i + 1}}\right).$$
   Since $\sum_i \epsilon_i^*(\lambda)$ is continuous and strictly decreasing on interior $\lambda > 0$, 1D bisection converges to $\lambda^*$ at rate $O(\log(1/\text{tol}))$.
2. *(Closed-Form $\beta_i = 1$ Solution & Strict Dominance Over Equal Splitting):* When $\beta_i = 1$ for all $i$ and $\epsilon^*$ is interior:
   $$\epsilon_i^* = \epsilon_{\text{total}} \cdot \frac{\sqrt{a_i}}{\sum_{j=1}^M \sqrt{a_j}}, \qquad C^*(\epsilon_{\text{total}}) = \sum_{i=1}^M c_{i,0} + \frac{\left(\sum_{i=1}^M \sqrt{a_i}\right)^2}{\epsilon_{\text{total}}}.$$
   Relative to equal-budget splitting ($\epsilon_i^{\text{eq}} = \epsilon_{\text{total}}/M$, cost $C^{\text{eq}} = \sum c_{i,0} + \frac{M}{\epsilon_{\text{total}}} \sum_{i=1}^M a_i$), the exact cost-savings gap is:
   $$C^{\text{eq}} - C^* = \frac{1}{\epsilon_{\text{total}}} \left( M \sum_{i=1}^M a_i - \left(\sum_{i=1}^M \sqrt{a_i}\right)^2 \right) = \frac{1}{\epsilon_{\text{total}}} \sum_{1 \le i < j \le M} \left(\sqrt{a_i} - \sqrt{a_j}\right)^2 \ge 0,$$
   which is **strictly positive** whenever any two stages have unequal cost sensitivity ($a_i \neq a_j$).

**Empirical Calibration:** In our verified repository stack, $a_{\text{casc}} = 0.0480$ (frontier 400B is $100\times$ pricier than 8B) while $a_{\text{ret}} = 0.00045$ (`Hybrid-BMW` + `AR-RaBitQ` is near-exact at negligible cost). Equal splitting wastes budget on cheap retrieval and starves the expensive cascade, whereas `RiskBudget-AgentRAG` allocates `74.7%` of $\epsilon_{\text{total}}=0.05$ to the cascade and only `7.2%` to retrieval, cutting analytical cost **`-32.90%`** (Text+Code) and **`-37.08%`** (Multimodal VQA) with KKT residual `<= 1.42e-14`.

*Lean 4 verification:* `cauchy_schwarz_4stage_identity`, `cauchy_schwarz_equal_split_suboptimality`, and `equal_split_strictly_suboptimal` in `proofs.lean`.

---

## 3. Theorem 3 — Exponential Silent-Failure Collapse Under Uncalibrated Stacking

Suppose $K$ uncalibrated stages across $T$ turns each exhibit silent error probability $\epsilon_{k,t} \in (0, 1)$ (i.e., the stage emits a syntactically valid output without raising an exception, yet corrupts semantic truth). Under conditional independence (or positive association of OOD failures), the probability that a task completes with zero silent corruption is:
$$S_{\text{clean}} = \prod_{t=1}^T \prod_{k=1}^K (1 - \epsilon_{k,t}) \;\le\; \exp\!\left(-\sum_{t=1}^T \sum_{k=1}^K \epsilon_{k,t}\right).$$
Consequently, even moderate per-stage uncalibrated errors compound catastrophically:
- Loose semantic cache ($\theta=0.78$, per-turn FP $23.31\%$ across $T=6$ turns $\implies 1 - (1 - 0.2331)^6 = 79.6\%$) + uncalibrated `c0=0` retrieval (`8.4%` miss) + uncalibrated OOD cascade (`17.32%` risk) collapses clean survival to $<23\%$ (`77.25%–80.50%` silent failures in our simulator).
- Naive `VisionZip` CLS pruning (`1.5%` OCR survival) acts as a multiplicative zero-gate at Turn 1, collapsing end-to-end multimodal accuracy to `0.0%` (`100.0%` silent failures) regardless of how accurate downstream retrieval or 400B reasoning is.

---

## 4. Theorem 4 — Critical-Path End-to-End Makespan & Async Masking Bound

For a $T$-turn agentic RAG DAG where turn $t$ has tool durations $\{d_{t,1}, \dots, d_{t,m}\}$ executed under concurrency cap $C \ge 1$, retrieval latency $d_{t,0}$, LLM prefill/queue wait $W_t$, and $L_t$ output tokens with GPU step time $t_{\text{gpu}}$ and grammar mask time $t_{\text{mask}}$:
1. *(DAG Parallelism Bounds):* Let $L_{\text{cp},t} = \max_j d_{t,j}$ and $W_{\text{tool},t} = \sum_j d_{t,j}$. Any work-conserving list schedule (including `CP-HEFT`) satisfies:
   $$\max\!\left(L_{\text{cp},t},\; \frac{W_{\text{tool},t}}{C}\right) \;\le\; T_{\text{tool},t} \;\le\; L_{\text{cp},t} + \frac{W_{\text{tool},t} - L_{\text{cp},t}}{C} \;\le\; W_{\text{tool},t}.$$
2. *(Zero-Overhead Async XGrammar Masking):* Under asynchronous CPU–GPU overlap, per-token decode time is $\max(t_{\text{gpu}}, t_{\text{mask}})$. Whenever $t_{\text{mask}} \le t_{\text{gpu}}$ (`41.68 µs` for 128K XGrammar vs `~7,000 µs` TPOT on 8B H100), $\max(t_{\text{gpu}}, t_{\text{mask}}) = t_{\text{gpu}}$ (`0.0%` critical-path tax), whereas synchronous masking adds $L_t \cdot t_{\text{mask}} > 0$ directly to the critical path.

*Lean 4 verification:* `maxList_le_sumList`, `maxList_monotone`, `parallel_work_lower_bound`, and `async_mask_zero_critical_path_overhead` in `proofs.lean`.

---

## 5. Theorem 5 — Prefix-Cache Invalidation, Cascade Dominance & Retry-Budget Stability

1. *(Prefix-Cache Invalidation Penalty):* Full-prefix compaction pays a one-time KV re-prefill penalty $C_{\text{reprefill}}$ to save $s_{\text{save}}$ per remaining turn. Whenever remaining turns satisfy $R < R^* = C_{\text{reprefill}} / s_{\text{save}}$ (verified $R^* = 5.19$ on H100 BF16, $11.61$ on H200 FP8), total KV cost satisfies $R \cdot c_{\text{base}} < C_{\text{reprefill}} + R(c_{\text{base}} - s_{\text{save}})$, making full compaction strictly worse than zero-invalidation tail-only pruning.
2. *(Cascade Expected-Cost Strict Dominance):* A calibrated cascade with small-tier cost $c_s$, router cost $c_r$, frontier cost $c_f$, and deferral probability $p_d \in [0, 1]$ strictly beats always-frontier whenever:
   $$c_s + c_r < (1 - p_d)\, c_f.$$
3. *(Retry-Budget Stability Inequality):* Under baseline API utilization $\rho_0 \in (0, 1)$ and retry amplification budget $b \ge 0$, capping retries guarantees worst-case effective load $u_{\max} = (1 + b)\rho_0$. Enforcing $(1 + b)\rho_0 < 1$ (e.g., $b = 0.15, \rho_0 = 0.75 \implies u_{\max} = 0.8625 < 1$) provably eliminates the metastable retry-storm fixed point ($u^* = 4.50 > u_{\text{crit}} = 1.691$).

*Lean 4 verification:* `prefix_cache_invalidation_penalty`, `cascade_strict_cost_dominance`, `cascade_8b_400b_strictly_cheaper`, `retry_effective_load_monotone`, `retry_budget_b15_rho75_stable`, and `retry_unbudgeted_b500_rho75_unstable` in `proofs.lean`.
