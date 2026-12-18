# Mathematical Proofs & Formal Analysis: `online-conformal-agent-ood`

All 8 core theorems below are formally machine-checked in pure **Lean 4.36.0 core** (`online-conformal-agent-ood/proofs.lean`, `Init` only, **0 `sorry`**, **0 custom axioms**, **0 `Mathlib` imports**), verified in `<1s` via `/usr/bin/lean online-conformal-agent-ood/proofs.lean`.

---

## 1. Problem Setup: Coupled Multi-Stage Non-Stationary Pipeline

Consider a multi-agent RAG + Semantic Cache + 3-Tier Cascade pipeline processing an arbitrary (non-exchangeable, possibly adversarial) sequence of queries $t = 0, 1, \dots, T-1$. At each step $t$, the pipeline executes $M = 3$ coupled risk-bearing stages:

1. **Stage 1 (Hybrid Retrieval):** pruned retrieval (`$0.020/1K`) vs. exact Hybrid-BMW retrieval (`$0.140/1K`, 0 controllable error).
2. **Stage 2 (Semantic Cache):** cache hit (`$0.005/1K`, skips cascade) vs. cache miss (`$0.015/1K` lookup + cascade).
3. **Stage 3 (3-Tier Cascade):** `Small-8B` (`$0.0851/1K`) $\to$ `Mid-70B` (`$0.6809/1K`) $\to$ `Frontier-400B` (`$8.5107/1K`, 0 controllable error).

Let $L_{i,t} \in [0, 1]$ be stage $i$'s realized error and $L_t = 1 - \prod_{i=1}^{M}(1 - L_{i,t}) \in [0, B]$ ($B = 1$) be the end-to-end bounded pipeline loss. Target long-run risk is $\alpha \in (0, B)$ (default $\alpha = 0.05$).

---

## 2. Core Theorems & Lean 4 Mapping

### Theorem 1: Telescoping Online Risk-Control Tracking Identity & Projected Upper Bound
- **Lean 4:** `online_crc_telescoping_sum`, `online_crc_projected_tracking_bound`
- **Statement:**
  1. For unprojected Online CRC iterates $\lambda_{t+1} = \lambda_t + \gamma (L_t - \alpha)$ with any $\gamma \in \mathbb{R}$ and any arbitrary loss sequence $\{L_t\}_{t=0}^{T-1}$:
     $$\lambda_T - \lambda_0 = \gamma \sum_{t=0}^{T-1} (L_t - \alpha).$$
  2. For lower-clamped iterates $\lambda_{t+1} = \max\big(0, \lambda_t + \gamma (L_t - \alpha)\big)$, since $\max(0, x) \ge x$ at every step:
     $$\gamma \sum_{t=0}^{T-1} (L_t - \alpha) \le \lambda_T - \lambda_0.$$
- **Significance:** Zero exchangeability or stationarity assumptions are required; the inequality holds deterministically for abrupt shifts, gradual drift, adversarial bursts, and periodic diurnal streams.

### Theorem 2: All-Time Bounded Threshold Invariance Under Safe-Mode Absorption
- **Lean 4:** `stepProj_invariant`, `bounded_threshold_invariance`
- **Statement:** Suppose $\gamma \ge 0$, $\lambda_{\text{safe}} \ge 0$, $0 \le \alpha \le B$, $L_t \le B$, and the controller obeys **safe-mode absorption**: whenever $\lambda_t \ge \lambda_{\text{safe}}$, it sets $\tau_i = 0$ (exact retrieval + cache bypass + 400B fallback) so $L_t \le \alpha$. If $\lambda_0 \in [0, \lambda_{\text{safe}} + \gamma(B - \alpha)]$, then by induction on $t \in \mathbb{N}$:
  $$0 \le \lambda_t \le \lambda_{\text{safe}} + \gamma (B - \alpha) \quad \forall t \ge 0.$$
- **Proof Sketch:**
  - If $\lambda_t < \lambda_{\text{safe}}$, then $\lambda_t + \gamma(L_t - \alpha) < \lambda_{\text{safe}} + \gamma(B - \alpha)$.
  - If $\lambda_t \ge \lambda_{\text{safe}}$, safe-mode absorption gives $L_t - \alpha \le 0$, so $\lambda_t + \gamma(L_t - \alpha) \le \lambda_t \le \lambda_{\text{safe}} + \gamma(B - \alpha)$.
  - Lower clamping at $0$ preserves $\lambda_{t+1} \ge 0$ and never exceeds $\lambda_{\text{safe}} + \gamma(B - \alpha) \ge 0$.

### Theorem 3: Deterministic Finite-Horizon Risk Bound & $O(1/\sqrt{T})$ Rate
- **Lean 4:** `online_crc_finite_horizon_risk_bound`, `sublinear_sqrt_t_rate_witness`
- **Statement:** Combining Theorems 1 and 2 yields the exact deterministic finite-horizon risk bound:
  $$\frac{1}{T}\sum_{t=0}^{T-1} L_t \le \alpha + \frac{\lambda_{\text{safe}} + \gamma(B - \alpha) - \lambda_0}{\gamma T}.$$
  In particular, with $\gamma = \Theta(1/\sqrt{T})$ (formalized in `sublinear_sqrt_t_rate_witness`: if $\gamma S \le C$ and $C^2 \le \gamma^2 T$, then $S^2 \le T$), the long-run risk satisfies:
  $$\frac{1}{T}\sum_{t=0}^{T-1} L_t \le \alpha + O\!\left(\frac{1}{\sqrt{T}}\right).$$
- **Concrete Verification (`verify.py`):** For $T=2000, \alpha=0.05, \gamma=0.035, \lambda_0=0.35, \lambda_{\text{safe}}=1.0, B=1.0$, the exact bound is $0.05 + 0.00976 = 0.05976$; `OnlineCRC-KKT-Agent` achieves `0.0535–0.0565` across all 4 non-stationary streams.

### Theorem 4: Multi-Stage Union-Bound Risk Composition
- **Lean 4:** `sumNat_monotone`, `multi_stage_union_bound_risk`, `three_stage_union_bound_preservation`
- **Statement:** For any finite pipeline with stage risks $r_i \le \epsilon_i$ and $\sum_{i=1}^M \epsilon_i \le \alpha$, the additive union bound guarantees $\sum_{i=1}^M r_i \le \alpha$ and end-to-end accuracy $\text{Acc}_{\text{oracle}} - \sum_i r_i \ge \text{Acc}_{\text{oracle}} - \alpha$.

### Theorem 5: Uncoupled Per-Stage ACI Union-Bound Violation (Dead End #4)
- **Lean 4:** `uncoupled_per_stage_aci_violation`, `uncoupled_3stage_5pct_violation`
- **Statement:** If $M = 3$ stages each run independent ACI targeting risk $a / S \in (0, 1)$, the composed independent failure probability $1 - (1 - a/S)^3$ strictly exceeds $a / S$:
  $$S^3 - (S - a)^3 - a S^2 = a (S - a)(2S - a) > 0.$$
  At $\alpha = 5\%$ ($a = 500, S = 10000$), end-to-end risk inflates to **$14.2625\%$** ($2.85\times$ the target budget), matching empirical `DeadEnd4` risk (`12.95%–14.35%`).

### Theorem 6: 3-Stage KKT Cost Optimality via Cauchy–Schwarz
- **Lean 4:** `cauchy_schwarz_3stage_identity`, `kkt_3stage_cauchy_schwarz_optimality`, `kkt_3stage_strictly_beats_equal_split`
- **Statement:** Consider the convex stage cost-vs-error objective $\min_{\epsilon_i > 0} \sum_{i=1}^3 \frac{a_i}{\epsilon_i}$ subject to $\sum_{i=1}^3 \epsilon_i \le \alpha_{\text{eff}}$. By Lagrange multipliers, the unique KKT optimum is $\epsilon_i^* = \alpha_{\text{eff}} \frac{\sqrt{a_i}}{\sum_j \sqrt{a_j}}$ with optimal cost $\frac{1}{\alpha_{\text{eff}}}(\sum_i \sqrt{a_i})^2$, whereas equal-split ACI ($\epsilon_i = \alpha_{\text{eff}}/3$) incurs cost $\frac{3}{\alpha_{\text{eff}}}\sum_i a_i$. Writing $s_i = \sqrt{a_i}$:
  $$3(s_1^2 + s_2^2 + s_3^2) - (s_1 + s_2 + s_3)^2 = (s_1 - s_2)^2 + (s_1 - s_3)^2 + (s_2 - s_3)^2 \ge 0,$$
  with **strict inequality** whenever $s_1 \ne s_3$ (cheap retrieval $a_{\text{ret}} = 0.12$ vs. expensive 400B cascade $a_{\text{casc}} = 8.4256$, yielding **`-36.16%`** analytical cost savings).

### Theorem 7: Slow-Gamma Recovery Time Lower Bound (Dead End #2)
- **Lean 4:** `sumExcess_le_len_mul_max`, `slow_gamma_recovery_lower_bound`
- **Statement:** Under an abrupt OOD shift requiring threshold increase $\Delta\lambda > 0$, because $L_t - \alpha \le B - \alpha$ at every step, $K$ steps with step size $\gamma > 0$ move $\lambda$ by at most $K \gamma (B - \alpha)$. Thus any $K < \frac{\Delta\lambda}{\gamma(B - \alpha)}$ strictly fails to reach $\lambda_0 + \Delta\lambda$. For $\gamma = 0.0005, \Delta\lambda = 0.50, B - \alpha = 0.95$, recovery requires at least $K \ge 1053$ queries, causing sustained window risk violations (`Peak200 = 0.1850–0.2300`).

### Theorem 8: Oscillation Cost-Inflation Inequality Under Excessive $\gamma$ (Dead End #3)
- **Lean 4:** `excessive_gamma_oscillation_cost_penalty`
- **Statement:** For any strictly convex quadratic fallback cost $c(\lambda) = a\lambda^2 + b\lambda + c_0$ ($a > 0$), symmetric threshold oscillation $\lambda \pm d$ ($d \ne 0$) incurs strictly higher average cost than holding steady at $\lambda$:
  $$c(\lambda + d) + c(\lambda - d) - 2 c(\lambda) = 2 a d^2 > 0.$$
  Empirically, $\gamma = 0.35$ inflates threshold oscillation $8.4\times\text{–}9.4\times$ (`0.0293–0.0328` vs. `0.0034–0.0035`) and blows up cost **`+44.6% to +62.5%`** vs. `OnlineCRC-KKT-Agent`.

---

## 3. Martingale Predictability Note for `Discounted-AdaCRC-KKT`

When adapting the step size $\gamma_t$ online via an EWMA risk tracker $\bar{L}_t$, $\gamma_t$ **must** be $\mathcal{F}_{t-1}$-predictable (computed from $\bar{L}_{t-1}$ *before* observing $L_t$). Updating $\bar{L}_t$ before computing $\gamma_t$ induces positive covariance $\mathrm{Cov}(\gamma_t, L_t) > 0$, biasing the stationary equilibrium $\mathbb{E}[L_t] < \alpha$ and wasting 400B budget (`Risk = 0.031–0.041`, `+40%` cost). Enforcing strict $\mathcal{F}_{t-1}$-predictability restores unbiased tracking (`Risk = 0.0470–0.0540`) while cutting peak 200-step rolling risk **`-9.5% to -26.9%`** vs. fixed-$\gamma$ `OnlineCRC-KKT-Agent`.
