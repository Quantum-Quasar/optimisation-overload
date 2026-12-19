# Ledger: On-Policy Asynchronous RLVR Beyond $\tau = 2$ with Importance-Weight Variance Reduction
- **Directory:** `async-rlvr-importance-clip/`
- **Audit Section(s):** `Audit v2 Frontier #9 (Section 4.11 Extension)`
- **Verification Contract:** `python3 async-rlvr-importance-clip/verify.py && python3 -m pytest async-rlvr-importance-clip/ && $HOME/.elan/bin/lean async-rlvr-importance-clip/proofs.lean` (`PASS`)
- **Last Updated:** Loop 2 (Wave 16, 2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`ClipIS-AsyncRLVR` (Dual-Clipped IS + Adaptive KL Trust Region + ESS-Adaptive Staleness Gate + Periodic Draft Sync $k=2$)** | `[PROMISING]` | Eliminates $\tau \in \{4, 6, 8\}$ collapse: **0.930** ($\tau=4$), **0.915** ($\tau=6$), **0.898** ($\tau=8$) Pass@1; IS Var **0.236–0.276**, ESS/N **0.712–0.752**; **2.09×–2.39×** TTT speedup vs Sync GRPO (**1.11×–1.27×** vs `StaleGuard-StreamRL`); scales to **2.84×** vs Sync GRPO at heavy-tail $\alpha=1.35$ | Approximate (bounded off-policy trust region); exact Popoviciu bound (`0.0576` on `[0.80, 1.28]`) & 8 Lean 4 `Init` theorems | Dual-clipping caps variance independently of unclipped tail magnitude while adaptive $\beta_{\text{KL}}$ damps per-step drift; misses `0.80` target only under extreme reward-flip noise ($\eta \ge 0.25$) |
| **`StaleGuard-StreamRL` (Loop 9 Baseline, $\tau_{\max}=2$, DAPO Clip-Higher)** | `[MIXED]` | Stable at **0.902** Pass@1 (IS Var `0.043`, ESS `0.955`), **1.88×** TTT speedup vs Sync GRPO (`1160.6s` vs `2179.2s`) | Approximate ($\tau \le 2$) | Prevents collapse by capping staleness at $\tau = 2$, leaving `1.11×–1.27×` throughput headroom unused compared to `ClipIS-AsyncRLVR` at $\tau \in [4, 8]$ |
| **Colocated Sync GRPO ($\tau = 0$)** | `[MIXED]` | Highest asymptotic Pass@1 (**0.968**), zero IS variance, but **2179.2s** TTT at $\alpha=1.65$ (**3100.8s** at $\alpha=1.35$) | Exact ($\tau = 0$) | Heavy-tailed Pareto stragglers stall the entire cluster at batch-end barriers; useful as an on-policy oracle |
| **Unclipped IS Async RLVR (full ratio $\rho_\tau$, no clipping)** | `[NOT PROMISING]` | IS Var explodes to **5.543** ($\tau=4$), **15.118** ($\tau=6$), **35.581** ($\tau=8$); ESS drops to **0.070–0.192**; collapses to **0.040** Pass@1 (`TTT = INF`) | Unbiased in expectation, unusable variance | Log-normal IS variance grows as $\exp(2\tau D_{\text{KL}}) - 1$, drowning gradient signal at $\tau \ge 4$ |
| **Unbounded Async RLVR (no IS correction, no KL trust region)** | `[NOT PROMISING]` | Stable at $\tau \le 2$ (`0.916–0.946`), collapses to **0.040** Pass@1 (`TTT = INF`) for all $\tau \in \{4, 6, 8\}$ | Approximate (uncorrected off-policy) | Uncorrected policy-gradient bias and drift overwhelm verifiable RLVR signal past $\tau = 2$ |
| **Stale Speculative Draft-Model Sync Cadence ($k \ge 8$ steps)** | `[NOT PROMISING]` | Draft acceptance drops from **0.640** ($k=2$, `1.74×` rollout speedup) to **0.195** ($k=8$, `0.99×`) and **0.040** ($k=16$, step time `27.19s`) | Exact rejection sampling model | Draft-target KL drift accumulates linearly with $k$; past $k=8$ verify overhead exceeds draft savings |
| **Aggressive Over-Clipping ($\epsilon_{\text{hi}} \le 0.05$)** | `[NOT PROMISING]` | `eps_hi=0.02`: **0.694** Pass@1 (`TTT = INF`, `98.1%` clipped); `eps_hi=0.05`: **74** steps to target vs **44** at `eps_hi=0.28` | Approximate (over-constrained) | Clipping $>95\%$ of tokens starves positive policy-gradient updates |

## Reusable Verified Primitives (For Other Problems)
- **Dual-Clipped IS Surrogate (`async-rlvr-importance-clip/theory.py:dual_clip_surrogate`)**: Asymmetric DAPO Clip-Higher (`eps_lo=0.20, eps_hi=0.28`) combined with Ye et al. negative-advantage cap (`dual_clip_c=3.0`) and bounded effective weight output.
- **ESS-Adaptive Staleness Gate (`async-rlvr-importance-clip/theory.py:ess_adaptive_staleness_gate`)**: Hysteresis-band controller mapping live Kish normalized ESS and KL divergence to safe async staleness $\tau_{\text{eff}} \in [\tau_{\min}, \tau_{\max}]$.
- **Speculative Draft-Sync Cadence Model (`async-rlvr-importance-clip/theory.py:speculative_speedup_factor`)**: Closed-form acceptance decay vs amortized broadcast overhead model locating the optimal refresh interval ($k^* = 2$).
- **Pure Lean 4 `Init` Async RLVR Theorem Suite (`async-rlvr-importance-clip/proofs.lean`)**: 8 machine-checked theorems (`0 Mathlib`, `0 sorry`, `0 custom axioms`) covering clipped IS range containment, Popoviciu variance upper bound, strict tail variance reduction, ESS upper/lower bounds, strict ESS drop under weight skew, trust-region step bound, and async throughput vs staleness KL-budget trade-off.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `known_barrier`
  - **`strategy`:** Unclipped Importance-Sampling Async RLVR (`unclipped_is_async`), applying exact off-policy ratio $\rho_\tau = \pi_\theta / \pi_{\text{old}}$ with zero clipping.
  - **`breaks_at`:** At $\tau \ge 4$ (with $D_{\text{KL}}^{\text{step}} = 0.24$, Pareto $\alpha=1.65$), empirical IS variance jumps to **`5.543`** ($\tau=4$), **`15.118`** ($\tau=6$), and **`35.581`** ($\tau=8$) while ESS collapses to **`0.192 -> 0.070`**, driving Pass@1 to **`0.040`** (`TTT = INF`).
  - **`salvage`:** Token-level importance ratios remain essential when bounded inside the dual-clipped trust region (`eps_lo=0.20, eps_hi=0.28, c=3.0`).
  - **`closeness`:** Unclipped IS only converges at $\tau \le 1$ (`IS Var = 0.589`, `ESS = 0.632`), or if per-step KL is kept tiny ($D_{\text{KL}}^{\text{step}} < 0.04$).

- **`kind`:** `known_barrier`
  - **`strategy`:** Unbounded Asynchronous RLVR (`unbounded_async`) running $\tau \in [4, 8]$ without IS clipping, KL trust region, or ESS throttling.
  - **`breaks_at`:** Immediately at **`tau >= 4`** (`kl_per_step_base = 0.24`), policy drift overwhelms verifiable RLVR rewards and Pass@1 collapses from `0.916` ($\tau=2$) to **`0.040`** (`TTT = INF`) for all $\tau \in \{4, 6, 8\}$.
  - **`salvage`:** Disaggregated async pipeline scheduling (`21.28–22.76s/step`) is fully reusable once gated by `ClipIS-AsyncRLVR`.
  - **`closeness`:** Safe only up to $\tau = 2$ without variance reduction (`0.946` at $\tau=1$, `0.916` at $\tau=2$).

- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Infrequent speculative draft-model weight sync ($k \ge 8$ optimizer steps between refreshes) to amortize broadcast overhead below `1.1%`.
  - **`breaks_at`:** At **`k >= 8`** (with $D_{\text{KL}}^{\text{step}} = 0.24$), average draft staleness degrades token acceptance to **`0.195`**, collapsing net speculative rollout speedup to **`0.99x`** (net slowdown); by **`k = 16`**, acceptance falls to **`0.040`** and step time climbs from `21.77s` to `27.19s`.
  - **`salvage`:** Periodic sync every **`k = 2`** steps balances acceptance (`0.640`) and broadcast overhead (`7.4%`) for a **`1.74x`** net rollout speedup.
  - **`closeness`:** Longer sync intervals ($k \ge 8$) only remain viable when per-step KL drift is very small ($D_{\text{KL}}^{\text{step}} \le 0.05$).

- **`kind`:** `regime_inversion`
  - **`strategy`:** Aggressive IS over-clipping ($\epsilon_{\text{hi}} \le 0.05$) to force near-zero IS variance at $\tau = 6$.
  - **`breaks_at`:** At **`eps_hi = 0.02`**, `98.1%` of tokens clip and policy learning stalls at **`0.694`** Pass@1 (`TTT = INF`); at **`eps_hi = 0.05`**, `95.2%` clip and convergence slows to **`74` steps** (vs `41–44` steps at `eps_hi = 0.12..0.28`).
  - **`salvage`:** Asymmetric DAPO Clip-Higher (`eps_hi = 0.28`, `eps_lo = 0.20`) preserves stability while maintaining fast convergence.
  - **`closeness`:** Tight clipping ($\epsilon_{\text{hi}} = 0.05$) only avoids starvation under near-on-policy rollouts ($\tau \le 1$) with tiny KL drift.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Validate `ClipIS-AsyncRLVR` dual-clip thresholds on full-scale token-level PPO/GRPO trajectories with real LLM log-prob variance correlations across reasoning steps.
- [ ] Couple `ClipIS-AsyncRLVR` with `VarOpt-AdaptiveG` (Loop 9) to quantify joint savings when reward-model flip noise approaches $\eta = 0.15\text{--}0.20$.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.11 (Audit v2 Frontier #9 — Async RLVR Beyond $\tau=2$):** `[Empirical Note — Promising]` Combining dual-clipped importance sampling (`eps_lo=0.20, eps_hi=0.28, c=3.0`), an adaptive KL-penalty trust region ($D_{\text{target}}=0.04$), an ESS-adaptive staleness gate, and periodic draft-model weight sync ($k=2$) eliminates the $\tau \in [4, 8]$ Pass@1 collapse observed in prior loops: **`ClipIS-AsyncRLVR`** sustains **`0.898–0.930`** Pass@1 (`IS Var 0.236–0.276`, `ESS/N 0.712–0.752`) and delivers **`2.09×–2.39×`** TTT speedup over Sync GRPO (**`1.11×–1.27×`** over `StaleGuard-StreamRL`, rising to **`2.84×`** under $\alpha=1.35$ heavy tails). Unclipped IS (`Var = 5.54–35.58`), unbounded async (`0.040` Pass@1 at $\tau \ge 4$), stale draft sync ($k \ge 8$, `<1.0x`), and aggressive over-clipping ($\epsilon_{\text{hi}} \le 0.05$) are all falsified with exact `breaks_at` thresholds. All 8 core theorems are machine-checked in pure Lean 4.37.1 (`async-rlvr-importance-clip/proofs.lean`, `0 sorry`, `0 Mathlib`, `0 custom axioms`).
