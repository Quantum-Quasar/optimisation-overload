# Ledger: Prioritized Off-Policy Experience Replay & Exact Clipped IS Bias-Variance Bounds
- **Directory:** `off-policy-replay-importance-clip/`
- **Audit Section(s):** Wave 39 — Asynchronous RL Post-Training & Off-Policy Experience Replay
- **Verification Contract:** `python3 off-policy-replay-importance-clip/verify.py` (`PASS`)
- **Last Updated:** Wave 39 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Algo 1: `ExactClip-BV-Optimizer`** | `[PROMISING]` | Optimal $c^*=70.33$ at $\sigma=2.0, N=1024$ (`MSE=0.01821`) cuts MSE **2.87x** vs F1 (unclipped) and **23.44x** vs F2 (PPO $c=1.2$) | Exact FP64 (`3.32e-14` vs split quadrature) | Balances exact tail bias $\mathbb{E}[(\rho-c)_+]$ against clipped variance $\text{Var}(\min(\rho,c))/N$ |
| **Algo 2: `Staleness-Aware-PER-Clip`** | `[PROMISING]` | **206.94x** lower MSE than uniform unclipped replay (`0.4364` $\to$ `0.00211`) and **424.09x** lower than F3; Kish ESS `18.94%` $\to$ `74.09%` (`3.91x`) | Exact within-tier PER debiasing | Inverse-variance staleness-tier allocation avoids $1/P_{\text{tier}}$ weight blowup while preserving unbiasedness |
| **F1: Unclipped Off-Policy IS ($c=\infty$)** | `[NOT PROMISING]` | Variance explodes to `53.60` at $\sigma=2.0$; **2.87x** worse single-tier MSE, **206.94x** worse multi-tier MSE, ESS `18.94%` | Exact $\text{Var}=e^{\sigma^2}-1$ | Exponential log-normal tail variance destroys ESS at $\sigma \ge 1.5$ |
| **F2: Fixed Tight PPO Clip ($c=1.2$)** | `[NOT PROMISING]` | Clipping bias `0.6532` at $\sigma=2.0$ causes **23.44x** higher MSE (`0.4268` vs `0.0182`) | Exact | Fixed tight threshold creates an irreducible $O(1)$ bias floor at high staleness |
| **F3: Uncorrected Advantage-Only PER** | `[NOT PROMISING]` | **424.09x** higher MSE (`0.8944` vs `0.00211`) on multi-staleness async buffer | Empirical + exact drift | Over-samples shifted stale trajectories with zero IS or PER correction |

## Reusable Verified Primitives (For Other Problems)
- **`ExactLogNormalClippedISMoments`**: Closed-form normal-CDF bias, second moment, and MSE for $\min(\rho, c)$ under $\rho = \exp(-\sigma^2/2 + \sigma Z)$ with golden-section $c^*(\sigma, N)$ solver. Lives in `off-policy-replay-importance-clip/simulator.py` (`clipped_is_exact_moments`, `optimize_clip_threshold`) and `proofs.lean` (`clip_tail_decomposition`, `clip_second_moment_bound`, `clip_monotone_in_threshold`).
- **`InverseVarianceTieredPER`**: Multi-staleness replay weighting that allocates tier sampling probability proportionally to $1/v_t$ while debiasing only within-tier PER priorities, preventing $1/P_{\text{tier}}$ Kish ESS collapse. Lives in `simulator.py` (`simulate_async_replay_buffer`, `kish_ess`) and `proofs.lean` (`kish_ess_cauchy_schwarz_pair`, `per_is_weight_cancellation`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `known_barrier`
  - **`strategy`:** F1 — Unclipped off-policy importance sampling ($c = \infty$) on stale asynchronous trajectories.
  - **`breaks_at`:** $\sigma \ge 1.5$ ($\text{KL} \ge 1.125$ nats): at $\sigma = 2.0$, $\text{Var}(\rho) = e^4 - 1 = 53.60$, collapsing Kish ESS to `18.94%` and inflating multi-tier replay MSE by `206.94x`.
  - **`salvage`:** Unbiased for near-on-policy rollouts ($\sigma \le 0.4$, $\text{KL} \le 0.08$ nats).
  - **`closeness`:** Only viable when actor-learner sync latency is strictly bounded ($\tau \le 1$, $\sigma \le 0.4$).
- **`kind`:** `regime_inversion`
  - **`strategy`:** F2 — Applying standard PPO tight clipping ($c = 1.2$) unconditionally to stale off-policy replay batches.
  - **`breaks_at`:** $\sigma \ge 1.0, N \ge 256$: at $\sigma = 2.0, N = 1024$, clipping bias `0.6532` creates a `0.4268` MSE floor (`23.44x` worse than `ExactClip-BV-Optimizer`).
  - **`salvage`:** Tight clipping $c \approx 1.2$ remains appropriate for strictly on-policy PPO trust-region updates ($\sigma \le 0.25$).
  - **`closeness`:** Requires adaptive $c^*(\sigma, N)$ scaling with measured batch KL divergence.
- **`kind`:** `false_step`
  - **`strategy`:** F3 — Advantage-only prioritized experience replay ($P(i) \propto |A_i|$) without IS weighting or staleness decay.
  - **`breaks_at`:** Any multi-staleness replay buffer with policy drift ($\sigma \in [0.4, 2.2]$): produces `MSE = 0.8944` (`424.09x` worse than `Staleness-Aware-PER-Clip`).
  - **`salvage`:** Within-tier $|A_i|^\alpha$ prioritization is beneficial ONLY when paired with exact within-tier debiasing $(N_t P_{\text{within}}(i))^{-1}$ and inverse-variance tier allocation.
  - **`closeness`:** Only unbiased in stationary supervised learning with zero policy shift ($\sigma \equiv 0$).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `ExactClip-BV-Optimizer` to token-level geometric-mean sequence importance ratios (GSPO/CISPO) with exact length-dependent $\sigma(L)$ calibration.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 39 (Off-Policy Replay & Clipped IS Bounds):** `[Empirical Note — Promising]` `ExactClip-BV-Optimizer` ($c^*(\sigma, N)$ with `3.32e-14` quadrature FP64 parity) cuts high-staleness ($\sigma=2.0$) MSE by `2.87x` vs unclipped IS and `23.44x` vs fixed PPO $c=1.2$, while `Staleness-Aware-PER-Clip` reduces multi-staleness async replay MSE by `206.94x` vs uniform replay (`424.09x` vs uncorrected PER) and raises Kish ESS from `18.94%` to `74.09%` (`off-policy-replay-importance-clip/`, 10 Lean 4.36.0 theorems).
