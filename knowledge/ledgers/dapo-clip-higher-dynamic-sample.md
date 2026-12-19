# Ledger: DAPO Decoupled Clip, Dynamic Sampling & Token-Level Long-CoT RLVR Stability
- **Directory:** `dapo-clip-higher-dynamic-sample/`
- **Audit Section(s):** Wave 47 — Long-CoT RLVR Stability (DAPO)
- **Verification Contract:** `python3 dapo-clip-higher-dynamic-sample/verify.py` (`PASS`)
- **Last Updated:** Wave 47 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Algo 1: `DAPO-ClipHigher-DynamicSample`** | `[PROMISING]` | **2.32x** exploration-token preservation (`83.75%` vs `36.13%`), **6.56x** entropy retention, **100%** active groups, **9.75x** gradient SNR gain at `1.87x` oversampling | Exact downside clip parity (`0.0`) + 9 Lean 4 theorems | Asymmetric $\varepsilon_{\text{high}}=0.28$ unlocks low-$p$ exploration; dynamic filtering removes $k\in\{0,G\}$ zero-grad groups |
| **Algo 2: `TokenLevel-SoftOverlong-PG`** | `[PROMISING]` | Eliminates **8.0x** length weight skew (`1.0x` vs `8.0x`, asymmetry `6.663` $\to$ `0.0`); cuts boundary cliff **256.0x** (`1.0` $\to$ `0.00391`) | Exact FP64 zero-sum (`0.0`) | Uniform $1/\sum L_i$ prevents verbose wrong-answer dilution; linear ramp over $L_{\text{cache}}=256$ removes truncation discontinuities |
| **F1: Symmetric Tight Clipping ($\varepsilon=0.20$)** | `[NOT PROMISING]` | Clips `63.88%` of positive exploration tokens; collapses 60-step entropy **6.56x** (`0.1132` vs `0.7425`) | Exact threshold + Monte Carlo | Upper cap $1.20$ starves low-probability CoT reasoning tokens whose ratio jumps into $(1.20, 1.28]$ |
| **F2: Static Unfiltered Batching** | `[NOT PROMISING]` | Wastes `47.28%` of update compute on zero-grad groups; degrades gradient SNR **9.75x** (`59.38` vs `578.94`) | Exact degeneracy + Monte Carlo | Mature RLVR mixes ($p\le 0.05$ or $p\ge 0.95$) generate high $p^G+(1-p)^G$ zero-variance groups |
| **F3: Sample-Level $1/L_i$ + Hard Truncation** | `[NOT PROMISING]` | Exact **8.0x** per-token weight skew (`L=128` vs `1024`), `6.663` asymmetry, `1.0` hard cliff jump | Exact algebraic skew + cliff | Per-response $1/L_i$ overweights short responses; hard $-1$ at $L_{\max}$ destabilizes near-horizon CoTs |

## Reusable Verified Primitives (For Other Problems)
- **`DecoupledClipHigherSurrogate`**: Asymmetric PPO clip $[1-\varepsilon_{\text{low}}, 1+\varepsilon_{\text{high}}]$ preserving downside trust region while expanding upward exploration headroom (`dapo-clip-higher-dynamic-sample/simulator.py`: `ppo_clipped_surrogate`; `proofs.lean`: `decoupled_clip_expands_upward_room`, `exploration_token_unclipped_under_clip_higher`).
- **`DynamicZeroGradGroupFilter`**: Online rejection sampling of $k \in \{0, G\}$ constant-reward groups maintaining 100% active policy-update density (`simulator.py`: `is_degenerate_group`, `evaluate_dynamic_sampling`; `proofs.lean`: `degenerate_constant_group_zero_advantage`, `dynamic_sampling_strictly_increases_active_density`).
- **`TokenLevelSoftOverlongLoss`**: Uniform $1/\sum_i L_i$ token normalization paired with $1/L_{\text{cache}}$-Lipschitz soft-overlong shaping (`simulator.py`: `soft_overlong_reward_penalty`; `proofs.lean`: `soft_overlong_penalty_bounded_monotone`, `soft_overlong_lipschitz_vs_hard_cliff`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `known_barrier`
  - **`strategy`:** F1 — Symmetric tight PPO clipping ($\varepsilon_{\text{low}} = \varepsilon_{\text{high}} = 0.20$) for long-CoT RLVR.
  - **`breaks_at`:** Low-probability exploration tokens with positive advantage and importance ratio $r \in (1.20, 1.28]$: clips `63.88%` of exploration tokens and collapses 60-step entropy by `6.56x` (`0.1132` vs `0.7425`).
  - **`salvage`:** The lower bound $1 - \varepsilon_{\text{low}} = 0.80$ remains essential to prevent destructive negative-advantage policy drift.
  - **`closeness`:** Viable only in short-horizon bandit tasks where policy entropy is already maintained by an explicit high-weight KL/entropy bonus.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** F2 — Static unfiltered prompt batching without zero-gradient-group rejection.
  - **`breaks_at`:** Mature RLVR training where $\ge 70\%$ of prompts have $p \le 0.05$ or $p \ge 0.95$ at $G=8$: `47.28%` of backward/update compute is wasted on zero-advantage groups and gradient SNR drops `9.75x`.
  - **`salvage`:** Static batching still provides an unbiased estimate of average pass rate for logging and curriculum difficulty tracking.
  - **`closeness`:** Acceptable only when an online IRT difficulty controller (`synthetic-curriculum-difficulty-irt/`) keeps every prompt tightly within $p \in [0.35, 0.65]$.
- **`kind`:** `false_step`
  - **`strategy`:** F3 — Sample-level $1/L_i$ loss normalization combined with a discontinuous hard truncation penalty at $L_{\max}$.
  - **`breaks_at`:** Variable-length CoT rollouts $L \in [128, 1024]$ with $L_{\max} = 1024$: induces exact `8.0x` per-token weight skew (`6.663` asymmetry) and a `1.0` reward cliff (`256x` larger than $L_{\text{cache}}=256$ soft shaping).
  - **`salvage`:** Group mean-centering $r_i - \bar{r}$ remains exact zero-sum (`0.0` error) when paired with token-level $1/\sum L_i$ normalization.
  - **`closeness`:** Unbiased only when all responses have identical fixed token length $L_i \equiv L$ and never approach $L_{\max}$.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Couple `DynamicZeroGradGroupFilter` with IRT adaptive curriculum sampling (`synthetic-curriculum-difficulty-irt/`) to drive dynamic oversampling overhead from `1.87x` down toward `1.05x`.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 47 (DAPO Clip-Higher, Dynamic Sampling & Token-Level PG):** `[Empirical Note — Promising]` Decoupled Clip-Higher ($\varepsilon_{\text{low}}=0.20, \varepsilon_{\text{high}}=0.28$) + Dynamic Sampling preserves `2.32x` more exploration tokens (`6.56x` entropy retention) and boosts batch gradient SNR `9.75x` by eliminating `47.28%` zero-gradient group waste, while token-level $1/\sum L_i$ weighting + soft-overlong shaping eliminates `8.0x` length-bias skew and cuts truncation cliffs `256.0x` (9 Lean 4.36.0 theorems, `dapo-clip-higher-dynamic-sample/`).
