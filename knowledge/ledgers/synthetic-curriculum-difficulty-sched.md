# Ledger: Online Difficulty-Adaptive Curriculum Scheduling for RLVR / GRPO
- **Directory:** `synthetic-curriculum-difficulty-sched/`
- **Audit Section(s):** Sec 4.11 / Wave 19 Frontier (RLVR / GRPO Rollout Efficiency)
- **Verification Contract:** `python3 synthetic-curriculum-difficulty-sched/verify.py` (`PASS`) | `python3 -m pytest synthetic-curriculum-difficulty-sched/` (`PASS`) | `$HOME/.elan/bin/lean synthetic-curriculum-difficulty-sched/proofs.lean` (`PASS`)
- **Last Updated:** Loop 19 / Wave 19 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`VarMax-OnlineCurr` (Beta-Bernoulli Thompson/UCB + Dynamic $G(p)$ + 14% Anchor)** | `[PROMISING]` | **`81.30%`** overall pass (`T0=100.0%`, `T1=99.6%`, `T2=90.4%`, `T3=35.3%`): **`+36.54 pp`** over Uniform (`44.76%`), **`+30.30 pp`** over Static-Buckets (`51.00%`), **`+57.63 pp`** over Hardest-First (`23.67%`); **`28.7%`** mean zero-grad waste (`2.14×` lower than Uniform, `1.84×` active rollouts/step); reaches `60%/70%` in `97.8/128.0` steps (no baseline reaches `60%`) | Deterministic 5-seed iso-rollout sim | 4-tier IRT/Rasch RLVR pool (`400` prompts), $B=256$ rollouts/step, 160 steps |
| **Pure Lean 4.37.1 Formal Proofs (`proofs.lean`)** | `[PROMISING]` | **`10/10`** pure `Init` theorems (`exit 0`, `0` `sorry`, `0` `import Mathlib`, `0` custom axioms): `4*p*(N-p) <= N*N` with equality iff `2*p = N`, zero-grad boundary identities, `P_active(p,G)` monotonicity in $G$, boundary impossibility, and iso-work speedup bound `k*rCurr <= rBase` | Yes (machine-checked) | Pure Lean 4.37.1 `Init` core |
| **`VarMax-FixedG8` (Online Frontier + 14% Anchor, Fixed $G=8$)** | `[MIXED]` | Lowest raw waste (`16.8%` mean / `18.7%` late), but trails dynamic $G(p)$ by **`-6.09 pp`** overall (`75.21%` vs `81.30%`, `T3=20.8%` vs `35.3%`) and reaches `70%` **`1.125×` slower** (`144.0` vs `128.0` steps) due to `2×` lower frontier prompt throughput at iso-rollout budget | Deterministic 5-seed sim | Prefer dynamic $G(p) \in \{4, 8, 12\}$ when prompt diversity drives learning speed |
| **Uniform Random Prompt Sampling (Fixed $G=8$)** | `[NOT PROMISING]` | **`61.3%`** mean / **`61.0%`** late zero-gradient rollout waste; stalls at `44.76%` overall pass (`T2=12.2%`, `T3=0.5%`, never reaches `60%`) | Deterministic 5-seed sim | Fails whenever prompt pool spans wide difficulty bands ($p \to 0$ or $p \to 1$) |
| **Static Difficulty Buckets ($t=0$ Calibrated, Fixed $G=8$)** | `[NOT PROMISING]` | Goes stale as capability rises: late zero-gradient waste surges from `47.5%` mean to **`71.1%`** late, stalling at `51.00%` overall pass (`T3=1.2%`) | Deterministic 5-seed sim | Fails once $\Delta \theta > 1.5$ shifts frontier past frozen $t=0$ bucket |
| **Pure Hardest-First Sampling (Fixed $G=8$)** | `[NOT PROMISING]` | Collapses onto $p=0$ zero-gradient cliff: **`99.9%`** zero-gradient waste, `0.0%` Tier-3 pass, `23.67%` overall pass | Deterministic 5-seed sim | Any pool where hardest prompts have $p < 0.005$ |
| **Zero-Anchor Pure Frontier `VarMax-NoAnchor` (`anchor_frac = 0.0`)** | `[NOT PROMISING]` | Tier-0 retention drops **`-8.9 pp`** (`100.0% -> 91.1%` forgetting), overall pass drops **`-8.48 pp`** (`81.30% -> 72.82%`), steps-to-70% slows **`+14.8%`** (`128.0 -> 147.0`) | Deterministic 5-seed sim | Multi-tier RLVR with interference forgetting when rehearsal `< 3%` |

## Reusable Verified Primitives (For Other Problems)
- **`VarMaxOnlineCurrScheduler` + `dynamic_group_size(p_hat)` (`synthetic-curriculum-difficulty-sched/schedulers.py`)**: Drop-in hierarchical discounted Beta-Bernoulli Thompson/UCB prompt scheduler targeting $p(x) \approx 0.5$ with dynamic $G(p) \in \{4, 8, 12\}$ allocation and anti-forgetting anchor replay.
- **Exact GRPO Variance & Active-Group Primitives (`synthetic-curriculum-difficulty-sched/environment.py`, `proofs.lean`)**: `bernoulli_variance`, `active_group_prob`, `expected_sample_variance`, plus 10 Lean 4.37.1 `Init` theorems proving midpoint optimality, $G$-monotonicity, and iso-work compute speedup bounds.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Uniform random prompt sampling with fixed GRPO group size $G=8$ across a 4-tier difficulty pool.
  - **`breaks_at`:** **`61.3%` mean (`61.0%` late) zero-gradient rollout waste** once easy tiers saturate ($p \to 1$) while hard tiers remain at $p \approx 0$; stalls at `44.76%` overall pass (`T3 = 0.5%`, never reaches `60%` in 160 steps).
  - **`salvage`:** Uniform sampling naturally prevents Tier-0 forgetting (`97.5%` retention) because every tier receives `25%` rehearsal.
  - **`closeness`:** Replace uniform frontier sampling with online Beta-Bernoulli variance targeting while keeping a `10%–14%` anti-forgetting anchor mix.
- **`kind`:** `regime_inversion`
  - **`strategy`:** Static offline difficulty buckets calibrated once at $t=0$ around $p_0 \approx 0.5$ (fixed $G=8$).
  - **`breaks_at`:** Once shared policy capability rises by $\Delta \theta > 1.5$ above initialization, the frozen bucket saturates to $p > 0.90$, driving late zero-gradient waste to **`71.1%`** and stalling overall pass at `51.00%` (`T3 = 1.2%`).
  - **`salvage`:** Beats Uniform early in training (`47.5%` vs `61.3%` mean waste; `51.00%` vs `44.76%` pass) before staleness sets in.
  - **`closeness`:** Refresh difficulty posteriors online via discounted Beta-Bernoulli updates (`bin_decay = 0.82`) on observed bins only.
- **`kind`:** `known_barrier`
  - **`strategy`:** Pure hardest-first curriculum sampling (always selecting top-20% highest-difficulty prompts at $G=8$).
  - **`breaks_at`:** True pass rate $p(x) < 0.005$ yields $P_{\text{active}}(p, 8) < 4\%$, collapsing to **`99.9%` zero-gradient rollout waste** and `23.67%` overall pass (`0.0%` Tier-3 pass); Lean 4 `active_prob_zero_at_boundaries` proves no finite $G \ge 1$ rescues $p = 0$.
  - **`salvage`:** Hardest prompts become high-value once intermediate tiers lift $\theta_{\text{shared}}$ within $p \in [0.15, 0.85]$.
  - **`closeness`:** Target the moving $p(x) \approx 0.5$ maximum-variance frontier instead of minimum-$p$ prompts.
- **`kind`:** `counterexample`
  - **`strategy`:** Pure max-variance frontier scheduling with zero anti-forgetting anchor replay (`VarMax-NoAnchor`, `anchor_frac = 0.0`).
  - **`breaks_at`:** Once mastered Tier-0 prompts reach $p > 0.95$, their variance $p(1-p) < 0.0475$ drops them from the frontier (rehearsal `< 3%`), triggering catastrophic forgetting (`T0: 100.0% -> 91.1%`, `-8.9 pp`; overall pass `-8.48 pp`: `81.30% -> 72.82%`).
  - **`salvage`:** Maintains low zero-gradient waste (`25.0%`) and strong Tier-2 learning (`81.1%`).
  - **`closeness`:** Allocate `12%–14%` of rollout budget to mastered-tier anchor rehearsal (`anchor_frac = 0.14`) using compact $G=4$ groups.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `VarMax-OnlineCurr` with `async-rlvr-importance-clip` (`ClipIS-AsyncRLVR`) so dynamic $G(p)$ groups and staleness-aware IS clipping co-optimize RLVR throughput and off-policy stability.
- [ ] Extend the Beta-Bernoulli tracker with continuous embedding-kernel (GP/logistic) difficulty generalization for unseen zero-shot prompt pools.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Sec 4.11 (Wave 19 RLVR Curriculum Scheduling):** `[Empirical Note — Promising]` `VarMax-OnlineCurr` (hierarchical discounted Beta-Bernoulli Thompson/UCB targeting $p(x)\approx 0.5$ + dynamic $G(p)\in\{4,8,12\}$ + `14%` anti-forgetting anchor) cuts GRPO zero-gradient rollout waste **`2.14×`** vs Uniform (`28.7%` vs `61.3%`) and **`2.45×`** vs stale Static-Buckets late waste (`29.0%` vs `71.1%`), lifting final pass rate **`+36.54 pp`** (`81.30%` vs `44.76%`) with `100.0%` Tier-0 retention, backed by **10 pure Lean 4.37.1 `Init` theorems** (`0` `sorry`, `0` custom axioms).
