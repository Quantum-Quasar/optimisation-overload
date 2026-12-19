# Ledger: IRT Adaptive Difficulty Calibration for Synthetic Math/Code Data Generation
- **Directory:** `synthetic-curriculum-difficulty-irt/`
- **Audit Section(s):** Wave 47 — Synthetic Data Curricula & IRT Sample Efficiency
- **Verification Contract:** `python3 synthetic-curriculum-difficulty-irt/verify.py` (`PASS`)
- **Last Updated:** Wave 47 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Algo 1: `IRT-2PL-ZoneOfProximal-Generator`** | `[PROMISING]` | **6.65x** info/FLOP vs F1 (`0.4255` vs `0.0640`), **28.16x** vs F2, **2.73x** vs F3; `100%` informative items; `+1.067` ability gain | Exact FP64 peak parity (`0.0`) + 9 Lean 4 theorems | Online EAP tracking keeps $b \approx \theta_t$ at peak Fisher info $a^2/4$ |
| **Algo 2: `FLOP-Aware-MultiScale-IRT-Router`** | `[PROMISING]` | **6.66x** info/FLOP vs F1 across curriculum; **1.23x** higher info/FLOP than Algo 1 at frontier ability $\theta=2.0$ (`b_opt = 1.3`) | Exact argmax over cost curve | Optimizes $I(\hat{\theta}; a, b) / C(b)$ when high-$b$ teacher synthesis FLOPs grow quadratically |
| **F1: Static Uniform Difficulty** | `[NOT PROMISING]` | **6.65x** lower info/FLOP (`0.0640`); only `30.31%` informative items; ability gain `+0.375` | Exact + simulation | $>69\%$ of synthesis FLOPs land on trivial ($p\approx 1$) or impossible ($p\approx 0$) problems |
| **F2: Hardest-Only ("Frontier Push")** | `[NOT PROMISING]` | **28.16x** lower info/FLOP (`0.0151`); `0.0%` informative items; stalls at `+0.068` | Exact collapse bound | $b = \theta + 3.0$ drives $p(1-p) < 0.045$, collapsing RLVR gradient signal |
| **F3: Uncalibrated Length/Keyword Proxy** | `[NOT PROMISING]` | **2.73x** lower info/FLOP (`0.1560`); only `37.97%` informative items | Simulation | Verbosity/keyword noise ($\sigma=2.2$) misplaces problems far from the ZPD |

## Reusable Verified Primitives (For Other Problems)
- **`IRT2PLFisherPeakTracker`**: Online EAP ability estimator + exact 2PL Fisher peak $a^2 p(1-p)$ (`synthetic-curriculum-difficulty-irt/simulator.py`: `eap_update_theta`, `irt_2pl_fisher_info`; `proofs.lean`: `bernoulli_variance_max_at_half`, `bernoulli_variance_strict_drop_off_center`).
- **`FLOPAwareDifficultyRouter`**: Cost-normalized difficulty selection $\arg\max_b I(\hat{\theta}; a, b)/C(b)$ (`simulator.py`: `select_flop_optimal_difficulty`; `proofs.lean`: `flop_efficiency_ratio_dominance`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** F1 — Static uniform difficulty sampling ($b \sim \text{Uniform}[-4, 4]$) for synthetic math/code data generation.
  - **`breaks_at`:** Any curriculum spanning $>4$ logits of difficulty: `69.7%` of generated problems fall outside $p \in [0.15, 0.85]$, cutting Fisher info/FLOP by `6.65x` (`0.0640` vs `0.4255`).
  - **`salvage`:** Uniform sampling is useful only as a tiny initial cold-start probe ($<2\%$ of budget) to bracket $\theta_0$ before switching to IRT targeting.
  - **`closeness`:** Viable only if synthetic generation cost is negligible and an offline verifier filters out degenerate groups before training.
- **`kind`:** `known_barrier`
  - **`strategy`:** F2 — Hardest-only ("frontier push") synthetic curriculum generating problems at $b = \theta + 3.0$.
  - **`breaks_at`:** Difficulty offset $b - \theta \ge 3.0$ (with $a \ge 1.5$): $p \le 0.011$, `0.0%` informative items, `28.16x` info/FLOP collapse (`0.0151` vs `0.4255`), stalling student learning at `+0.068`.
  - **`salvage`:** Ultra-hard items can still be distilled via supervised SFT on teacher solutions (where gradient does not vanish at $p=0$), just not via binary RLVR.
  - **`closeness`:** Requires dense step-level Process Reward Models (PRMs) or SFT cold-start to supply non-zero gradient when binary pass rate $p \to 0$.
- **`kind`:** `false_step`
  - **`strategy`:** F3 — Using uncalibrated prompt length or keyword heuristics as a synthetic difficulty proxy.
  - **`breaks_at`:** Calibration error $\sigma_{\text{err}} \ge 2.0$ logits: drops informative item fraction to `37.97%` and degrades info/FLOP by `2.73x` (`0.1560` vs `0.4255`).
  - **`salvage`:** Surface features can initialize a warm-start prior for IRT difficulty $b_i$ if subsequently refined by empirical rollout pass rates.
  - **`closeness`:** Acceptable only when a calibrated regression head achieves $\sigma_{\text{err}} < 0.5$ logits against empirical 2PL difficulty.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Feed `IRT-2PL-ZoneOfProximal-Generator` directly into `dapo-clip-higher-dynamic-sample/` to eliminate dynamic-sampling oversampling overhead while keeping 100% active RLVR groups.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 47 (IRT Adaptive Synthetic Curriculum):** `[Empirical Note — Promising]` Online 2PL IRT EAP difficulty targeting (`IRT-2PL-ZoneOfProximal-Generator`) improves synthetic math/code Fisher information per FLOP by `6.65x` vs uniform sampling, `28.16x` vs hardest-only, and `2.73x` vs length proxies (`100%` informative items), while `FLOP-Aware-MultiScale-IRT-Router` adds another `1.23x` efficiency gain at frontier ability $\theta=2.0$ (9 Lean 4.36.0 theorems, `synthetic-curriculum-difficulty-irt/`).
