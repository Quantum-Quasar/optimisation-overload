# `async-rlvr-importance-clip` — On-Policy Asynchronous RLVR Beyond $\tau = 2$

Wave 16 / Loop 2 research lab addressing **Audit v2 Frontier #9**: eliminating the $\tau \in [4, 8]$ Pass@1 collapse documented in `rlvr-rollout-scheduling` and `e2e-rlvr-posttrain-sim` via importance-weight variance reduction.

## Problem & Method

In prior loops, unbounded async RLVR ($\tau \in [4, 8]$) collapsed to **4.0% Pass@1** because log-normal importance-sampling variance grows exponentially as $\mathrm{Var}(\rho_\tau) = \exp(2\tau D_{\text{KL}}) - 1$. `StaleGuard-StreamRL` (Loop 9) avoided collapse only by capping staleness at $\tau_{\max} = 2$.

`ClipIS-AsyncRLVR` safely pushes async RLVR to $\tau \in \{4, 6, 8\}$ by combining four mechanisms:
1. **Dual-Clipped IS Ratio:** Asymmetric DAPO Clip-Higher bounds ($[1-\epsilon_{\text{lo}}, 1+\epsilon_{\text{hi}}] = [0.80, 1.28]$) plus Ye et al. negative-advantage upper cap ($c = 3.0$), giving an analytical Popoviciu variance bound of $0.0576$ on $[0.80, 1.28]$.
2. **Adaptive KL-Penalty Trust Region:** Multiplicative dual-ascent controller on $\beta_{\text{KL}}$ targeting $D_{\text{target}} = 0.04$ to damp per-step policy divergence.
3. **ESS-Adaptive Staleness Gate:** Monitors Kish's normalized effective sample size $\mathrm{ESS}/N$ and live KL to throttle $\tau_{\text{eff}}$ down on skew and reopen it up to $\tau_{\max}$ when healthy.
4. **Periodic Speculative Draft-Model Weight Sync:** Syncs the draft head every $k=2$ optimizer steps (`64.0%` acceptance, `1.74×` net rollout speedup, `7.4%` sync overhead).

## Baselines Compared
1. `sync_grpo` — Colocated on-policy GRPO ($\tau = 0$, batch-end straggler barrier).
2. `unbounded_async` — Naive off-policy async RLVR ($\tau = 4, 6, 8$, no IS clipping / no trust region).
3. `staleguard_streamrl` — Loop 9 baseline (caps at $\tau_{\max} = 2$, DAPO Clip-Higher).
4. `unclipped_is_async` — Full off-policy IS weighting $\rho_\tau$ without clipping (variance explosion).
5. `clipis_async_rlvr` — Proposed dual-clipped IS + KL trust region + ESS gate + periodic draft sync.

## Key Results

### Staleness Sweep ($\tau \in \{1, 2, 4, 6, 8\}$, Pareto $\alpha=1.65$, $\eta=0.0$)

| $\tau$ | Method | $\bar{\tau}_{\text{eff}}$ | Pass@1 | IS Var | ESS/N | Step (s) | TTT (0.80) | Collapsed? |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | `sync_grpo` | 0.00 | 0.968 | 0.000 | 1.000 | 90.80 | 2179.2s | no |
| 2 | `staleguard_streamrl` | 2.00 | 0.902 | 0.043 | 0.955 | 25.23 | 1160.6s | no |
| 4 | `unbounded_async` | 4.00 | 0.040 | 0.000 | 1.000 | 22.76 | INF | **YES** |
| 4 | `unclipped_is_async` | 4.00 | 0.040 | 5.543 | 0.192 | 22.76 | INF | **YES** |
| 4 | `clipis_async_rlvr` | 4.00 | **0.930** | 0.236 | 0.752 | 22.76 | **910.4s** | no |
| 6 | `unbounded_async` | 6.00 | 0.040 | 0.000 | 1.000 | 21.77 | INF | **YES** |
| 6 | `unclipped_is_async` | 6.00 | 0.040 | 15.118 | 0.109 | 21.77 | INF | **YES** |
| 6 | `clipis_async_rlvr` | 6.00 | **0.915** | 0.259 | 0.728 | 21.77 | **957.9s** | no |
| 8 | `unbounded_async` | 8.00 | 0.040 | 0.000 | 1.000 | 21.28 | INF | **YES** |
| 8 | `unclipped_is_async` | 8.00 | 0.040 | 35.581 | 0.070 | 21.28 | INF | **YES** |
| 8 | `clipis_async_rlvr` | 8.00 | **0.898** | 0.276 | 0.712 | 21.28 | **1042.9s** | no |

### Regime Sweeps at $\tau = 6$
- **CoT Length Variance (Pareto $\alpha$):** Speedup vs Sync GRPO scales from `1.64×` ($\alpha=3.50$) to `1.92×` ($\alpha=2.20$), `2.28×` ($\alpha=1.65$), and **`2.84×`** ($\alpha=1.35$, `1093.0s` vs `3100.8s`).
- **Reward-Model Noise ($\eta$ flip rate):** `ClipIS-AsyncRLVR` beats `StaleGuard-StreamRL` at $\eta = 0.00$ (`0.915` vs `0.902`), $\eta = 0.05$ (`0.911` vs `0.893`), and $\eta = 0.15$ (`0.851` vs `0.814`). Both miss the `0.80` Pass@1 target at $\eta = 0.25$ (`0.714` vs `0.631`).
- **Draft-Model Sync Cadence ($k$ steps):** Best balance at $k=2$ (`accept=0.640`, `1.74×` rollout speedup, `7.4%` overhead). Breaks at $k \ge 8$ (`accept=0.195`, `0.99×` speedup).
- **Over-Clipping Ablation ($\epsilon_{\text{hi}}$):** Aggressive clipping breaks at $\epsilon_{\text{hi}} \le 0.05$ (`eps_hi=0.02`: `0.694` Pass@1, `TTT=INF`, `98.1%` clipped; `eps_hi=0.05`: `74` steps vs `44` at `eps_hi=0.28`).

## Formal Lean 4 Proofs (`proofs.lean`)
8 pure Lean 4 `Init` theorems (`ZERO import Mathlib`, `ZERO sorry`, `ZERO custom axiom`):
- `clipped_is_range_bound`
- `clipped_is_variance_upper_bound`
- `clipped_is_strictly_reduces_tail_bound`
- `ess_upper_bound_two`
- `ess_lower_bound_two`
- `ess_strictly_drops_on_skew`
- `trust_region_step_bound`
- `async_throughput_staleness_tradeoff`

## Files
- `__init__.py` — Package metadata (zero relative imports)
- `theory.py` — Analytical dual-clipped IS, Popoviciu variance bound, ESS, KL controller, draft sync cadence, and async step-time model
- `simulator.py` — Deterministic 5-method multi-step RLVR simulator
- `benchmarks.py` — Full staleness, CoT variance, reward noise, draft sync, and over-clipping sweeps
- `verify.py` — Deterministic `<20s` CPU verifier + Lean 4 check
- `claim.json` — Canonical v1 verification contract
- `proofs.lean` — 8 pure Lean 4 `Init` theorems
- `tests/test_async_rlvr.py` — Unit, parity, determinism, and boundary tests

## Reproduction Commands
```bash
python3 async-rlvr-importance-clip/verify.py
python3 -m pytest async-rlvr-importance-clip/
$HOME/.elan/bin/lean async-rlvr-importance-clip/proofs.lean
```
