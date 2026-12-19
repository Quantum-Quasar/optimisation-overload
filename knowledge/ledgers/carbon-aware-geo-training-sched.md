# Ledger: Carbon-Aware Geo-Distributed LLM Training Scheduler (`EmbodiedOpt-CarbonSched`)
- **Directory:** `carbon-aware-geo-training-sched/`
- **Audit Section(s):** `Section 9.4`, `Section 10.2`
- **Verification Contract:** `python3 carbon-aware-geo-training-sched/verify.py && python3 -m pytest carbon-aware-geo-training-sched/ -v && $HOME/.elan/bin/lean carbon-aware-geo-training-sched/proofs.lean` (`PASS`)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`EmbodiedOpt-CarbonSched` (Joint Operational + Embodied + Migration DP + Hysteresis $\Delta\text{CI}^*$ + Async Pre-Staging)** | `[PROMISING]` | Cuts total lifecycle CO2 by **`-35.22%`** vs Static US-West 24/7 (`19,083.9 -> 12,363.0 kg`, saving `6,720.9 kg`), beats Naive Greedy Chasing by `924.3 kg` (**`5.25x`** lower migration CO2: `180.0` vs `945.0 kg`), and beats Temporal Pause-Resume by `7,087.3 kg` (`-36.44%`) with `0` pauses and **`100%` SLO compliance** even at `0h` slack. | Exact DP + exact lifecycle CO2 accounting + 8 Lean 4 theorems | Exploits anti-correlated diurnal solar/wind phases across 4 time zones so GPUs stay 100% utilized (zero idle embodied inflation) while async pre-staging cuts migration barrier `7.5x`. |
| **Naive Greedy Lowest-Carbon Hourly Chasing (Sync WAN Migrations)** | `[NOT PROMISING]` | Thrashes `21` blocking 1 TB WAN migrations burning **`945.0 kg`** CO2 (`5.25x` higher than `EmbodiedOpt` `180.0 kg`) + `2.1h` lost compute (`+120 kg` embodied), wasting `924.3 kg` total vs `EmbodiedOpt`. | Deterministic sim + Lean 4 theorems (`migration_breakeven_delta_ci`, `naive_chasing_thrash_cost`) | Chasing hourly dips below sync break-even $\Delta\text{CI}^* = 90.0\text{ g/kWh}$ turns migrations carbon-negative and burns downtime embodied CO2. |
| **Temporal-Only Pause-and-Resume Under Embodied Carbon Amortization** | `[NOT PROMISING]` | Breaks strictly above `E_emb > 32.37 kg/h`: inflates total lifecycle CO2 vs Static 24/7 by **`+1.92%`** at `40 kg/h` (`19,450.3` vs `19,083.9 kg`), `+6.17%` at `60 kg/h`, `+9.57%` at `80 kg/h`, and **`+12.35%`** at `100 kg/h` (while `EmbodiedOpt` saves `-25.57%` to `-44.81%`). | Deterministic sim + Lean 4 theorem (`pause_resume_embodied_inflation`) | Idle GPUs still accrue full amortized manufacturing CO2 (`40 kg/h`) plus keep-alive idle power; pausing `48h` adds `+1,920 kg` embodied CO2 vs only `1,553.6 kg` operational savings. |
| **Threshold-Based Temporal Pausing Under Tight / Zero Deadline Slack** | `[NOT PROMISING]` | Misses `W=120h` deadline SLO at every tested slack (`48h -> 70h` done / `50h` shortfall; `24h -> 60h`; `12h -> 51h`; `0h -> 49h` done / `71h` shortfall, `0%` SLO) vs `100%` SLO for `EmbodiedOpt`. | Deterministic sim + Lean 4 theorem (`zero_slack_deadline_violation`) | Fixed CI thresholds ignore remaining deadline budget; at zero slack (`H = W`), any pause strictly violates the SLO. |

## Reusable Verified Primitives (For Other Problems)
- **Exact Migration Break-Even Criterion $\Delta\text{CI}^*$ (`carbon-aware-geo-training-sched/carbon_models.py`, `proofs.lean` Theorem 2 & 6):** Closed-form $\Delta\text{CI}^* = 1000 C_{\text{mig}} / (P_{\text{active}} D)$ machine-checked in Lean 4 (`Init`); proves async background pre-staging (`12 kg`, `D=2h` $\implies 12.0\text{ g/kWh}$) lowers the migration barrier `7.5x` vs blocking sync (`45 kg`, `D=1h` $\implies 90.0\text{ g/kWh}$).
- **Lifecycle Carbon & Embodied-Inflation Inequality (`carbon-aware-geo-training-sched/proofs.lean` Theorems 1, 4, 8):** Machine-checked proof that pausing $K \ge 1$ hours strictly inflates total CO2 whenever $\Delta\text{CO}_2^{\text{op}} < K(E_{\text{emb}} + E_{\text{idle}})$, whereas 0-pause spatial shifting attains the exact minimum embodied floor $W \cdot E_{\text{emb}}$.
- **Finite-Horizon Deadline-Feasible Carbon DP (`carbon-aware-geo-training-sched/schedulers.py`, `proofs.lean` Theorem 7):** Exact $(t, w, r)$ Bellman solver (`<15 ms` on CPU for $H=168, W=120, R=4$) with hard feasibility pruning (`H - t >= W - w`) that generalizes directly to DVFS energy-Pareto (`dvfs-energy-pareto/`) and geo-WAN DiLoCo (`byzantine-geo-wan-diloco/`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Naive greedy lowest-carbon hourly region chasing (`argmin_r CI_r(t)`) with blocking synchronous 1 TB checkpoint WAN migrations and zero hysteresis.
  - **`breaks_at`:** Every hourly region hop where $\text{CI}_{\text{old}} - \text{CI}_{\text{new}} < \Delta\text{CI}^*_{\text{sync}} = 90.0\text{ gCO}_2\text{eq/kWh}$ (`45 kg / 0.5 MWh` for 1h dwell). Over 120h of training, triggers `21` blocking migrations burning `945.0 kg` CO2 (`5.25x` higher than `EmbodiedOpt`'s `180.0 kg`) plus `2.1h` lost compute (`+120 kg` extra embodied CO2), wasting `924.3 kg` total vs `EmbodiedOpt`.
  - **`salvage`:** Spatial shifting itself still captures `~30.4%` gross operational carbon reduction across anti-correlated time zones.
  - **`closeness`:** Revived by replacing blocking sync transfer with async background checkpoint pre-staging (`12 kg`, `0.004h` cutover) + DP hysteresis gating (`EmbodiedOpt-CarbonSched`), cutting migration CO2 `5.25x` (`945.0 -> 180.0 kg`).

- **`kind`:** `regime_inversion`
  - **`strategy`:** Single-region temporal-only pause-and-resume (pausing during the `H - W = 48` highest-CI hours in `US-West` to minimize operational carbon).
  - **`breaks_at`:** Strictly above embodied carbon rate `E_emb > 32.37 kgCO2eq/h` (`1,553.6 kg` operational savings divided by `48` paused hours). At `40 kg/h` (512x H100), pausing adds `+1,920.0 kg` extra embodied CO2, inflating total lifecycle CO2 by `+1.92%` (`19,450.3` vs `19,083.9 kg` static), worsening to `+6.17%` (`60 kg/h`), `+9.57%` (`80 kg/h`), and `+12.35%` (`100 kg/h`).
  - **`salvage`:** Temporal pausing remains net-positive only on depreciated/low-embodied hardware (`E_emb <= 25 kg/h`, saving `-2.05%` to `-6.93%`) or grids with extreme $>400\text{ g/kWh}$ diurnal swings.
  - **`closeness`:** Replaced by spatial shifting across time zones (`EmbodiedOpt-CarbonSched`), which achieves `0` pauses and `-25.57%` to `-44.81%` total lifecycle CO2 reduction across all embodied rates `10..100 kg/h`.

- **`kind`:** `counterexample`
  - **`strategy`:** Fixed carbon-intensity threshold pausing (`run iff CI(t) <= 200 gCO2eq/kWh`) in a single region without deadline-aware slack tracking.
  - **`breaks_at`:** Immediately whenever the number of hours with `CI <= 200 g/kWh` inside `[0, H)` is less than `W = 120h`: misses the deadline SLO at every tested slack (`48h` slack $\to$ `70h` done / `50h` shortfall; `24h` $\to$ `60h`; `12h` $\to$ `51h`; `0h` zero slack $\to$ `49h` done / `71h` shortfall, `0%` SLO compliance).
  - **`salvage`:** Threshold gating is computationally $O(1)$ per hour and works only for non-deadline batch jobs (`H -> infinity`) with low embodied carbon.
  - **`closeness`:** Enforcing hard remaining-work feasibility `H - t >= W - w` inside the `(t, w, r)` Bellman DP restores `100%` deadline SLO compliance even at `0h` slack.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `EmbodiedOpt-CarbonSched` to **stochastic MPC (receding-horizon DP)** under realistic 24h grid-carbon forecast uncertainty ($\pm 15\%$ MAE) vs perfect-foresight oracle.
- [ ] Compose `EmbodiedOpt-CarbonSched` with **DVFS GPU power capping** (`dvfs-energy-pareto/`) so the DP chooses `(region, GPU_power_cap)` jointly when migration is blocked.
- [ ] Model **multi-job shared-cluster embodied carbon** where paused GPUs are immediately backfilled by low-priority inference/eval workloads (reducing effective idle embodied penalty).

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 9.4 / Section 10.2 (`Carbon-Aware Geo-Distributed Training`):** `[Empirical Note — Promising]` Exact lifecycle carbon modeling + Bellman DP + 8 pure Lean 4 core theorems (`carbon-aware-geo-training-sched/`) show that **`EmbodiedOpt-CarbonSched`** (joint operational + embodied + migration DP with hysteresis $\Delta\text{CI}^*$ and async checkpoint pre-staging) cuts 512x H100 total lifecycle CO2 by **`-35.22%`** (`19,083.9 -> 12,363.0 kg`) vs Static 24/7, saves `924.3 kg` vs Naive Greedy Chasing (`5.25x` lower migration CO2), and beats Temporal Pause-Resume by `-36.44%` with `0` pauses and `100%` deadline SLO compliance even at `0h` slack.
- **Section 9.4 / Section 10.2 (`Carbon Scheduling Graveyard`):** `[Empirical Note — Not Promising]` Three naive carbon-shifting strategies are falsified (`carbon-aware-geo-training-sched/`): (1) greedy hourly region chasing thrashes `21` blocking 1 TB WAN migrations (`945 kg`, `5.25x` waste) below sync $\Delta\text{CI}^* = 90.0\text{ g/kWh}$; (2) pure temporal pausing inflates total lifecycle CO2 (`+1.92%` to `+12.35%`) strictly above `E_emb > 32.37 kg/h`; and (3) threshold pausing violates deadline SLOs by `50h–71h` at `0h–48h` slack.
