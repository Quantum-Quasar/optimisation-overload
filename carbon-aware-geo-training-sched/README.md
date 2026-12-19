# `carbon-aware-geo-training-sched` — Joint Operational + Embodied Carbon Multi-Region LLM Training Scheduler (`EmbodiedOpt-CarbonSched`)

**Wave 21 Research Lab** investigating temporal and spatial carbon-intensity shifting for 512x H100-SXM5 LLM training across 4 time-zone-shifted geo-regions (`US-West`, `EU-North`, `APAC-East`, `US-Central`), explicitly modeling operational grid carbon (`gCO2eq/kWh`), hardware embodied-carbon amortization (`40 kgCO2eq/h` even when paused!), 1 TB checkpoint WAN migration overhead, and hard deadline SLOs.

## Problem Statement & Key Equations

Total lifecycle carbon over a training schedule of active hours $W$, paused hours $K$, and migrations $M$ is:
$$\text{CO}_2^{\text{total}} = \underbrace{\sum_{t} P(t)\,\text{CI}_{r(t)}(t)}_{\text{Operational}} + \underbrace{(W + K)\,E_{\text{emb}}}_{\text{Embodied}} + \underbrace{M\,C_{\text{mig}}}_{\text{WAN Migration}}.$$
Two fundamental thresholds govern carbon-aware scheduling:
1. **Migration Break-Even Threshold $\Delta\text{CI}^*$**: Switching regions for dwell window $D$ hours saves carbon **iff**:
   $$\Delta\text{CI} > \Delta\text{CI}^* = \frac{1000 \cdot C_{\text{mig}}}{P_{\text{active}} \cdot D}.$$
   For blocking 1 TB sync migration (`C_mig = 45 kg`, `P = 500 kW`, `D = 1h`), $\Delta\text{CI}^* = 90.0\text{ gCO}_2\text{eq/kWh}$. Async background checkpoint pre-staging (`C_mig = 12 kg`, `D = 2h`) drops the barrier **7.5x** to $\Delta\text{CI}^* = 12.0\text{ gCO}_2\text{eq/kWh}$.
2. **Embodied-Carbon Pause Inflation Barrier**: Pausing for $K$ hours saves operational carbon $\Delta\text{CO}_2^{\text{op}}$ but accrues $K\,(E_{\text{emb}} + P_{\text{idle}}\text{CI}_{\text{idle}})$ extra embodied+idle carbon. Whenever $E_{\text{emb}} > \Delta\text{CO}_2^{\text{op}} / K$ (`32.37 kg/h` on our 7-day `US-West` trace), **pure temporal pausing strictly increases total lifecycle CO2** vs running 24/7!

## Novel Algorithm: `EmbodiedOpt-CarbonSched`

Solves the exact finite-horizon Bellman DP over `(t, w, r)` ($t \in [0, H], w \in [0, W], r \in \{0..3\}$) with:
- Joint operational + embodied + migration cost objective,
- Hysteresis-gated async background checkpoint pre-staging (`Delta_CI*`),
- Hard deadline feasibility pruning (`H - t >= W - w`) guaranteeing `100%` SLO compliance even at `0h` slack.

## Headline Quantitative Results

### 1. Main 4-Way Comparison (`W=120h`, `H=168h`, `512x H100`, `E_emb=40 kg/h`)
| Scheduler | Total CO2 (kg) | vs Static | Op CO2 | Emb CO2 | Mig CO2 | Migs | Pauses | Deadline SLO |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Static US-West 24/7** | `19,083.9` | `0.00%` | `14,283.9` | `4,800.0` | `0.0` | `0` | `0` | `PASS` |
| **Naive Greedy Chasing** | `13,287.3` | `-30.37%` | `7,422.3` | `4,920.0` | `945.0` | `21` | `0` | `PASS` |
| **Temporal Pause-Resume** | `19,450.3` | **`+1.92%`** | `12,730.3` | `6,720.0` | `0.0` | `0` | `48` | `PASS` |
| **`EmbodiedOpt-CarbonSched`** | **`12,363.0`** | **`-35.22%`** | **`7,383.0`** | **`4,800.0`** | **`180.0`** | **`15`** | **`0`** | **`PASS`** |

### 2. Falsification Graveyard Summary (`breaks_at` Thresholds)
- **Naive Hourly Region Chasing WAN Thrash**: Breaks below sync $\Delta\text{CI}^* = 90.0\text{ g/kWh}$ — thrashes `21` blocking migrations burning `945.0 kg` (`5.25x` higher than `EmbodiedOpt` `180.0 kg`) + `2.1h` downtime (`+924.3 kg` total waste).
- **Temporal Pause-and-Resume Embodied Inflation**: Breaks strictly above `E_emb > 32.37 kg/h` — flips from `-2.05%` (`25 kg/h`) to `+1.92%` (`40 kg/h`), `+6.17%` (`60 kg/h`), `+9.57%` (`80 kg/h`), and `+12.35%` (`100 kg/h`), while `EmbodiedOpt` saves `-25.57%` to `-44.81%`.
- **Threshold Temporal Pausing Zero-Slack SLO Violation**: Breaks whenever low-CI hours `< W` — misses deadline by `50h` at `48h` slack and `71h` at `0h` slack (`0%` SLO), while `EmbodiedOpt` hits `100%` SLO even at `0h` slack.

## Machine-Checked Lean 4 Proofs (`proofs.lean`)

8 pure Lean 4.37.1 `Init` theorems (ZERO `import Mathlib`, ZERO `sorry`, ZERO custom axioms):
1. `lifecycle_carbon_identity`
2. `migration_breakeven_delta_ci`
3. `naive_chasing_thrash_cost`
4. `pause_resume_embodied_inflation`
5. `zero_slack_deadline_violation`
6. `async_prestaging_dominates_sync_migration`
7. `dp_bellman_optimality_step`
8. `spatial_shifting_zero_idle_embodied`

## Reproduction Commands

```bash
$HOME/.elan/bin/lean carbon-aware-geo-training-sched/proofs.lean
python3 carbon-aware-geo-training-sched/verify.py
python3 -m pytest carbon-aware-geo-training-sched/ -v
```
