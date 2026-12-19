# Ledger: Hardware Lifecycle TCO & CapEx Depreciation Frontier (H100/B200/Rubin)
- **Directory:** `ai-capex-tco-depreciation-frontier/`
- **Audit Section(s):** Wave 42 — AI CapEx Depreciation, Perf/Watt Obsolescence & Fleet Refresh TCO
- **Verification Contract:** `python3 ai-capex-tco-depreciation-frontier/verify.py` (`PASS`)
- **Last Updated:** Wave 42 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Algo 1: `PowerEnvelope-Replacement-DP`** | `[PROMISING]` | Optimal 36-month jump (`H100 -> Rubin`) achieves **\$131.82/1B tok** (`4.914M` B-tokens), saving **41.93%** vs F1 and **43.16%** vs F2 | Exact Dinkelbach-Bellman (`<1e-9`) | Balances CapEx amortization against `4.25x` fixed-MW perf/Watt gain while avoiding premature intermediate retrofit costs |
| **Algo 2: `Cascaded-Tier-Migration-Scheduler`** | `[PROMISING]` | Cascading retired H100s to secondary tier cuts TCO further to **\$127.79/1B tok** (**-3.06%** vs Algo 1, **-43.70%** vs F1) | Exact Dinkelbach-Bellman | Recovers internal compute utility exceeding secondary-market resale haircut + relocation cost |
| **F1: `Naive-6Year-Accounting-Hold`** | `[NOT PROMISING]` | Produces only `1.893M` B-tokens (`2.60x` less than Algo 1), inflating TCO to **\$227.00/1B tok** (`+72.2%`) | Exact analytical | Accounting straight-line depreciation ignores fixed-MW power-envelope opportunity cost |
| **F2: `Immediate-12Month-Churn`** | `[NOT PROMISING]` | Five full-hall swaps inflate TCO to **\$231.91/1B tok** (`+75.9%` above Algo 1) | Exact analytical | Repeated day-1 resale haircuts (`28%`) + `\$18M` retrofits overwhelm incremental perf/Watt gains |

## Reusable Verified Primitives (For Other Problems)
- **`DinkelbachReplacementDP`**: Exact fractional-programming Bellman solver minimizing ratio $\mathrm{NetTCO}(\pi) / \mathrm{TotalTokens}(\pi)$ over multi-generation hardware lifecycles under a fixed MW power envelope. Lives in `ai-capex-tco-depreciation-frontier/simulator.py` (`solve_power_envelope_replacement_dp`) and `proofs.lean` (`replacement_dp_bellman_dominates_keep_and_churn`, `tco_per_billion_tokens_strict_improvement`).
- **`CascadedTierSalvageModel`**: Multi-tier hardware cascading valuation proving when secondary-tier redeployment strictly dominates direct secondary-market resale. Lives in `simulator.py` and `proofs.lean` (`cascade_dominates_direct_resale`, `net_capex_decreases_with_higher_resale`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** F1 — Holding H100 GPUs for their full 6-year (72-month) straight-line accounting life inside a fixed 10 MW liquid-cooled AI datacenter.
  - **`breaks_at`:** Age $> 36$ months once a $\ge 4\times$ tokens/MW successor (Rubin) is available (`six_year_hold_obsolescence_loss`, `concrete_h100_to_rubin_perf_per_mw_gain`): forfeits `2.60x` 6-year token output and inflates TCO to `\$227.00/1B tok`.
  - **`salvage`:** 6-year physical hardware lifetimes remain viable ONLY outside power-constrained flagship halls (i.e., after cascading to cheap air-cooled secondary tiers in Algo 2).
  - **`closeness`:** Only optimal if datacenter power/shell capacity is completely unconstrained and electricity is near-free.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** F2 — Replacing the entire 10 MW GPU fleet every 12 months to chase peak perf/Watt and fresh warranties.
  - **`breaks_at`:** Refresh cadence $\le 12$ months (`early_churn_amortization_penalty`): 5 full-hall swaps incur repeated `28%` day-1 resale haircuts + `\$18M` retrofit fees + `0.5`-month downtime each, driving TCO to `\$231.91/1B tok`.
  - **`salvage`:** Annual silicon tracking is useful only as a candidate action set inside `PowerEnvelope-Replacement-DP`, never as a forced annual refresh rule.
  - **`closeness`:** Only viable if resale haircuts dropped below `5%` and retrofit downtime/cost were near zero.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Incorporate stochastic token-price decay curves (e.g., $-40\%/\text{yr}$ API price deflation) into the Dinkelbach DP objective to optimize NPV alongside \$/1B-tokens.
- [ ] Compose with `multi-cloud-gpu-arbitrage-sched/` to model hybrid own-CapEx flagship halls + spot-cloud overflow during refresh retrofit windows.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 42 (AI CapEx TCO & Depreciation Frontier):** `[Empirical Note — Promising]` `PowerEnvelope-Replacement-DP` (exact Dinkelbach fractional-Bellman DP) discovers the optimal 36-month `H100 -> Rubin` refresh (`\$131.82/1B tok`, `-41.93%` vs 6-year accounting hold, `-43.16%` vs 12-month churn), and `Cascaded-Tier-Migration-Scheduler` lowers TCO further to `\$127.79/1B tok` (`-43.70%` vs F1), falsifying naive 6-year fixed-MW holds (`\$227.00/1B tok`, `2.60x` lower output) and 12-month churn (`\$231.91/1B tok`) (`ai-capex-tco-depreciation-frontier/`, 10 Lean 4.36.0 theorems).
