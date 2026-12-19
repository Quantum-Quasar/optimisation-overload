# Formal Proofs: Hardware Lifecycle TCO & Depreciation Frontier (`ai-capex-tco-depreciation-frontier/`)

All 10 core theorems are machine-checked in pure Lean 4.36.0 (`Init` only, 0 `sorry`, 0 custom axioms) in `proofs.lean`.

## 1. Fixed-MW Power-Envelope Throughput Density Multiplier
In a power-constrained AI datacenter with fixed IT power envelope $P_{\mathrm{DC}}$, the number of deployed GPUs is $N_g = \lfloor P_{\mathrm{DC}} / w_g \rfloor$, so hall throughput scales directly with perf/Watt $r_g / w_g$ (`fixed_mw_throughput_density_multiplier`). Comparing H100 ($1000\text{ W}, 1000\text{ tok/s}$) to Rubin ($1600\text{ W}, 6800\text{ tok/s}$) yields an exact **4.25x** tokens/MW jump (`concrete_h100_to_rubin_perf_per_mw_gain`: $6800 \cdot 1000 > 4 \cdot 1000 \cdot 1600$).

## 2. Exact Dinkelbach Fractional-Bellman Optimality
Minimizing lifecycle TCO per billion tokens $\min_{\pi} \frac{\mathrm{NetTCO}(\pi)}{Q(\pi)}$ is a fractional dynamic program. By Dinkelbach's theorem, $\lambda^* = \min_{\pi} \mathrm{NetTCO}(\pi)/Q(\pi)$ iff
$$F(\lambda^*) = \min_{\pi} \left[\mathrm{NetTCO}(\pi) - \lambda^* Q(\pi)\right] = 0.$$
Each parametric subproblem decomposes into an exact backward Bellman DP over `(epoch e, generation g, age a)` where every step dominates both pure-keep (F1) and pure-churn (F2) (`replacement_dp_bellman_dominates_keep_and_churn`), converging in $< 15$ iterations to the exact global optimum (`refresh at month 36: H100 -> Rubin`, `\$131.82/1B tok`).

## 3. Cascaded Secondary-Tier Salvage Dominance
When retiring 24–36 month flagship GPUs from a high-cost liquid-cooled hall, moving them to a lower-cost secondary inference tier yields internal compute utility $V_{\mathrm{sec}} > V_{\mathrm{resale}} + C_{\mathrm{move}}$ (`cascade_dominates_direct_resale`), strictly reducing net lifecycle CapEx (`net_capex_decreases_with_higher_resale`) and lowering fleet TCO to `\$127.79/1B tok` (`-3.06%` below single-tier resale).

## 4. Falsification of Dead Ends
- **F1 (`Naive-6Year-Accounting-Hold`)**: Holding H100s for 72 months ignores fixed-MW opportunity cost (`six_year_hold_obsolescence_loss`), producing only `1.893M` billion tokens (vs `4.914M` billion tokens under Algo 1) and inflating TCO to `\$227.00/1B tok` (`+72.2%` above Algo 1).
- **F2 (`Immediate-12Month-Churn`)**: Replacing the fleet every 12 months amortizes day-1 resale haircuts and `\$18M` retrofit costs over $T_1 = 12 < T_2 = 36$ months (`early_churn_amortization_penalty`), inflating TCO to `\$231.91/1B tok` (`+75.9%` above Algo 1).
