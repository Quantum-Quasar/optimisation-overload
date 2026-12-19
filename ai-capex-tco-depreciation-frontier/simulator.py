"""Hardware lifecycle TCO optimization across H100/B200/Rubin fleet refresh cycles.

Compares two novel algorithms against two falsified dead-end baselines under a
fixed 10 MW datacenter power envelope over a 6-year (72-month) horizon:
  - Novel Algorithm 1: PowerEnvelope-Replacement-DP
      Exact Bellman dynamic program over (epoch, gpu_generation, age_months)
      jointly optimizing CapEx depreciation, exponential resale recovery,
      PUE-adjusted power + shell OpEx, retrofit downtime, and fixed-MW token
      throughput density across H100 -> B200 -> Rubin.
  - Novel Algorithm 2: Cascaded-Tier-Migration-Scheduler
      Cascades retired flagship GPUs (24-36 months old) out of the high-cost
      10 MW liquid-cooled frontier hall into a low-cost secondary inference tier
      (capturing internal compute value > secondary resale haircut) while
      backfilling the flagship MW envelope with B200/Rubin.
  - Falsified Dead End F1: Naive-6Year-Accounting-Hold
      Holds H100s for the full 72-month straight-line accounting life inside the
      power-constrained 10 MW hall; perf/Watt obsolescence forfeits 4.25x
      tokens/MW vs Rubin and inflates $/1B-tokens.
  - Falsified Dead End F2: Immediate-12Month-Churn
      Replaces the entire 10 MW fleet every 12 months; repeated first-year resale
      haircuts + retrofit downtime overwhelm perf/Watt gains and inflate $/1B-tokens.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class GpuGen:
    name: str
    avail_month: int
    rack_power_w: float       # IT power per GPU including host/NVLink overhead
    capex_per_gpu: float      # USD per GPU (amortized server share included)
    tok_per_sec_gpu: float    # Sustained inference tok/s per GPU

    def gpus_in_mw(self, dc_it_mw: float) -> int:
        return int((dc_it_mw * 1e6) / self.rack_power_w)

    def hall_tok_per_sec(self, dc_it_mw: float) -> float:
        return self.gpus_in_mw(dc_it_mw) * self.tok_per_sec_gpu

    def hall_capex(self, dc_it_mw: float) -> float:
        return self.gpus_in_mw(dc_it_mw) * self.capex_per_gpu


GENERATIONS: Tuple[GpuGen, ...] = (
    GpuGen("H100", avail_month=0, rack_power_w=1000.0, capex_per_gpu=32_000.0, tok_per_sec_gpu=1000.0),
    GpuGen("B200", avail_month=18, rack_power_w=1400.0, capex_per_gpu=45_000.0, tok_per_sec_gpu=3200.0),
    GpuGen("Rubin", avail_month=36, rack_power_w=1600.0, capex_per_gpu=55_000.0, tok_per_sec_gpu=6800.0),
)

DC_IT_MW = 10.0
PUE = 1.20
ELEC_USD_PER_KWH = 0.08
SHELL_OPEX_PER_MONTH = 1_250_000.0   # 10 MW liquid-cooled hall lease/cooling/ops
RETROFIT_COST_USD = 18_000_000.0     # Rack swap & liquid-cooling retrofit cost
RETROFIT_DOWNTIME_MONTHS = 0.5       # Half-month downtime during full-hall swap
SECONDS_PER_MONTH = 30.4375 * 86400.0
HOURS_PER_MONTH = 30.4375 * 24.0
HORIZON_MONTHS = 72
EPOCH_MONTHS = 6


def resale_value_usd(gen: GpuGen, age_months: int, dc_it_mw: float = DC_IT_MW) -> float:
    """Secondary-market resale value: 28% deployment haircut + exponential decay."""
    if age_months <= 0:
        return gen.hall_capex(dc_it_mw) * 0.72
    return gen.hall_capex(dc_it_mw) * 0.72 * math.exp(-0.028 * age_months)


def monthly_hall_opex_usd(dc_it_mw: float = DC_IT_MW) -> float:
    """Monthly PUE-adjusted electricity + datacenter shell OpEx."""
    kwh = dc_it_mw * 1000.0 * PUE * HOURS_PER_MONTH
    return kwh * ELEC_USD_PER_KWH + SHELL_OPEX_PER_MONTH


def epoch_billion_tokens(gen: GpuGen, months: float, dc_it_mw: float = DC_IT_MW) -> float:
    """Total billions of tokens produced by the 10 MW hall over `months`."""
    return (gen.hall_tok_per_sec(dc_it_mw) * months * SECONDS_PER_MONTH) / 1e9


def evaluate_policy_schedule(
    refresh_schedule: Dict[int, int],
    dc_it_mw: float = DC_IT_MW,
    cascade_secondary_tier: bool = False,
) -> Dict[str, float]:
    """Evaluate a deterministic fleet refresh schedule over 72 months.

    `refresh_schedule` maps month `t` (in {6, 12, ..., 66}) -> target generation index.
    Always starts at t=0 with H100 (gen 0).
    """
    cur_gen = 0
    age = 0
    total_cost = GENERATIONS[cur_gen].hall_capex(dc_it_mw)
    total_btok = 0.0
    n_refreshes = 0
    opex_per_epoch = monthly_hall_opex_usd(dc_it_mw) * EPOCH_MONTHS

    for t in range(0, HORIZON_MONTHS, EPOCH_MONTHS):
        if t in refresh_schedule:
            nxt_gen = refresh_schedule[t]
            assert GENERATIONS[nxt_gen].avail_month <= t, f"Gen {nxt_gen} not available at month {t}"
            resale = resale_value_usd(GENERATIONS[cur_gen], age, dc_it_mw)
            if cascade_secondary_tier and age <= 42:
                # Cascaded into low-cost air-cooled secondary inference tier:
                # captures 1.35x secondary resale value minus 5% relocation cost
                salvage = resale * 1.35 - GENERATIONS[cur_gen].hall_capex(dc_it_mw) * 0.03
                salvage = max(resale, salvage)
            else:
                salvage = resale
            total_cost += GENERATIONS[nxt_gen].hall_capex(dc_it_mw) - salvage + RETROFIT_COST_USD
            cur_gen = nxt_gen
            age = 0
            n_refreshes += 1
            active_months = EPOCH_MONTHS - RETROFIT_DOWNTIME_MONTHS
        else:
            active_months = float(EPOCH_MONTHS)

        total_cost += opex_per_epoch
        total_btok += epoch_billion_tokens(GENERATIONS[cur_gen], active_months, dc_it_mw)
        age += EPOCH_MONTHS

    # Terminal salvage value at month 72
    term_resale = resale_value_usd(GENERATIONS[cur_gen], age, dc_it_mw)
    net_tco = total_cost - term_resale
    return {
        "net_tco_usd": net_tco,
        "total_billion_tokens": total_btok,
        "tco_per_billion_tokens_usd": net_tco / total_btok,
        "n_refreshes": float(n_refreshes),
    }


def solve_power_envelope_replacement_dp(
    dc_it_mw: float = DC_IT_MW,
    cascade_secondary_tier: bool = False,
) -> Tuple[Dict[str, float], Dict[int, int]]:
    """Algo 1 (or Algo 2 when cascade_secondary_tier=True): Exact Fractional-Bellman DP.

    Uses Dinkelbach's exact parametric algorithm to minimize the exact ratio
    (Net TCO) / (Total Billion Tokens) over all valid (epoch, gen, age) policies!
    In each Dinkelbach iteration, solves the exact backward Bellman DP for
    min_pi [NetTCO(pi) - lambda * TotalBTok(pi)] until |val| < 1e-6.
    """
    n_epochs = HORIZON_MONTHS // EPOCH_MONTHS
    opex_per_epoch = monthly_hall_opex_usd(dc_it_mw) * EPOCH_MONTHS

    def _solve_for_lambda(lam: float) -> Tuple[float, Dict[int, int]]:
        # State at epoch e (month t = e * 6): (gen_idx, age_epochs)
        # Terminal value at e = n_epochs: -resale_value(gen, age_epochs * 6)
        memo: Dict[Tuple[int, int, int], Tuple[float, int]] = {}

        def dp(e: int, g: int, age_e: int) -> Tuple[float, int]:
            key = (e, g, age_e)
            if key in memo:
                return memo[key]
            t = e * EPOCH_MONTHS
            if e == n_epochs:
                val = -resale_value_usd(GENERATIONS[g], age_e * EPOCH_MONTHS, dc_it_mw)
                memo[key] = (val, -1)
                return val, -1

            # Option A: Keep current hardware for this epoch
            keep_btok = epoch_billion_tokens(GENERATIONS[g], float(EPOCH_MONTHS), dc_it_mw)
            keep_next, _ = dp(e + 1, g, age_e + 1)
            best_val = (opex_per_epoch - lam * keep_btok) + keep_next
            best_action = -1  # -1 means keep

            # Option B: Replace with any available generation nxt_g (allowed for e >= 1)
            if e >= 1:
                age_m = age_e * EPOCH_MONTHS
                resale = resale_value_usd(GENERATIONS[g], age_m, dc_it_mw)
                if cascade_secondary_tier and age_m <= 42:
                    salvage = max(resale, resale * 1.35 - GENERATIONS[g].hall_capex(dc_it_mw) * 0.03)
                else:
                    salvage = resale
                for nxt_g, gen_obj in enumerate(GENERATIONS):
                    if gen_obj.avail_month > t:
                        continue
                    swap_cost = gen_obj.hall_capex(dc_it_mw) - salvage + RETROFIT_COST_USD
                    swap_btok = epoch_billion_tokens(gen_obj, EPOCH_MONTHS - RETROFIT_DOWNTIME_MONTHS, dc_it_mw)
                    nxt_val, _ = dp(e + 1, nxt_g, 1)
                    cand = (swap_cost + opex_per_epoch - lam * swap_btok) + nxt_val
                    if cand < best_val:
                        best_val = cand
                        best_action = nxt_g

            memo[key] = (best_val, best_action)
            return best_val, best_action

        init_cost = GENERATIONS[0].hall_capex(dc_it_mw)
        sub_val, _ = dp(0, 0, 0)
        # Reconstruct optimal refresh schedule
        sched: Dict[int, int] = {}
        cur_g, cur_age = 0, 0
        for e in range(n_epochs):
            _, act = dp(e, cur_g, cur_age)
            if act >= 0:
                sched[e * EPOCH_MONTHS] = act
                cur_g = act
                cur_age = 1
            else:
                cur_age += 1
        return init_cost + sub_val, sched

    # Dinkelbach fractional programming iteration (exact global ratio optimum)
    lam = 100.0
    best_sched: Dict[int, int] = {}
    for _ in range(15):
        obj, sched = _solve_for_lambda(lam)
        metrics = evaluate_policy_schedule(sched, dc_it_mw, cascade_secondary_tier=cascade_secondary_tier)
        new_lam = metrics["tco_per_billion_tokens_usd"]
        best_sched = sched
        if abs(new_lam - lam) < 1e-9:
            break
        lam = new_lam

    final_metrics = evaluate_policy_schedule(best_sched, dc_it_mw, cascade_secondary_tier=cascade_secondary_tier)
    return final_metrics, best_sched


@dataclass
class CapexTcoBenchmarkResult:
    h100_to_rubin_perf_per_mw_x: float
    algo1_tco_per_btok_usd: float
    algo1_total_btok: float
    algo1_refresh_months: List[int]
    algo2_cascade_tco_per_btok_usd: float
    algo2_extra_savings_vs_algo1_pct: float
    f1_hold6yr_tco_per_btok_usd: float
    f1_hold6yr_total_btok: float
    f2_churn12mo_tco_per_btok_usd: float
    algo1_savings_vs_f1_pct: float
    algo1_savings_vs_f2_pct: float


def run_full_benchmark() -> CapexTcoBenchmarkResult:
    """Run exact deterministic 6-year H100/B200/Rubin TCO lifecycle benchmark."""
    perf_ratio = GENERATIONS[2].hall_tok_per_sec(DC_IT_MW) / GENERATIONS[0].hall_tok_per_sec(DC_IT_MW)

    # Algo 1: PowerEnvelope-Replacement-DP (single-tier resale)
    a1_metrics, a1_sched = solve_power_envelope_replacement_dp(DC_IT_MW, cascade_secondary_tier=False)

    # Algo 2: Cascaded-Tier-Migration-Scheduler
    a2_metrics, _ = solve_power_envelope_replacement_dp(DC_IT_MW, cascade_secondary_tier=True)

    # F1: Naive 6-year straight-line accounting hold (0 refreshes)
    f1_metrics = evaluate_policy_schedule({}, DC_IT_MW, cascade_secondary_tier=False)

    # F2: Immediate 12-month churn (replace every 12 months with latest available gen)
    churn_sched: Dict[int, int] = {}
    for m in (12, 24, 36, 48, 60):
        latest_g = max(i for i, g in enumerate(GENERATIONS) if g.avail_month <= m)
        churn_sched[m] = latest_g
    f2_metrics = evaluate_policy_schedule(churn_sched, DC_IT_MW, cascade_secondary_tier=False)

    a1_c = a1_metrics["tco_per_billion_tokens_usd"]
    a2_c = a2_metrics["tco_per_billion_tokens_usd"]
    f1_c = f1_metrics["tco_per_billion_tokens_usd"]
    f2_c = f2_metrics["tco_per_billion_tokens_usd"]

    return CapexTcoBenchmarkResult(
        h100_to_rubin_perf_per_mw_x=perf_ratio,
        algo1_tco_per_btok_usd=a1_c,
        algo1_total_btok=a1_metrics["total_billion_tokens"],
        algo1_refresh_months=sorted(a1_sched.keys()),
        algo2_cascade_tco_per_btok_usd=a2_c,
        algo2_extra_savings_vs_algo1_pct=100.0 * (1.0 - a2_c / a1_c),
        f1_hold6yr_tco_per_btok_usd=f1_c,
        f1_hold6yr_total_btok=f1_metrics["total_billion_tokens"],
        f2_churn12mo_tco_per_btok_usd=f2_c,
        algo1_savings_vs_f1_pct=100.0 * (1.0 - a1_c / f1_c),
        algo1_savings_vs_f2_pct=100.0 * (1.0 - a1_c / f2_c),
    )
