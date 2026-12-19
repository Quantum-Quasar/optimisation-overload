"""Cross-cloud spot/reserved GPU arbitrage & egress-aware placement MDP simulator.

Compares two novel algorithms against two falsified dead-end baselines:
  - Novel Algorithm 1: EgressAware-Hysteresis-MDP
      Finite-horizon Bellman optimal placement DP + online switching-cost hysteresis
      band over preemption-adjusted spot prices and asymmetric cross-cloud egress fees.
  - Novel Algorithm 2: ReservedBase-SpotBurst-Portfolio
      Newsvendor critical-fractile reserved base fleet pinning stateful workloads to
      zero-egress home cloud while offloading stateless burst demand to cheapest
      preemption-adjusted multi-cloud spot pools.
  - Falsified Dead End F1: Greedy-CheapestSpot-Chasing
      Zero-hysteresis instantaneous spot arbitrage on stateful nodes; cross-cloud
      egress and cold-start thrashing overwhelms spot discounts.
  - Falsified Dead End F2: Static-SingleCloud-ReservedPeak
      Peak-provisioned single-cloud reserved fleet; diurnal troughs burn >40% idle
      reserved GPU-hours, inflating $/1M-tokens.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class CloudSpec:
    name: str
    reserved_per_hr: float
    ondemand_per_hr: float
    base_spot_per_hr: float
    egress_per_gb: float
    preempt_rate_per_hr: float
    recover_hr: float = 0.08  # 4.8 min checkpoint reload & warmup

    @property
    def useful_fraction(self) -> float:
        return max(0.5, 1.0 - self.preempt_rate_per_hr * self.recover_hr)


CLOUDS: Tuple[CloudSpec, ...] = (
    CloudSpec("AWS-us-east", reserved_per_hr=2.65, ondemand_per_hr=4.10, base_spot_per_hr=1.55, egress_per_gb=0.09, preempt_rate_per_hr=0.025),
    CloudSpec("GCP-us-central", reserved_per_hr=2.55, ondemand_per_hr=3.95, base_spot_per_hr=1.48, egress_per_gb=0.08, preempt_rate_per_gb=0.020)
    if False
    else CloudSpec("GCP-us-central", reserved_per_hr=2.55, ondemand_per_hr=3.95, base_spot_per_hr=1.48, egress_per_gb=0.08, preempt_rate_per_hr=0.020),
    CloudSpec("NeoCloud-west", reserved_per_hr=2.35, ondemand_per_hr=3.40, base_spot_per_hr=1.32, egress_per_gb=0.05, preempt_rate_per_hr=0.035),
)


def generate_multi_cloud_trace(
    hours: int = 168,
    seed: int = 20261218,
) -> Tuple[List[List[float]], List[int]]:
    """Generate 7-day hourly spot price matrix [hours][n_clouds] and diurnal GPU demand."""
    rng = random.Random(seed)
    n_clouds = len(CLOUDS)
    prices: List[List[float]] = []
    cur = [c.base_spot_per_hr for c in CLOUDS]

    for t in range(hours):
        row: List[float] = []
        for idx, c in enumerate(CLOUDS):
            # Mean-reverting AR(1) spot volatility + periodic regional oscillations
            phase = math.sin(2.0 * math.pi * (t + 7 * idx) / 18.0) * 0.22
            noise = rng.gauss(0.0, 0.16)
            spike = 0.65 if rng.random() < 0.05 else 0.0
            nxt = 0.55 * cur[idx] + 0.45 * (c.base_spot_per_hr + phase) + noise + spike
            nxt = max(0.85, min(c.ondemand_per_hr * 0.92, nxt))
            cur[idx] = nxt
            row.append(nxt)
        prices.append(row)

    # Diurnal demand: peak ~64 GPUs, trough ~18 GPUs (3.5:1 peak-to-trough)
    demand: List[int] = []
    for t in range(hours):
        tod = t % 24
        diurnal = 0.5 * (1.0 - math.cos(2.0 * math.pi * (tod - 4) / 24.0))
        d = int(round(18 + 44 * (diurnal ** 1.3) + rng.uniform(-2.0, 2.0)))
        demand.append(max(16, min(64, d)))
    return prices, demand


def effective_spot_cost_per_useful_gpu_hr(price: float, cloud: CloudSpec) -> float:
    """Preemption-adjusted cost per useful GPU-hour."""
    return price / cloud.useful_fraction


def migration_cost_per_gpu(src_idx: int, dst_idx: int, state_gb: float, cold_start_hr: float = 0.04) -> float:
    """Cross-cloud migration cost per GPU: egress fee + cold-start downtime cost."""
    if src_idx == dst_idx:
        return 0.0
    egress = state_gb * CLOUDS[src_idx].egress_per_gb
    downtime = cold_start_hr * CLOUDS[dst_idx].ondemand_per_hr
    return egress + downtime


def solve_bellman_egress_mdp(
    prices: Sequence[Sequence[float]],
    demand: Sequence[int],
    state_gb: float = 45.0,
) -> Tuple[float, int, List[int]]:
    """Algo 1 (Exact Offline Bellman DP): Optimal cross-cloud placement minimizing compute + egress."""
    T = len(prices)
    C = len(CLOUDS)
    # dp[t][c] = min total cost from hour t..T-1 starting at cloud c
    dp = [[0.0] * C for _ in range(T + 1)]
    choice = [[0] * C for _ in range(T)]

    for t in range(T - 1, -1, -1):
        d = demand[t]
        for prev_c in range(C):
            best_val = math.inf
            best_c = prev_c
            for nxt_c in range(C):
                eff_p = effective_spot_cost_per_useful_gpu_hr(prices[t][nxt_c], CLOUDS[nxt_c])
                mig = migration_cost_per_gpu(prev_c, nxt_c, state_gb) * d
                val = d * eff_p + mig + dp[t + 1][nxt_c]
                if val < best_val:
                    best_val = val
                    best_c = nxt_c
            dp[t][prev_c] = best_val
            choice[t][prev_c] = best_c

    start_c = min(range(C), key=lambda c: dp[0][c])
    path: List[int] = []
    cur_c = start_c
    migrations = 0
    for t in range(T):
        nxt_c = choice[t][cur_c]
        if t > 0 and nxt_c != cur_c:
            migrations += 1
        path.append(nxt_c)
        cur_c = nxt_c
    return dp[0][start_c], migrations, path


def simulate_online_hysteresis_mdp(
    prices: Sequence[Sequence[float]],
    demand: Sequence[int],
    state_gb: float = 45.0,
    stay_horizon_hr: float = 5.0,
) -> Tuple[float, int, float]:
    """Algo 1 (Online Hysteresis Policy): Switch i->j iff (p_eff_i - p_eff_j)*H > C_mig(i->j)."""
    C = len(CLOUDS)
    cur_c = min(range(C), key=lambda c: effective_spot_cost_per_useful_gpu_hr(prices[0][c], CLOUDS[c]))
    total_cost = 0.0
    egress_cost = 0.0
    migrations = 0

    for t, row in enumerate(prices):
        d = demand[t]
        cur_eff = effective_spot_cost_per_useful_gpu_hr(row[cur_c], CLOUDS[cur_c])
        best_c = cur_c
        best_net_gain = 0.0
        for cand in range(C):
            if cand == cur_c:
                continue
            cand_eff = effective_spot_cost_per_useful_gpu_hr(row[cand], CLOUDS[cand])
            mig = migration_cost_per_gpu(cur_c, cand, state_gb)
            net_gain = (cur_eff - cand_eff) * stay_horizon_hr - mig
            if net_gain > best_net_gain:
                best_net_gain = net_gain
                best_c = cand
        if best_c != cur_c:
            mc = migration_cost_per_gpu(cur_c, best_c, state_gb) * d
            egress_cost += mc
            total_cost += mc
            migrations += 1
            cur_c = best_c
        total_cost += d * effective_spot_cost_per_useful_gpu_hr(row[cur_c], CLOUDS[cur_c])

    return total_cost, migrations, egress_cost


def simulate_reserved_base_spot_burst(
    prices: Sequence[Sequence[float]],
    demand: Sequence[int],
    stateless_payload_gb_per_gpu_hr: float = 0.05,
    spot_pool_cap_gpus: int = 24,
) -> Tuple[float, int, float]:
    """Algo 2: Newsvendor reserved base fleet + zero-state-egress multi-cloud spot burst.

    Stateful base GPUs stay pinned on the cheapest reserved home cloud (0 state egress);
    stateless burst GPUs up to `spot_pool_cap_gpus` offload to the cheapest preemption-
    adjusted multi-cloud spot pool, with any overflow above spot capacity served on-demand.
    """
    home_idx = min(range(len(CLOUDS)), key=lambda i: CLOUDS[i].reserved_per_hr)
    p_res = CLOUDS[home_idx].reserved_per_hr
    p_od = CLOUDS[home_idx].ondemand_per_hr
    min_spots = [
        min(effective_spot_cost_per_useful_gpu_hr(row[c], CLOUDS[c]) for c in range(len(CLOUDS)))
        for row in prices
    ]

    # Exact convex Newsvendor search for optimal reserved base R*
    best_cost = math.inf
    best_r = 0
    for r_base in range(0, max(demand) + 1):
        cost = 0.0
        for t, d in enumerate(demand):
            cost += r_base * p_res
            burst = max(0, d - r_base)
            if burst > 0:
                spot_used = min(burst, spot_pool_cap_gpus)
                od_overflow = max(0, burst - spot_pool_cap_gpus)
                payload_egress = stateless_payload_gb_per_gpu_hr * CLOUDS[home_idx].egress_per_gb
                cost += spot_used * (min_spots[t] + payload_egress) + od_overflow * p_od
        if cost < best_cost:
            best_cost = cost
            best_r = r_base

    idle_hrs = sum(max(0, best_r - d) for d in demand)
    idle_frac = idle_hrs / max(1, best_r * len(demand)) if best_r > 0 else 0.0
    return best_cost, best_r, idle_frac


def simulate_greedy_spot_chasing(
    prices: Sequence[Sequence[float]],
    demand: Sequence[int],
    state_gb: float = 45.0,
) -> Tuple[float, int, float]:
    """Falsified Dead End F1: Zero-hysteresis instantaneous cheapest-spot chasing."""
    C = len(CLOUDS)
    cur_c = min(range(C), key=lambda c: prices[0][c])
    total_cost = 0.0
    egress_cost = 0.0
    migrations = 0

    for t, row in enumerate(prices):
        d = demand[t]
        cheapest = min(range(C), key=lambda c: row[c])
        if cheapest != cur_c:
            mc = migration_cost_per_gpu(cur_c, cheapest, state_gb) * d
            egress_cost += mc
            total_cost += mc
            migrations += 1
            cur_c = cheapest
        total_cost += d * effective_spot_cost_per_useful_gpu_hr(row[cur_c], CLOUDS[cur_c])

    return total_cost, migrations, egress_cost


def simulate_static_peak_reserved(
    demand: Sequence[int],
    cloud_idx: int = 0,
) -> Tuple[float, int, float]:
    """Falsified Dead End F2: 100% peak-provisioned single-cloud reserved fleet."""
    peak_gpus = max(demand)
    p_res = CLOUDS[cloud_idx].reserved_per_hr
    total_gpu_hrs = peak_gpus * len(demand)
    used_gpu_hrs = sum(demand)
    idle_pct = 100.0 * (total_gpu_hrs - used_gpu_hrs) / total_gpu_hrs
    total_cost = total_gpu_hrs * p_res
    return total_cost, peak_gpus, idle_pct


@dataclass
class ArbitrageBenchmarkResult:
    total_million_tokens: float
    algo1_bellman_cost_per_mtok: float
    algo1_bellman_migrations: int
    algo1_online_cost_per_mtok: float
    algo1_online_migrations: int
    algo2_portfolio_cost_per_mtok: float
    algo2_optimal_reserved_gpus: int
    f1_greedy_cost_per_mtok: float
    f1_greedy_migrations: int
    f1_greedy_egress_share_pct: float
    f2_static_peak_cost_per_mtok: float
    f2_static_peak_idle_pct: float
    algo1_savings_vs_f1_pct: float
    algo2_savings_vs_f2_pct: float


def run_full_benchmark(seed: int = 20261218) -> ArbitrageBenchmarkResult:
    """Run 7-day multi-cloud arbitrage benchmark comparing Algo 1, Algo 2, F1, and F2."""
    prices, demand = generate_multi_cloud_trace(hours=168, seed=seed)
    mtok_per_gpu_hr = 12.0
    total_mtok = sum(demand) * mtok_per_gpu_hr

    b_cost, b_mig, _ = solve_bellman_egress_mdp(prices, demand, state_gb=45.0)
    o_cost, o_mig, _ = simulate_online_hysteresis_mdp(prices, demand, state_gb=45.0, stay_horizon_hr=5.0)
    p_cost, r_opt, _ = simulate_reserved_base_spot_burst(prices, demand)
    f1_cost, f1_mig, f1_egress = simulate_greedy_spot_chasing(prices, demand, state_gb=45.0)
    f2_cost, _, f2_idle = simulate_static_peak_reserved(demand, cloud_idx=0)

    b_cpm = b_cost / total_mtok
    o_cpm = o_cost / total_mtok
    p_cpm = p_cost / total_mtok
    f1_cpm = f1_cost / total_mtok
    f2_cpm = f2_cost / total_mtok

    return ArbitrageBenchmarkResult(
        total_million_tokens=total_mtok,
        algo1_bellman_cost_per_mtok=b_cpm,
        algo1_bellman_migrations=b_mig,
        algo1_online_cost_per_mtok=o_cpm,
        algo1_online_migrations=o_mig,
        algo2_portfolio_cost_per_mtok=p_cpm,
        algo2_optimal_reserved_gpus=r_opt,
        f1_greedy_cost_per_mtok=f1_cpm,
        f1_greedy_migrations=f1_mig,
        f1_greedy_egress_share_pct=100.0 * f1_egress / max(1e-9, f1_cost),
        f2_static_peak_cost_per_mtok=f2_cpm,
        f2_static_peak_idle_pct=f2_idle,
        algo1_savings_vs_f1_pct=100.0 * (1.0 - o_cpm / f1_cpm),
        algo2_savings_vs_f2_pct=100.0 * (1.0 - p_cpm / f2_cpm),
    )
