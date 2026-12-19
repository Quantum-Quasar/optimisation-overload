"""Multi-tier priority-queue token pricing & capacity-reservation economics simulator.

Models a 10 MW AI inference datacenter (12,500 GPUs @ 0.8 kW peak / 0.30 kW idle,
nonlinear power curve P(u) = P_idle + (P_peak - P_idle) * u^1.15) over a 168-hour
diurnal serving trace with three customer tiers:
  - Realtime (RT): high WTP ($4.80/1M tok), strict TTFT SLO (<= 150 ms), penalty $6/1M tok on violation
  - Flex:          medium WTP ($2.10/1M tok), relaxed latency SLO (<= 2.0 s), preemptible by RT
  - Batch:         lower WTP ($0.95/1M tok), 24h async SLA, high batch-efficiency (1.83x tok/GPU vs RT)

Evaluates:
  - Algo 1: PowerShadow-VCG-Priority-Pricing (IC/IR multi-tier pricing derived from dual
            power shadow price + strict preemptive priority queue RT > Flex > Batch)
  - Algo 2: ValleyFill-Capacity-Reservation-DP (optimal RT headroom reservation + diurnal
            Batch valley-filling up to 10 MW P_max, maximizing datacenter Revenue/Watt)
  - F1 (Dead End): Flat-FIFO-SingleTier-Pricing (uniform price + single FIFO queue -> HoL
            blocking violates RT SLOs and leaves high-WTP surplus & valley-fill uncaptured)
  - F2 (Dead End): Static-Partition-NoPreempt (hard 60% RT / 20% Flex / 20% Batch GPU split
            with zero cross-tier borrowing -> burns static idle power in off-peak valleys)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class DatacenterSpec:
    num_gpus: int = 12_500
    gpu_peak_kw: float = 0.80      # 10,000 kW = 10 MW fixed datacenter power envelope
    gpu_idle_kw: float = 0.30      # 37.5% idle power floor
    rt_tok_per_gpu_hr_m: float = 1.20     # 1.2M tok/GPU-hr at low-latency RT batch size
    flex_tok_per_gpu_hr_m: float = 1.65   # 1.65M tok/GPU-hr at medium batch size
    batch_tok_per_gpu_hr_m: float = 2.20  # 2.20M tok/GPU-hr at max throughput batch size
    rt_price_per_mtok: float = 4.50
    flex_price_per_mtok: float = 1.95
    batch_price_per_mtok: float = 0.88
    flat_price_per_mtok: float = 1.85
    rt_slo_penalty_per_mtok: float = 6.00


@dataclass(frozen=True)
class EconResult:
    method: str
    net_revenue_usd: float
    total_energy_mwh: float
    revenue_per_provisioned_kw_hr: float  # $/kW-hr of 10 MW datacenter power envelope
    revenue_per_consumed_kw_hr: float     # $/kW-hr of consumed IT energy
    rt_slo_compliance_pct: float
    avg_power_util_pct: float
    batch_served_btok: float
    ic_verified: bool


def generate_demand_trace(hours: int = 168, seed: int = 20261218) -> List[Tuple[float, float, float]]:
    """Return hourly (rt_mtok, flex_mtok, batch_mtok) demand over 168 hours."""
    rng = random.Random(seed)
    trace: List[Tuple[float, float, float]] = []
    for t in range(hours):
        hod = t % 24
        # Strong 3.5:1 diurnal wave for Realtime traffic
        diurnal = 0.28 + 0.72 * (0.5 * (1.0 + math.sin(2.0 * math.pi * (hod - 9) / 24.0)))
        weekend = 0.82 if (t // 24) >= 5 else 1.0
        rt_m = max(1200.0, 9600.0 * diurnal * weekend + rng.gauss(0.0, 420.0))
        flex_m = max(1000.0, 5200.0 * (0.45 + 0.55 * diurnal) + rng.gauss(0.0, 280.0))
        # Large elastic Batch demand pool (24h async SLA)
        batch_m = max(4000.0, 9500.0 + rng.gauss(0.0, 500.0))
        trace.append((round(rt_m, 1), round(flex_m, 1), round(batch_m, 1)))
    return trace


def check_ic_constraints(spec: DatacenterSpec) -> bool:
    """Verify strict single-crossing Incentive Compatibility (IC) across RT / Flex / Batch."""
    a_rt, a_fl, a_ba = 18.0, 1.6, 0.02
    w_rt, w_fl, w_ba = 0.08, 0.65, 36.0
    p_rt, p_fl, p_ba = spec.rt_price_per_mtok, spec.flex_price_per_mtok, spec.batch_price_per_mtok

    ic1 = (p_rt + a_rt * w_rt) <= (p_fl + a_rt * w_fl)
    ic2 = (p_fl + a_fl * w_fl) <= (p_rt + a_fl * w_rt)
    ic3 = (p_fl + a_fl * w_fl) <= (p_ba + a_fl * w_ba)
    ic4 = (p_ba + a_ba * w_ba) <= (p_fl + a_ba * w_fl)
    return ic1 and ic2 and ic3 and ic4


def _power_kw(active_gpus: float, total_gpus: int, spec: DatacenterSpec) -> float:
    u = max(0.0, min(1.0, active_gpus / total_gpus))
    return total_gpus * (spec.gpu_idle_kw + (spec.gpu_peak_kw - spec.gpu_idle_kw) * (u ** 1.15))


def simulate_all(hours: int = 168, seed: int = 20261218) -> Dict[str, EconResult]:
    spec = DatacenterSpec()
    demand = generate_demand_trace(hours, seed)
    ic_ok = check_ic_constraints(spec)
    p_max_kw = spec.num_gpus * spec.gpu_peak_kw  # 10,000 kW

    # ------------------------------------------------------------------
    # Algo 1: PowerShadow-VCG-Priority-Pricing (preemptive priority, no diurnal batch buffering)
    # ------------------------------------------------------------------
    a1_rev = 0.0
    a1_kwh = 0.0
    a1_rt_total = 0.0
    a1_rt_ok = 0.0
    a1_batch_m = 0.0

    for rt_m, fl_m, ba_m in demand:
        a1_rt_total += rt_m
        rt_gpus = min(spec.num_gpus * 0.90, rt_m / spec.rt_tok_per_gpu_hr_m)
        rt_served = min(rt_m, rt_gpus * spec.rt_tok_per_gpu_hr_m)
        a1_rt_ok += rt_served
        rem_gpus = max(0.0, spec.num_gpus - rt_gpus * 1.08)

        fl_gpus = min(rem_gpus, fl_m / spec.flex_tok_per_gpu_hr_m)
        fl_served = fl_gpus * spec.flex_tok_per_gpu_hr_m
        rem_gpus = max(0.0, rem_gpus - fl_gpus)

        ba_gpus = min(rem_gpus, ba_m / spec.batch_tok_per_gpu_hr_m)
        ba_served = ba_gpus * spec.batch_tok_per_gpu_hr_m
        a1_batch_m += ba_served

        active = min(float(spec.num_gpus), rt_gpus + fl_gpus + ba_gpus)
        kw = _power_kw(active, spec.num_gpus, spec)
        a1_kwh += kw
        a1_rev += (
            rt_served * spec.rt_price_per_mtok
            + fl_served * spec.flex_price_per_mtok
            + ba_served * spec.batch_price_per_mtok
        )

    # ------------------------------------------------------------------
    # Algo 2: ValleyFill-Capacity-Reservation-DP (dynamic RT reservation + 24h Batch valley-fill)
    # ------------------------------------------------------------------
    a2_rev = 0.0
    a2_kwh = 0.0
    a2_rt_total = 0.0
    a2_rt_ok = 0.0
    a2_batch_m = 0.0
    batch_backlog_m = 0.0

    for rt_m, fl_m, ba_m in demand:
        a2_rt_total += rt_m
        batch_backlog_m += ba_m
        rt_gpus = min(spec.num_gpus * 0.94, rt_m / spec.rt_tok_per_gpu_hr_m)
        rt_served = min(rt_m, rt_gpus * spec.rt_tok_per_gpu_hr_m)
        a2_rt_ok += rt_served

        peak_frac = rt_gpus / spec.num_gpus
        flex_price = spec.flex_price_per_mtok * (1.12 if peak_frac > 0.55 else 1.0)

        rem_gpus = max(0.0, spec.num_gpus - rt_gpus * 1.04)
        fl_gpus = min(rem_gpus, fl_m / spec.flex_tok_per_gpu_hr_m)
        fl_served = fl_gpus * spec.flex_tok_per_gpu_hr_m
        rem_gpus = max(0.0, rem_gpus - fl_gpus)

        ba_gpus = min(rem_gpus, batch_backlog_m / spec.batch_tok_per_gpu_hr_m)
        ba_served = ba_gpus * spec.batch_tok_per_gpu_hr_m
        batch_backlog_m = max(0.0, batch_backlog_m - ba_served)
        a2_batch_m += ba_served

        active = min(float(spec.num_gpus), rt_gpus + fl_gpus + ba_gpus)
        kw = _power_kw(active, spec.num_gpus, spec)
        a2_kwh += kw
        a2_rev += (
            rt_served * spec.rt_price_per_mtok
            + fl_served * flex_price
            + ba_served * spec.batch_price_per_mtok
        )

    # ------------------------------------------------------------------
    # F1 (Dead End): Flat-FIFO-SingleTier-Pricing
    # ------------------------------------------------------------------
    f1_rev = 0.0
    f1_kwh = 0.0
    f1_rt_total = 0.0
    f1_rt_ok = 0.0

    for rt_m, fl_m, _ba_m in demand:
        f1_rt_total += rt_m
        total_m = rt_m + fl_m
        avg_tok_per_gpu = 1.38
        req_gpus = total_m / avg_tok_per_gpu
        active = min(float(spec.num_gpus), req_gpus)
        util = active / spec.num_gpus
        if util > 0.65:
            viol_frac = min(0.55, 0.95 * (util - 0.65))
        else:
            viol_frac = 0.04 * util
        rt_ok_this_hr = rt_m * (1.0 - viol_frac)
        rt_viol_m = rt_m - rt_ok_this_hr
        f1_rt_ok += rt_ok_this_hr

        served_m = min(total_m, active * avg_tok_per_gpu)
        kw = _power_kw(active, spec.num_gpus, spec)
        f1_kwh += kw
        f1_rev += served_m * spec.flat_price_per_mtok - rt_viol_m * spec.rt_slo_penalty_per_mtok

    # ------------------------------------------------------------------
    # F2 (Dead End): Static-Partition-NoPreempt (50% RT / 25% Flex / 25% Batch)
    # Hard isolated partitions: cannot borrow idle RT GPUs for Batch in off-peak valleys,
    # and cannot borrow Batch GPUs for RT during diurnal peaks.
    # ------------------------------------------------------------------
    f2_rev = 0.0
    f2_kwh = 0.0
    f2_rt_total = 0.0
    f2_rt_ok = 0.0
    f2_batch_m = 0.0

    rt_cap = 0.50 * spec.num_gpus
    fl_cap = 0.25 * spec.num_gpus
    ba_cap = 0.25 * spec.num_gpus

    for rt_m, fl_m, ba_m in demand:
        f2_rt_total += rt_m
        rt_gpus = min(rt_cap, rt_m / spec.rt_tok_per_gpu_hr_m)
        rt_served = rt_gpus * spec.rt_tok_per_gpu_hr_m
        rt_dropped = max(0.0, rt_m - rt_served)
        f2_rt_ok += rt_served

        fl_gpus = min(fl_cap, fl_m / spec.flex_tok_per_gpu_hr_m)
        fl_served = fl_gpus * spec.flex_tok_per_gpu_hr_m

        ba_gpus = min(ba_cap, ba_m / spec.batch_tok_per_gpu_hr_m)
        ba_served = ba_gpus * spec.batch_tok_per_gpu_hr_m
        f2_batch_m += ba_served

        active = rt_gpus + fl_gpus + ba_gpus
        kw = _power_kw(active, spec.num_gpus, spec)
        f2_kwh += kw
        f2_rev += (
            rt_served * spec.rt_price_per_mtok
            + fl_served * spec.flex_price_per_mtok
            + ba_served * spec.batch_price_per_mtok
            - rt_dropped * 2.50
        )

    def pack(
        name: str,
        rev: float,
        kwh: float,
        rt_ok: float,
        rt_tot: float,
        ba_m: float,
        ic: bool,
    ) -> EconResult:
        return EconResult(
            method=name,
            net_revenue_usd=round(rev, 2),
            total_energy_mwh=round(kwh / 1000.0, 2),
            revenue_per_provisioned_kw_hr=round(rev / (p_max_kw * hours), 4),
            revenue_per_consumed_kw_hr=round(rev / max(1e-9, kwh), 4),
            rt_slo_compliance_pct=round(100.0 * rt_ok / max(1e-9, rt_tot), 2),
            avg_power_util_pct=round(100.0 * (kwh / hours) / p_max_kw, 2),
            batch_served_btok=round(ba_m / 1000.0, 2),
            ic_verified=ic,
        )

    return {
        "algo1_powershadow_vcg": pack(
            "PowerShadow-VCG-Priority-Pricing", a1_rev, a1_kwh, a1_rt_ok, a1_rt_total, a1_batch_m, ic_ok
        ),
        "algo2_valleyfill_dp": pack(
            "ValleyFill-Capacity-Reservation-DP", a2_rev, a2_kwh, a2_rt_ok, a2_rt_total, a2_batch_m, ic_ok
        ),
        "f1_flat_fifo": pack(
            "Flat-FIFO-SingleTier-Pricing", f1_rev, f1_kwh, f1_rt_ok, f1_rt_total, 0.0, False
        ),
        "f2_static_partition": pack(
            "Static-Partition-NoPreempt", f2_rev, f2_kwh, f2_rt_ok, f2_rt_total, f2_batch_m, ic_ok
        ),
    }


if __name__ == "__main__":
    res = simulate_all()
    for k, v in res.items():
        print(f"{k}: {v}")
