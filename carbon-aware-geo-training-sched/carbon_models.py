"""Multi-region diurnal carbon-intensity curves, cluster power, embodied carbon, and WAN migration models.

Models a 512x H100-SXM5 (64-node) LLM training cluster across 4 geo-regions:
  - US-West    (CAISO solar-heavy, UTC-8)
  - EU-North   (Nordics/DE wind+hydro, UTC+1)
  - APAC-East  (Tokyo/TW solar+thermal, UTC+9)
  - US-Central (ERCOT wind+solar, UTC-6)

All carbon figures are in kgCO2eq (power in kW, carbon intensity in gCO2eq/kWh,
so operational CO2 per hour = P_kw * CI_g_per_kwh / 1000.0 kgCO2eq/h).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

REGION_NAMES: Tuple[str, ...] = ("US-West", "EU-North", "APAC-East", "US-Central")


@dataclass(frozen=True)
class ClusterCarbonConfig:
    """512x H100-SXM5 cluster power, embodied carbon, and 70B checkpoint WAN parameters."""

    n_gpus: int = 512
    p_active_kw: float = 500.0        # 512 GPUs + hosts + PUE 1.15 -> 500 kW active DC power
    p_idle_kw: float = 75.0           # 15% idle keep-alive power when paused
    embodied_kg_per_h: float = 40.0   # 512-GPU amortized manufacturing CO2 (~1.4M kg / 35,040 h)
    ckpt_gb: float = 1000.0           # 70B FP32 AdamW + BF16 weights (~1.0 TB checkpoint)
    wan_bw_gb_s: float = 25.0         # Sustained 200 Gbps (25 GB/s) inter-region WAN
    # Synchronous full-checkpoint migration: WAN transfer energy + 6-min drain/reload downtime
    mig_sync_co2_kg: float = 45.0     # Blocking full-checkpoint WAN + drain/reload CO2 penalty
    mig_sync_downtime_h: float = 0.10 # 6 minutes lost compute per blocking migration
    # Async background pre-staging: incremental delta streamed while training continues
    mig_async_co2_kg: float = 12.0    # Incremental delta WAN + 15s cutover CO2 penalty
    mig_async_downtime_h: float = 0.004


def generate_geo_carbon_traces(
    horizon_h: int = 168,
    seed: int = 42,
) -> np.ndarray:
    """Generate deterministic hourly carbon-intensity traces (H x 4) in gCO2eq/kWh.

    Combines realistic time-zone-shifted diurnal solar curves, multi-day wind waves,
    and mild weather perturbations across the 4 geo-regions.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(horizon_h, dtype=np.float64)

    # US-West (UTC-8): deep midday solar trough (~95), steep evening duck-curve peak (~385)
    us_west = (
        235.0
        - 130.0 * np.sin(2.0 * np.pi * (t - 14.0) / 24.0)
        + 25.0 * np.sin(2.0 * np.pi * t / 72.0)
        + rng.normal(0.0, 10.0, size=horizon_h)
    )

    # EU-North (UTC+1, 9h phase shift): wind+hydro base with multi-day wind lull spikes
    eu_north = (
        185.0
        - 75.0 * np.sin(2.0 * np.pi * (t - 5.0) / 24.0)
        + 65.0 * np.cos(2.0 * np.pi * t / 60.0)
        + rng.normal(0.0, 12.0, size=horizon_h)
    )

    # APAC-East (UTC+9, 17h phase shift): solar midday dip anti-phase to US-West evening
    apac_east = (
        275.0
        - 115.0 * np.sin(2.0 * np.pi * (t - 22.0) / 24.0)
        + 30.0 * np.sin(2.0 * np.pi * (t + 12.0) / 84.0)
        + rng.normal(0.0, 10.0, size=horizon_h)
    )

    # US-Central (UTC-6): strong nighttime wind dips anti-correlated with solar
    us_central = (
        210.0
        + 105.0 * np.sin(2.0 * np.pi * (t - 12.0) / 24.0)
        - 45.0 * np.sin(2.0 * np.pi * t / 54.0)
        + rng.normal(0.0, 11.0, size=horizon_h)
    )

    traces = np.stack([us_west, eu_north, apac_east, us_central], axis=-1)
    return np.clip(traces, 35.0, 500.0)


def migration_breakeven_delta_ci(
    mig_co2_kg: float,
    p_active_kw: float,
    dwell_h: float,
) -> float:
    """Exact break-even carbon-intensity delta Delta_CI* (gCO2eq/kWh) for a migration.

    Switching regions is strictly carbon-positive iff:
        (p_active_kw / 1000) * dwell_h * (CI_old - CI_new) > mig_co2_kg
    =>  Delta_CI* = (1000 * mig_co2_kg) / (p_active_kw * dwell_h).
    """
    return (1000.0 * mig_co2_kg) / (p_active_kw * dwell_h)


def evaluate_schedule(
    actions: List[Tuple[str, int]],
    traces: np.ndarray,
    cfg: ClusterCarbonConfig,
    required_work_h: int,
    sync_migration: bool = False,
) -> Dict[str, float]:
    """Evaluate a schedule of hourly actions [('run'|'pause', region_idx), ...].

    Computes exact operational CO2, embodied CO2, migration CO2, total lifecycle CO2,
    migration count, pause hours, effective completed work, and deadline SLO status.
    """
    op_co2 = 0.0
    emb_co2 = 0.0
    mig_co2 = 0.0
    n_migrations = 0
    n_pauses = 0
    active_hours = 0.0

    mig_cost = cfg.mig_sync_co2_kg if sync_migration else cfg.mig_async_co2_kg
    mig_down = cfg.mig_sync_downtime_h if sync_migration else cfg.mig_async_downtime_h

    prev_region: int | None = None
    for t, (mode, region) in enumerate(actions):
        ci = float(traces[t, region])
        emb_co2 += cfg.embodied_kg_per_h

        if prev_region is not None and region != prev_region:
            n_migrations += 1
            mig_co2 += mig_cost
            if mode == "run":
                # Account for migration cutover downtime inside the hour
                active_hours += max(0.0, 1.0 - mig_down)
                op_co2 += (cfg.p_active_kw * (1.0 - mig_down) + cfg.p_idle_kw * mig_down) * ci / 1000.0
            else:
                n_pauses += 1
                op_co2 += cfg.p_idle_kw * ci / 1000.0
        else:
            if mode == "run":
                active_hours += 1.0
                op_co2 += cfg.p_active_kw * ci / 1000.0
            else:
                n_pauses += 1
                op_co2 += cfg.p_idle_kw * ci / 1000.0

        prev_region = region

    total_co2 = op_co2 + emb_co2 + mig_co2
    # Effective carbon per completed active training hour
    co2_per_active_h = total_co2 / max(active_hours, 1e-9)
    deadline_met = 1.0 if active_hours + 1e-6 >= float(required_work_h) else 0.0

    return {
        "op_co2_kg": op_co2,
        "emb_co2_kg": emb_co2,
        "mig_co2_kg": mig_co2,
        "total_co2_kg": total_co2,
        "co2_per_active_h_kg": co2_per_active_h,
        "n_migrations": float(n_migrations),
        "n_pauses": float(n_pauses),
        "active_hours": active_hours,
        "deadline_met": deadline_met,
    }
