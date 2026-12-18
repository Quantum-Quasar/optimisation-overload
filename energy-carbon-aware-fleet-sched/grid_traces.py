"""Deterministic 6-region grid carbon-intensity, spot electricity price, and geo-inference trace generator.

Models 6 global hyperscale datacenter regions over 24h (96 slots) and 7d (672 slots)
at 15-minute granularity (dt = 0.25 h):
  - no-west   : Nordics (hydro/wind, low CI, moderate capacity, moderate-high RTT to US/APAC)
  - us-west   : California CAISO (strong solar duck curve, negative/low midday spot price)
  - us-east   : Virginia PJM (gas/nuclear/coal, low RTT to US-East, afternoon peaks)
  - eu-central: Germany DE (wind fronts + solar midday + gas evening Dunkelflaute)
  - us-south  : Texas ERCOT (night wind + midday solar vs late-afternoon price spikes)
  - ap-east   : Tokyo/East Asia (high LNG/coal baseline, UTC+9 solar dip)

All randomness is deterministically seeded for exact reproducibility across machines.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class RegionSpec:
    name: str
    label: str
    utc_offset_h: float
    pue: float
    base_ci_g_per_kwh: float
    diurnal_ci_amp: float
    solar_dip_amp: float
    wind_amp: float
    base_price_usd_per_kwh: float
    peak_price_amp: float
    solar_price_dip: float
    capacity_gpus: int  # Inference serving capacity in B200-equivalent GPUs


REGIONS: Tuple[RegionSpec, ...] = (
    RegionSpec(
        name="no-west",
        label="Nordics (Hydro/Wind)",
        utc_offset_h=1.0,
        pue=1.12,
        base_ci_g_per_kwh=26.0,
        diurnal_ci_amp=5.0,
        solar_dip_amp=2.0,
        wind_amp=6.0,
        base_price_usd_per_kwh=0.055,
        peak_price_amp=0.015,
        solar_price_dip=0.005,
        capacity_gpus=64,  # Smaller capacity pool in Nordics
    ),
    RegionSpec(
        name="us-west",
        label="California CAISO (Solar Duck)",
        utc_offset_h=-8.0,
        pue=1.18,
        base_ci_g_per_kwh=245.0,
        diurnal_ci_amp=75.0,
        solar_dip_amp=165.0,
        wind_amp=20.0,
        base_price_usd_per_kwh=0.105,
        peak_price_amp=0.095,
        solar_price_dip=0.085,
        capacity_gpus=192,
    ),
    RegionSpec(
        name="us-east",
        label="Virginia PJM (Gas/Nuclear)",
        utc_offset_h=-5.0,
        pue=1.20,
        base_ci_g_per_kwh=315.0,
        diurnal_ci_amp=60.0,
        solar_dip_amp=35.0,
        wind_amp=18.0,
        base_price_usd_per_kwh=0.110,
        peak_price_amp=0.050,
        solar_price_dip=0.015,
        capacity_gpus=256,
    ),
    RegionSpec(
        name="eu-central",
        label="Germany DE (Wind+Solar)",
        utc_offset_h=1.0,
        pue=1.16,
        base_ci_g_per_kwh=265.0,
        diurnal_ci_amp=70.0,
        solar_dip_amp=120.0,
        wind_amp=85.0,
        base_price_usd_per_kwh=0.125,
        peak_price_amp=0.095,
        solar_price_dip=0.075,
        capacity_gpus=192,
    ),
    RegionSpec(
        name="us-south",
        label="Texas ERCOT (Wind+Solar)",
        utc_offset_h=-6.0,
        pue=1.22,
        base_ci_g_per_kwh=270.0,
        diurnal_ci_amp=85.0,
        solar_dip_amp=115.0,
        wind_amp=70.0,
        base_price_usd_per_kwh=0.095,
        peak_price_amp=0.125,
        solar_price_dip=0.060,
        capacity_gpus=192,
    ),
    RegionSpec(
        name="ap-east",
        label="Tokyo East Asia (LNG/Coal)",
        utc_offset_h=9.0,
        pue=1.25,
        base_ci_g_per_kwh=410.0,
        diurnal_ci_amp=65.0,
        solar_dip_amp=80.0,
        wind_amp=20.0,
        base_price_usd_per_kwh=0.145,
        peak_price_amp=0.045,
        solar_price_dip=0.025,
        capacity_gpus=192,
    ),
)

REGION_NAMES: Tuple[str, ...] = tuple(r.name for r in REGIONS)
REGION_INDEX: Dict[str, int] = {r.name: i for i, r in enumerate(REGIONS)}

# Symmetric inter-region RTT matrix in milliseconds (fiber propagation + L3 routing)
# Order: no-west, us-west, us-east, eu-central, us-south, ap-east
RTT_MS_MATRIX: np.ndarray = np.array(
    [
        # no-w, us-w, us-e, eu-c, us-s, ap-e
        [12.0, 148.0, 96.0, 26.0, 128.0, 238.0],  # no-west
        [148.0, 12.0, 68.0, 146.0, 42.0, 118.0],  # us-west
        [96.0, 68.0, 12.0, 86.0, 38.0, 168.0],    # us-east
        [26.0, 146.0, 86.0, 12.0, 118.0, 224.0],  # eu-central
        [128.0, 42.0, 38.0, 118.0, 12.0, 152.0],  # us-south
        [238.0, 118.0, 168.0, 224.0, 152.0, 12.0],  # ap-east
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class GridTrace:
    """Time-series grid & demand trace across R=6 regions for T slots."""

    dt_hours: float
    ci_g_per_kwh: np.ndarray       # shape (T, R)
    price_usd_per_kwh: np.ndarray  # shape (T, R)
    ci_forecast: np.ndarray        # shape (T, R), noisy lookahead forecast
    price_forecast: np.ndarray     # shape (T, R), noisy lookahead forecast
    interactive_rps: np.ndarray    # shape (T, R), requests/s originating in each metro
    batch_rps: np.ndarray          # shape (T, R), deferrable batch requests/s
    pue: np.ndarray                # shape (R,)
    rtt_ms: np.ndarray             # shape (R, R)
    capacity_gpus: np.ndarray      # shape (R,)


def generate_grid_trace(
    days: float = 7.0,
    dt_hours: float = 0.25,
    seed: int = 42,
    forecast_noise_std: float = 0.08,
    high_freq_jitter_std: float = 18.0,
) -> GridTrace:
    """Generate realistic multi-region carbon intensity, spot price, and demand traces.

    Includes:
      - Timezone-shifted solar midday troughs (duck curves in CAISO/DE/ERCOT)
      - Multi-day wind weather fronts (especially EU-Central & ERCOT)
      - Evening gas ramp & wholesale price spikes
      - High-frequency 15-min grid dispatch jitter (which trips naive myopic greedy schedulers)
      - Diurnal interactive & batch inference arrival rates per metro origin
    """
    rng = np.random.default_rng(seed)
    n_steps = int(round(days * 24.0 / dt_hours))
    n_regions = len(REGIONS)

    t_hours = np.arange(n_steps, dtype=np.float64) * dt_hours
    ci = np.zeros((n_steps, n_regions), dtype=np.float64)
    price = np.zeros((n_steps, n_regions), dtype=np.float64)
    inter_rps = np.zeros((n_steps, n_regions), dtype=np.float64)
    batch_rps = np.zeros((n_steps, n_regions), dtype=np.float64)

    # Multi-day weather front frequencies (periods ~42h to 78h) per region
    front_periods = [64.0, 54.0, 72.0, 44.0, 48.0, 68.0]
    front_phases = rng.uniform(0.0, 2.0 * math.pi, size=n_regions)

    for r_idx, reg in enumerate(REGIONS):
        local_h = (t_hours + reg.utc_offset_h) % 24.0

        # Solar Gaussian bell centered at 13:00 local time (sigma = 2.6 h)
        solar = np.exp(-0.5 * ((local_h - 13.0) / 2.6) ** 2)
        # Evening peak ramp centered at 19:30 local time (sigma = 2.4 h)
        evening = np.exp(-0.5 * ((local_h - 19.5) / 2.4) ** 2)
        # Multi-day wind wave
        wind_wave = np.sin(2.0 * math.pi * t_hours / front_periods[r_idx] + front_phases[r_idx])
        # ERCOT nighttime wind bonus
        night_wind = 0.0
        if reg.name == "us-south":
            night_dist = np.minimum(local_h, 24.0 - local_h)
            night_wind = np.exp(-0.5 * (night_dist / 3.5) ** 2)

        # High-frequency 15-min real-time dispatch noise (mean-reverting AR(1) + white)
        jitter = rng.normal(0.0, high_freq_jitter_std, size=n_steps)
        if reg.name == "no-west":
            jitter *= 0.25  # Hydro is much smoother

        ci_r = (
            reg.base_ci_g_per_kwh
            + reg.diurnal_ci_amp * evening
            - reg.solar_dip_amp * solar
            - reg.wind_amp * (0.5 * wind_wave + 0.4 * night_wind)
            + jitter
        )
        ci[:, r_idx] = np.clip(ci_r, 14.0, 620.0)

        # Wholesale spot electricity price ($/kWh) correlated with net load
        price_noise = rng.normal(0.0, 0.008, size=n_steps)
        price_r = (
            reg.base_price_usd_per_kwh
            + reg.peak_price_amp * evening
            - reg.solar_price_dip * solar
            - 0.025 * (reg.wind_amp / 85.0) * wind_wave
            + price_noise
        )
        # Occasional ERCOT / CAISO scarcity spikes
        if reg.name in ("us-south", "us-west", "eu-central"):
            spike_mask = (evening > 0.75) & (rng.random(n_steps) < 0.06)
            price_r = price_r + spike_mask * 0.14
        price[:, r_idx] = np.clip(price_r, 0.012, 0.45)

        # Inference demand: interactive peaks during local business hours (09:00-21:00)
        biz_wave = 0.45 + 0.55 * (
            0.5 * (1.0 + np.sin(2.0 * math.pi * (local_h - 8.5) / 24.0))
        )
        # Metro demand weight (US-East & US-West & EU-Central & AP-East have heavy traffic; Nordics light)
        metro_scale = {
            "no-west": 22.0,
            "us-west": 95.0,
            "us-east": 125.0,
            "eu-central": 98.0,
            "us-south": 78.0,
            "ap-east": 102.0,
        }[reg.name]
        inter_rps[:, r_idx] = metro_scale * biz_wave * (1.0 + rng.normal(0.0, 0.04, size=n_steps))
        inter_rps[:, r_idx] = np.clip(inter_rps[:, r_idx], 8.0, None)
        # Batch/async traffic (~45% of interactive volume, flatter across 24h)
        batch_rps[:, r_idx] = 0.45 * metro_scale * (0.85 + 0.15 * biz_wave)

    # Noisy forecasts (multiplicative error)
    ci_fc = np.clip(ci * (1.0 + rng.normal(0.0, forecast_noise_std, size=ci.shape)), 14.0, 620.0)
    price_fc = np.clip(
        price * (1.0 + rng.normal(0.0, forecast_noise_std, size=price.shape)), 0.012, 0.45
    )

    return GridTrace(
        dt_hours=dt_hours,
        ci_g_per_kwh=ci,
        price_usd_per_kwh=price,
        ci_forecast=ci_fc,
        price_forecast=price_fc,
        interactive_rps=inter_rps,
        batch_rps=batch_rps,
        pue=np.array([r.pue for r in REGIONS], dtype=np.float64),
        rtt_ms=RTT_MS_MATRIX.copy(),
        capacity_gpus=np.array([r.capacity_gpus for r in REGIONS], dtype=np.float64),
    )
