"""Deterministic multi-tenant GPU serving workload generator (Decode + Embedding + Bursty Prefill)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class TenantTick:
    """One discrete serving interval (tick) of multi-tenant arrivals."""

    tick_id: int
    decode_active: bool
    decode_bytes_gb: float  # Active HBM bytes per decode token step (weights + KV)
    embed_active: bool
    embed_bytes_gb: float  # Active HBM bytes per embedding batch
    embed_tflops: float
    prefill_active: bool
    prefill_burst_intensity: float  # Fraction of shared HBM bandwidth demanded by prefill burst
    prefill_tflops: float  # Compute demand of prefill request


def generate_multitenant_trace(
    num_ticks: int = 1000,
    embed_duty_cycle: float = 0.40,
    prefill_burst_prob: float = 0.35,
    seed: int = 42,
) -> list[TenantTick]:
    """Generate a deterministic 3-tenant serving trace on H100-80GB.

    Tenants:
      - Tenant A (Decode, SLO p99 TPOT <= 25.0 ms): 8B FP8 model (~8.0 GB weights + KV = 9.5 GB/step),
        steady latency-critical arrival (95% active ticks).
      - Tenant B (Embedding, SLO p99 <= 30.0 ms): 1.2 GB encoder (~7.5 GB HBM read per batch,
        1.8 TFLOPs), intermittent arrivals (`embed_duty_cycle = 40%` active, 60% idle).
      - Tenant C (Bursty Prefill/Batch, throughput-oriented): heavy 2K-8K prompt prefill bursts
        (`prefill_burst_prob = 35%`), demanding 76%-86% of shared HBM bandwidth and 25-45 TFLOPs.
    """
    rng = np.random.default_rng(seed)
    ticks: list[TenantTick] = []
    for t in range(num_ticks):
        dec_act = bool(rng.random() < 0.95)
        dec_bytes = float(rng.uniform(8.8, 10.2)) if dec_act else 0.0

        emb_act = bool(rng.random() < embed_duty_cycle)
        emb_bytes = float(rng.uniform(6.5, 8.5)) if emb_act else 0.0
        emb_tf = float(rng.uniform(1.4, 2.2)) if emb_act else 0.0

        pre_act = bool(rng.random() < prefill_burst_prob)
        pre_bw_frac = float(rng.uniform(0.76, 0.86)) if pre_act else 0.0
        pre_tf = float(rng.uniform(25.0, 45.0)) if pre_act else 0.0

        ticks.append(
            TenantTick(
                tick_id=t,
                decode_active=dec_act,
                decode_bytes_gb=dec_bytes,
                embed_active=emb_act,
                embed_bytes_gb=emb_bytes,
                embed_tflops=emb_tf,
                prefill_active=pre_act,
                prefill_burst_intensity=pre_bw_frac,
                prefill_tflops=pre_tf,
            )
        )
    return ticks
