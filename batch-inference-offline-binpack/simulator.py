"""Wave 59 Lab 3: Offline 24-Hour Batch-API Length-Sorted Sequence Packing & Preemptive Spot-GPU Scheduling.

Models a 24-hour offline batch workload with heavy-tailed sequence lengths,
padding waste under FIFO vs length-sorted FFD packing, and Spot vs On-Demand GPU
economics with Poisson preemptions and micro-batch checkpointing.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class BatchPackConfig:
    n_jobs: int = 4800
    sla_hours: float = 24.0
    batch_size: int = 16
    gpu_tok_per_s: float = 24000.0  # Effective dense compute throughput per GPU (tok/s)
    ondemand_usd_per_hr: float = 3.00
    spot_usd_per_hr: float = 0.90   # 3.33x cheaper than On-Demand
    spot_mtbf_hours: float = 3.0    # Mean time between spot preemptions
    checkpoint_interval_s: float = 120.0  # 2-minute micro-batch checkpoint
    checkpoint_overhead_frac: float = 0.012
    restart_overhead_s: float = 18.0      # Reload weights + resume from checkpoint
    macro_chunk_hours: float = 3.5        # Uncheckpointed macro-batch size for naive spot


@dataclass(frozen=True)
class BatchJob:
    job_id: int
    total_tokens: int


@dataclass(frozen=True)
class BatchPackMetrics:
    policy: str
    useful_tokens: int
    padded_tokens: int
    packing_efficiency_pct: float
    total_cost_usd: float
    tokens_per_dollar: float
    tpd_gain_x: float
    wall_hours: float
    sla_met: bool
    preemption_waste_pct: float


def generate_offline_jobs(cfg: BatchPackConfig, seed: int) -> List[BatchJob]:
    """Generate heavy-tailed sequence lengths (mixture of short, medium, and long offline jobs)."""
    rng = random.Random(seed)
    jobs: List[BatchJob] = []
    for i in range(cfg.n_jobs):
        u = rng.random()
        if u < 0.45:
            tok = int(rng.gauss(750, 180))
        elif u < 0.85:
            tok = int(rng.gauss(1900, 420))
        else:
            tok = int(rng.gauss(4600, 750))
        tok = max(256, min(6144, tok))
        jobs.append(BatchJob(job_id=i, total_tokens=tok))
    return jobs


def _pack_batches(jobs: Sequence[BatchJob], batch_size: int) -> Tuple[int, int]:
    """Return (useful_tokens, padded_tokens) when executing jobs sequentially in batches."""
    useful = 0
    padded = 0
    for i in range(0, len(jobs), batch_size):
        chunk = jobs[i : i + batch_size]
        max_len = max(j.total_tokens for j in chunk)
        useful += sum(j.total_tokens for j in chunk)
        padded += max_len * len(chunk)
    return useful, padded


def _simulate_spot_execution(
    compute_seconds: float,
    cfg: BatchPackConfig,
    checkpointed: bool,
    seed: int,
) -> Tuple[float, float, float]:
    """Simulate spot execution with Poisson preemptions.

    Returns (billed_spot_hours, billed_ondemand_hours, preemption_waste_pct).
    """
    rng = random.Random(seed + 313)
    mtbf_s = cfg.spot_mtbf_hours * 3600.0

    if checkpointed:
        remaining = compute_seconds * (1.0 + cfg.checkpoint_overhead_frac)
        total_spot_s = 0.0
        wasted_s = 0.0
        while remaining > 0.0:
            uptime = rng.expovariate(1.0 / mtbf_s)
            if uptime >= remaining:
                total_spot_s += remaining
                remaining = 0.0
            else:
                lost = min(uptime, rng.uniform(0.0, cfg.checkpoint_interval_s))
                progress = max(0.0, uptime - lost)
                total_spot_s += uptime + cfg.restart_overhead_s
                wasted_s += lost + cfg.restart_overhead_s
                remaining -= progress
        spot_hr = total_spot_s / 3600.0
        waste_pct = 100.0 * wasted_s / max(1.0, total_spot_s)
        return spot_hr, 0.0, waste_pct
    else:
        chunk_s = cfg.macro_chunk_hours * 3600.0
        n_chunks = max(1, int(math.ceil(compute_seconds / chunk_s)))
        rem_total = compute_seconds
        total_spot_s = 0.0
        wasted_s = 0.0
        for _ in range(n_chunks):
            c_len = min(chunk_s, rem_total)
            rem_total -= c_len
            while True:
                uptime = rng.expovariate(1.0 / mtbf_s)
                if uptime >= c_len:
                    total_spot_s += c_len
                    break
                total_spot_s += uptime + cfg.restart_overhead_s
                wasted_s += uptime + cfg.restart_overhead_s
        spot_hr = total_spot_s / 3600.0
        waste_pct = 100.0 * wasted_s / max(1.0, total_spot_s)
        return spot_hr, 0.0, waste_pct


def run_benchmark(seed: int = 42, cfg: BatchPackConfig | None = None) -> Dict[str, BatchPackMetrics]:
    cfg = cfg or BatchPackConfig()
    jobs = generate_offline_jobs(cfg, seed=seed)
    scale_factor = 360  # Daily batch slice (~3.1B useful tokens)

    def eval_policy(
        name: str,
        ordered_jobs: Sequence[BatchJob],
        use_spot: bool,
        checkpointed: bool,
        baseline_tpd: float | None = None,
    ) -> BatchPackMetrics:
        u_tok, p_tok = _pack_batches(ordered_jobs, cfg.batch_size)
        u_total = u_tok * scale_factor
        p_total = p_tok * scale_factor
        pack_eff = 100.0 * u_total / p_total
        base_compute_s = p_total / cfg.gpu_tok_per_s

        if use_spot:
            spot_hr, od_hr, waste_pct = _simulate_spot_execution(
                base_compute_s, cfg, checkpointed=checkpointed, seed=seed
            )
            cost_usd = spot_hr * cfg.spot_usd_per_hr + od_hr * cfg.ondemand_usd_per_hr
            wall_hr = (spot_hr + od_hr) / 4.0
        else:
            od_hr = base_compute_s / 3600.0
            cost_usd = od_hr * cfg.ondemand_usd_per_hr
            wall_hr = od_hr / 4.0
            waste_pct = 0.0

        tpd = u_total / cost_usd
        gain = tpd / baseline_tpd if baseline_tpd else 1.0
        return BatchPackMetrics(
            policy=name,
            useful_tokens=u_total,
            padded_tokens=p_total,
            packing_efficiency_pct=pack_eff,
            total_cost_usd=cost_usd,
            tokens_per_dollar=tpd,
            tpd_gain_x=gain,
            wall_hours=wall_hr,
            sla_met=wall_hr <= cfg.sla_hours,
            preemption_waste_pct=waste_pct,
        )

    fifo_od = eval_policy("FIFO-Padded-OnDemand", jobs, use_spot=False, checkpointed=False)
    base_tpd = fifo_od.tokens_per_dollar

    sorted_jobs = sorted(jobs, key=lambda j: j.total_tokens, reverse=True)
    ffd_spot = eval_policy(
        "LengthSorted-FFD-Spot-Checkpoint",
        sorted_jobs,
        use_spot=True,
        checkpointed=True,
        baseline_tpd=base_tpd,
    )

    windowed_jobs: List[BatchJob] = []
    win = 128
    for i in range(0, len(jobs), win):
        windowed_jobs.extend(sorted(jobs[i : i + win], key=lambda j: j.total_tokens, reverse=True))
    win_spot = eval_policy(
        "WindowBucket-Spot-Hybrid",
        windowed_jobs,
        use_spot=True,
        checkpointed=True,
        baseline_tpd=base_tpd,
    )

    naive_spot = eval_policy(
        "Naive-Spot-NoCheckpoint-MacroBatch",
        jobs,
        use_spot=True,
        checkpointed=False,
        baseline_tpd=base_tpd,
    )

    sorted_od = eval_policy(
        "LengthSorted-OnDemand-Only",
        sorted_jobs,
        use_spot=False,
        checkpointed=False,
        baseline_tpd=base_tpd,
    )

    return {
        "LengthSorted-FFD-Spot-Checkpoint": ffd_spot,
        "WindowBucket-Spot-Hybrid": win_spot,
        "FIFO-Padded-OnDemand": fifo_od,
        "Naive-Spot-NoCheckpoint-MacroBatch": naive_spot,
        "LengthSorted-OnDemand-Only": sorted_od,
    }


if __name__ == "__main__":
    res = run_benchmark(seed=42)
    for k, m in res.items():
        print(
            f"{k:36s} | eff={m.packing_efficiency_pct:5.1f}% | "
            f"cost=${m.total_cost_usd:6.2f} | TPD={m.tokens_per_dollar/1e6:5.1f}M/$ ({m.tpd_gain_x:4.2f}x) | "
            f"wall={m.wall_hours:5.1f}h | SLA={str(m.sla_met):5s} | preemp_waste={m.preemption_waste_pct:4.1f}%"
        )
