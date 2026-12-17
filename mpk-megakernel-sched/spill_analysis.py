"""Pathway B: Register-Spill & SMEM Contention Phase Transition Analysis.

Sweeps register demand per thread (64 -> 255+ under ISA cap and --maxrregcount caps)
and SMEM footprint (64 -> 228 KB) to identify the exact phase transition boundary
where register spills to L1/L2/HBM cause Persistent Megakernels (MPK) to lose to
Piecewise CUDA Graphs ([NOT PROMISING] regime).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from hardware_models import (
    B200_SXM,
    GPUSpec,
    H100_SXM5,
    LLAMA3_8B_TP1,
    LLAMA3_70B_TP8,
    ModelConfig,
    compute_occupancy_and_spill,
)
from sim_gpu import simulate_layer


@dataclass
class PhasePoint:
    regs_demand: int
    smem_kb: float
    mpk_time_us: float
    piecewise_cg_time_us: float
    speedup_vs_piecewise: float
    occupancy: float
    regs_spilled: int
    spill_l1_hit_rate: float
    effective_slowdown: float
    verdict: str  # "PROMISING" if MPK < Piecewise CG else "NOT_PROMISING"


def run_phase_transition_sweep(
    gpu: GPUSpec = H100_SXM5,
    model: ModelConfig = LLAMA3_70B_TP8,
    num_tokens: int = 1,
    kv_len: int = 2048,
    is_prefill: bool = False,
    launch_overhead_us: float = 5.0,
    piecewise_padding_ratio: float = 1.0,
    reg_values: Optional[List[int]] = None,
    smem_values: Optional[List[float]] = None,
) -> Dict[str, object]:
    """Sweep register demand and SMEM footprint to find exact MPK vs Piecewise CG crossover."""
    if reg_values is None:
        # Fine sweep covering 64 -> 255 (ISA ceiling) plus spill-forced demand up to 312
        reg_values = [64, 96, 128, 144, 160, 168, 184, 192, 208, 224, 240, 255, 268, 280, 296, 312]
    if smem_values is None:
        smem_values = [64.0, 112.0, 144.0, 176.0, 196.0, 212.0, 228.0]

    padded_t = max(num_tokens, int(round(num_tokens * piecewise_padding_ratio)))
    baseline_pw = simulate_layer(
        mode="piecewise_cg",
        gpu=gpu,
        model=model,
        num_tokens=num_tokens,
        kv_len=kv_len,
        is_prefill=is_prefill,
        launch_overhead_us=launch_overhead_us,
        padded_tokens=padded_t,
    )

    grid: List[PhasePoint] = []
    crossover_by_smem: Dict[float, Optional[int]] = {}

    for smem_kb in smem_values:
        first_loss_reg: Optional[int] = None
        for regs in reg_values:
            mpk_res = simulate_layer(
                mode="mpk",
                gpu=gpu,
                model=model,
                num_tokens=num_tokens,
                kv_len=kv_len,
                is_prefill=is_prefill,
                launch_overhead_us=launch_overhead_us,
                mpk_regs_demand=regs,
                mpk_smem_kb=smem_kb,
            )
            assert mpk_res.spill_metrics is not None
            sp = mpk_res.spill_metrics
            speedup = baseline_pw.total_time_us / mpk_res.total_time_us
            verdict = "PROMISING" if mpk_res.total_time_us < baseline_pw.total_time_us else "NOT_PROMISING"
            if verdict == "NOT_PROMISING" and first_loss_reg is None:
                first_loss_reg = regs

            grid.append(
                PhasePoint(
                    regs_demand=regs,
                    smem_kb=smem_kb,
                    mpk_time_us=mpk_res.total_time_us,
                    piecewise_cg_time_us=baseline_pw.total_time_us,
                    speedup_vs_piecewise=speedup,
                    occupancy=sp.occupancy,
                    regs_spilled=sp.regs_spilled,
                    spill_l1_hit_rate=sp.spill_l1_hit_rate,
                    effective_slowdown=sp.effective_slowdown,
                    verdict=verdict,
                )
            )
        crossover_by_smem[smem_kb] = first_loss_reg

    return {
        "gpu": gpu.name,
        "model": model.name,
        "num_tokens": num_tokens,
        "padded_tokens": padded_t,
        "kv_len": kv_len,
        "is_prefill": is_prefill,
        "piecewise_cg_time_us": baseline_pw.total_time_us,
        "crossover_reg_by_smem_kb": crossover_by_smem,
        "grid": [vars(p) for p in grid],
    }


def run_maxrregcount_tradeoff(
    gpu: GPUSpec = H100_SXM5,
    regs_demand: int = 224,
    smem_kb: float = 196.0,
) -> List[Dict[str, float]]:
    """Analyze compiler --maxrregcount cap trade-off (forcing spills to buy occupancy)."""
    caps = [96, 112, 128, 144, 168, 192, 224, 255]
    out: List[Dict[str, float]] = []
    for cap in caps:
        m = compute_occupancy_and_spill(
            gpu=gpu,
            regs_demand=regs_demand,
            smem_kb=smem_kb,
            threads_per_cta=128,
            max_rreg_cap=cap,
        )
        out.append(
            {
                "maxrregcount": cap,
                "regs_allocated": m.regs_allocated,
                "regs_spilled": m.regs_spilled,
                "occupancy": m.occupancy,
                "spill_l1_hit_rate": m.spill_l1_hit_rate,
                "effective_slowdown": m.effective_slowdown,
            }
        )
    return out
