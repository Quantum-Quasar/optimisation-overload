"""CUDA cp.async multi-stage software pipeline depth vs register-spill trade-off."""
from __future__ import annotations
from dataclasses import dataclass
from typing import List

@dataclass(frozen=True)
class SmSpec:
    smem_kb: int = 228
    regs_per_sm: int = 65536
    gmem_latency_cycles: int = 420
    mma_cycles_per_tile: int = 110
    tile_smem_kb: int = 32
    base_regs_per_thread: int = 96
    extra_regs_per_stage: int = 14
    threads_per_cta: int = 256

@dataclass(frozen=True)
class PipelineResult:
    method: str
    stages: int
    active_ctas: int
    stall_cycles_per_tile: int
    spill_penalty_cycles: int
    effective_cycles_per_tile: int
    speedup_vs_sync: float

def evaluate_stages(spec: SmSpec, stages: int, method: str, sync_cycles: int) -> PipelineResult:
    smem_req = stages * spec.tile_smem_kb
    if smem_req > spec.smem_kb:
        return PipelineResult(method, stages, 0, 9999, 9999, 9999, 0.0)
    regs_per_thread = spec.base_regs_per_thread + max(0, stages - 1) * spec.extra_regs_per_stage
    spill = max(0, regs_per_thread - 168) * 6  # local memory spill penalty past 168 regs
    regs_clamped = min(regs_per_thread, 255)
    cta_by_smem = spec.smem_kb // smem_req
    cta_by_regs = spec.regs_per_sm // (regs_clamped * spec.threads_per_cta)
    active_ctas = max(1, min(cta_by_smem, cta_by_regs))
    hidden = (stages - 1) * spec.mma_cycles_per_tile
    stall = max(0, spec.gmem_latency_cycles - hidden) // active_ctas
    eff = spec.mma_cycles_per_tile + stall + spill
    speedup = sync_cycles / eff if sync_cycles > 0 else 1.0
    return PipelineResult(method, stages, active_ctas, stall, spill, eff, speedup)

def run_all() -> List[PipelineResult]:
    spec = SmSpec()
    d1 = evaluate_stages(spec, 1, "DeadEnd-D1-Sync-1Stage", 0)
    d1 = PipelineResult(d1.method, d1.stages, d1.active_ctas, d1.stall_cycles_per_tile, d1.spill_penalty_cycles, d1.effective_cycles_per_tile, 1.0)
    d2 = evaluate_stages(spec, 7, "DeadEnd-D2-MaxSmem-7Stage-Spill", d1.effective_cycles_per_tile)
    # A1: Optimal analytical Little's-Law stage selector bounded by register spill threshold
    best_s = min(range(2, 8), key=lambda s: evaluate_stages(spec, s, "tmp", d1.effective_cycles_per_tile).effective_cycles_per_tile)
    a1 = evaluate_stages(spec, best_s, "Algo-A1-SpillAware-Optimal-Stages", d1.effective_cycles_per_tile)
    # A2: Occupancy-preserving 4-stage pipeline
    a2 = evaluate_stages(spec, 4, "Algo-A2-LittleLaw-4Stage", d1.effective_cycles_per_tile)
    return [d1, d2, a1, a2]
