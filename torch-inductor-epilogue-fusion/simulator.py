"""TorchInductor pointwise-reduction epilogue fusion & DRAM traffic reduction."""
from __future__ import annotations
from dataclasses import dataclass
from typing import List

@dataclass(frozen=True)
class FusionResult:
    method: str
    num_kernels: int
    dram_bytes_mb: float
    launch_overhead_us: float
    total_time_us: float
    dram_reduction_pct: float

def simulate_epilogue(
    n_elems: int = 16 * 1024 * 1024,
    elem_bytes: int = 2,
    hbm_bw_gbps: float = 3350.0,
    launch_us: float = 4.5,
) -> List[FusionResult]:
    # Chain: bias_add -> gelu -> dropout_mask -> residual_add -> rmsnorm_reduction
    t_mb = (n_elems * elem_bytes) / (1024 * 1024)
    bw_mb_us = hbm_bw_gbps * 1e-3  # MB/us approx

    def make(name: str, kernels: int, rw_passes: float, base_mb: float) -> FusionResult:
        dram = rw_passes * t_mb
        lat = dram / bw_mb_us + kernels * launch_us
        red = (1.0 - dram / base_mb) * 100.0 if base_mb > 0 else 0.0
        return FusionResult(name, kernels, dram, kernels * launch_us, lat, red)

    # D1: Eager unfused (5 kernels: 2+1, 1+1, 2+1, 2+1, 1+1 = 13 tensor passes)
    d1 = make("DeadEnd-D1-Eager-Unfused", 5, 13.0, 0.0)
    d1 = FusionResult(d1.method, d1.num_kernels, d1.dram_bytes_mb, d1.launch_overhead_us, d1.total_time_us, 0.0)
    # D2: Pointwise-only fusion (stops before reduction: 2 kernels, 6 passes)
    d2 = make("DeadEnd-D2-Pointwise-Only", 2, 6.0, d1.dram_bytes_mb)
    # A1: Full epilogue + persistent reduction fusion (1 kernel, read X+bias+res, write out = 4 passes)
    a1 = make("Algo-A1-Persistent-Epilogue-Reduction-Fusion", 1, 4.0, d1.dram_bytes_mb)
    # A2: Register-tiled multi-output fusion with recomputed mask (1 kernel, 3.5 passes)
    a2 = make("Algo-A2-Recomputed-Mask-SinglePass-Fusion", 1, 3.5, d1.dram_bytes_mb)
    return [d1, d2, a1, a2]
