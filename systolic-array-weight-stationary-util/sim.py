"""Deterministic cycle-accurate systolic array simulator (WS vs OS & SysFlow-ArrayUtil).

Models a 65,536-MAC/cycle TPU/NPU-class systolic engine (e.g., 1 x 256x256, 4 x 128x128,
or 16 x 64x64 sub-arrays — exact MAC conservation) across tall-skinny decode GEMMs
(B = 1..256, K = 4096, N = 4096) and imbalanced MoE expert GEMMs.

Compares:
1. `fixed_256_ws`: Monolithic 256x256 Weight-Stationary array.
2. `fixed_128_os`: 4 x (128x128) Output-Stationary arrays.
3. `fixed_256_os`: Monolithic 256x256 Output-Stationary array (graveyard).
4. `over_partitioned_16_ws`: 256 x (16x16) WS sub-arrays with NoC/SRAM-port tax (graveyard).
5. `sysflow_array_util`: Novel `SysFlow-ArrayUtil` — 16 x (64x64) sub-arrays with dynamic
   WS/OS dataflow switching + bounded batch-folding for tall-skinny B < 64.
"""

from __future__ import annotations

from dataclasses import dataclass
import math


TOTAL_MACS_PER_CYCLE: int = 256 * 256  # 65,536 MACs/cycle


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


@dataclass(frozen=True)
class GemmCycleResult:
    """Cycle-accurate execution result for one (M, K, N) GEMM."""

    policy: str
    dataflow_used: str
    array_dim: int
    num_subarrays: int
    m: int
    k: int
    n: int
    ideal_mac_cycles: float
    total_cycles: int
    ramp_cycles: int
    utilization_pct: float


def _sim_ws(
    policy: str,
    array_dim: int,
    num_subarrays: int,
    m: int,
    k: int,
    n: int,
    noc_overhead_factor: float = 1.0,
) -> GemmCycleResult:
    """Cycle-accurate Weight-Stationary (WS) systolic array model.

    Double-buffered weight preload takes `S` cycles; streaming `M` activations takes `M` cycles
    -> per-tile steady-state latency = `max(S, M)`.
    Pipeline fill + drain diagonal ramp = `2 * S - 1` cycles.
    Total tiles `ceil(K/S) * ceil(N/S)` are distributed across `num_subarrays` independent arrays.
    """
    s = array_dim
    t_k = ceil_div(k, s)
    t_n = ceil_div(n, s)
    total_tiles = t_k * t_n
    tiles_per_sub = ceil_div(total_tiles, num_subarrays)
    ramp = 2 * s - 1
    tile_cycles = max(s, m)
    raw_cycles = tiles_per_sub * tile_cycles + ramp
    total_cycles = int(math.ceil(raw_cycles * noc_overhead_factor))
    ideal = (m * k * n) / float(TOTAL_MACS_PER_CYCLE)
    util = min(100.0, 100.0 * ideal / float(total_cycles))
    return GemmCycleResult(
        policy=policy,
        dataflow_used="WS",
        array_dim=s,
        num_subarrays=num_subarrays,
        m=m,
        k=k,
        n=n,
        ideal_mac_cycles=ideal,
        total_cycles=total_cycles,
        ramp_cycles=ramp,
        utilization_pct=util,
    )


def _sim_os(
    policy: str,
    array_dim: int,
    num_subarrays: int,
    m: int,
    k: int,
    n: int,
    fold_factor: int = 1,
) -> GemmCycleResult:
    """Cycle-accurate Output-Stationary (OS) systolic array model with optional batch-folding.

    Each output tile holds (S x S) accumulators and streams K reduction steps (`K + S` cycles
    including output drain, plus `S - 1` pipeline ramp).
    When `fold_factor > 1` (for tall-skinny M <= S // 2), `F` independent K-chunks of length
    `ceil(K / F)` are folded across unused array rows (`F * M <= S`) with an explicit
    vector-unit partial-sum reduction epilogue (`F * 16` cycles per tile).
    """
    s = array_dim
    f = max(1, min(fold_factor, s // max(1, m)))
    t_m = ceil_div(m * f, s)
    t_n = ceil_div(n, s)
    total_tiles = t_m * t_n
    tiles_per_sub = ceil_div(total_tiles, num_subarrays)
    k_eff = ceil_div(k, f)
    ramp = 2 * s - 1
    epilogue = 0 if f == 1 else f * 16
    tile_cycles = k_eff + s + epilogue
    total_cycles = tiles_per_sub * tile_cycles + (s - 1)
    ideal = (m * k * n) / float(TOTAL_MACS_PER_CYCLE)
    util = min(100.0, 100.0 * ideal / float(total_cycles))
    df_label = f"OS-Fold{f}x" if f > 1 else "OS"
    return GemmCycleResult(
        policy=policy,
        dataflow_used=df_label,
        array_dim=s,
        num_subarrays=num_subarrays,
        m=m,
        k=k,
        n=n,
        ideal_mac_cycles=ideal,
        total_cycles=total_cycles,
        ramp_cycles=ramp,
        utilization_pct=util,
    )


def simulate_policy(policy: str, m: int, k: int = 4096, n: int = 4096) -> GemmCycleResult:
    """Run one systolic array policy on GEMM (m, k) x (k, n)."""
    if policy == "fixed_256_ws":
        return _sim_ws("fixed_256_ws", array_dim=256, num_subarrays=1, m=m, k=k, n=n)
    if policy == "fixed_128_os":
        return _sim_os("fixed_128_os", array_dim=128, num_subarrays=4, m=m, k=k, n=n, fold_factor=1)
    if policy == "fixed_256_os":
        return _sim_os("fixed_256_os", array_dim=256, num_subarrays=1, m=m, k=k, n=n, fold_factor=1)
    if policy == "over_partitioned_16_ws":
        # 256 independent 16x16 arrays incur severe 2.35x SRAM-port / NoC broadcast & reduction tax
        return _sim_ws(
            "over_partitioned_16_ws",
            array_dim=16,
            num_subarrays=256,
            m=m,
            k=k,
            n=n,
            noc_overhead_factor=2.35,
        )
    if policy == "sysflow_array_util":
        # 16 x (64x64) sub-arrays (exact 65,536 MACs) + dynamic WS vs OS-Fold selection
        ws_cand = _sim_ws("sysflow_array_util", array_dim=64, num_subarrays=16, m=m, k=k, n=n)
        max_fold = min(4, 64 // max(1, m))
        os_cands = [
            _sim_os("sysflow_array_util", array_dim=64, num_subarrays=16, m=m, k=k, n=n, fold_factor=f)
            for f in range(1, max_fold + 1)
        ]
        best = min([ws_cand, *os_cands], key=lambda r: r.total_cycles)
        return best
    raise ValueError(f"Unknown policy: {policy}")


BATCH_SWEEP: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 96, 128, 144, 192, 256)
POLICIES: tuple[str, ...] = (
    "fixed_256_ws",
    "fixed_128_os",
    "fixed_256_os",
    "over_partitioned_16_ws",
    "sysflow_array_util",
)


def run_batch_sweep(k: int = 4096, n: int = 4096) -> dict[int, dict[str, GemmCycleResult]]:
    """Sweep batch sizes B in [1..256] across all systolic policies."""
    return {b: {p: simulate_policy(p, m=b, k=k, n=n) for p in POLICIES} for b in BATCH_SWEEP}


def run_moe_grouped_gemm_benchmark(
    expert_tokens: tuple[int, ...] = (4, 6, 8, 12, 16, 24, 32, 48),
    k: int = 4096,
    n: int = 4096,
) -> dict[str, tuple[int, float]]:
    """Aggregate cycles and mean utilization across 8 imbalanced MoE experts."""
    out: dict[str, tuple[int, float]] = {}
    total_ideal = sum((b * k * n) / float(TOTAL_MACS_PER_CYCLE) for b in expert_tokens)
    for p in POLICIES:
        tot_cyc = sum(simulate_policy(p, m=b, k=k, n=n).total_cycles for b in expert_tokens)
        out[p] = (tot_cyc, 100.0 * total_ideal / float(tot_cyc))
    return out


if __name__ == "__main__":
    sweep = run_batch_sweep()
    print("=== Tall-Skinny Decode Sweep (K=4096, N=4096, 65,536 MACs/cycle) ===")
    for b in (1, 4, 16, 32, 64, 144, 256):
        row = sweep[b]
        w256 = row["fixed_256_ws"]
        o128 = row["fixed_128_os"]
        sf = row["sysflow_array_util"]
        print(
            f"B={b:3d} | Fix256-WS: {w256.total_cycles:6d} cyc ({w256.utilization_pct:5.1f}%) "
            f"| Fix128-OS: {o128.total_cycles:6d} cyc ({o128.utilization_pct:5.1f}%) "
            f"| SysFlow[{sf.dataflow_used:9s}]: {sf.total_cycles:6d} cyc ({sf.utilization_pct:5.1f}%) "
            f"| vs256WS={w256.total_cycles / sf.total_cycles:5.2f}x vs128OS={o128.total_cycles / sf.total_cycles:5.2f}x"
        )
    print("\n=== Imbalanced 8-Expert MoE Grouped GEMM (B_e in [4..48]) ===")
    moe = run_moe_grouped_gemm_benchmark()
    sf_cyc, sf_util = moe["sysflow_array_util"]
    for p, (cyc, util) in moe.items():
        print(f"  {p:24s}: {cyc:7d} cyc | util={util:5.1f}% | vs SysFlow={cyc / sf_cyc:.2f}x")
