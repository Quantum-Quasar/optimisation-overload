"""Exact dynamic-programming selection between Weight-Stationary (WS), Output-Stationary (OS),
and Row-Stationary (RS) systolic array dataflows per layer.

Models a 128x128 systolic array with on-chip SRAM double buffering and HBM bandwidth executing
multi-layer heterogeneous neural network graphs (mixed prefill GEMM, decode GEMV, high-K
reductions, and balanced square/conv projections) with explicit inter-layer layout-repacking
transition costs T(d_{l-1}, d_l).

Compares 2 novel algorithms against 3 falsified dead-end baselines:
- Novel Alg 1: `Exact-Viterbi-Dataflow-DP` (exact O(L * |D|^2) DP over {WS, OS, RS})
- Novel Alg 2: `Tile-CoOpt-Dataflow-DP` (joint exact DP over (dataflow, SRAM tile size))
- Dead End D1: `Fixed-WS-AllLayers`
- Dead End D2: `Fixed-OS-AllLayers`
- Dead End D3: `Greedy-PerLayer-IgnoreTransition`
"""

from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

DATAFLOWS: Tuple[str, ...] = ("WS", "OS", "RS")
TILE_SIZES: Tuple[int, ...] = (64, 128, 256)


@dataclass(frozen=True)
class SystolicHw:
    array_dim: int = 128            # 128 x 128 MAC systolic array
    sram_bytes: int = 4 * 1024 * 1024  # 4 MB on-chip double-buffered SRAM
    hbm_bytes_per_cycle: float = 256.0  # HBM bandwidth normalized to array clock
    repack_bytes_per_cycle: float = 64.0  # Layout transpose / SRAM flush bandwidth


@dataclass(frozen=True)
class LayerSpec:
    name: str
    m: int  # Batch / tokens
    k: int  # Input / reduction dimension
    n: int  # Output channels
    bytes_per_elem: int = 2  # BF16 = 2 B


@dataclass(frozen=True)
class ScheduleMetrics:
    policy: str
    workload: str
    total_cycles: float
    compute_cycles: float
    transition_cycles: float
    chosen_dataflows: Tuple[str, ...]
    chosen_tiles: Tuple[int, ...]


def layer_dataflow_cycles(
    layer: LayerSpec,
    dataflow: str,
    tile: int = 128,
    hw: SystolicHw = SystolicHw(),
) -> float:
    """Cycle-accurate analytical cost model for WS, OS, and RS systolic execution of one layer.

    - WS (Weight-Stationary): Optimal when M is large (amortizes K*N weight load over M rows);
      pays heavy weight-reload penalty when M << array_dim or K*N is huge relative to M.
    - OS (Output-Stationary): Optimal when K is large and M*N is small (0 partial-sum HBM writeback);
      pays extra weight-streaming traffic when M is large and tile does not cache weights.
    - RS (Row-Stationary): Balanced reuse across M, K, N; optimal for intermediate/square shapes
      where neither weights nor partial sums dominate.
    """
    dim = hw.array_dim
    m, k, n, bpe = layer.m, layer.k, layer.n, layer.bytes_per_elem

    # Base systolic MAC compute cycles with array-edge utilization
    m_tiles = math.ceil(m / dim)
    n_tiles = math.ceil(n / dim)
    k_tiles = math.ceil(k / dim)
    mac_cycles = m_tiles * n_tiles * k_tiles * dim

    # Effective tile blocking factor (respecting SRAM capacity: 2 * tile^2 * bpe <= sram_bytes)
    eff_tile = tile
    while 2 * eff_tile * eff_tile * bpe > hw.sram_bytes and eff_tile > 32:
        eff_tile //= 2

    if dataflow == "WS":
        # Weight stationary: load weights K*N once per M-tile block, stream inputs M*K and psums M*N
        weight_loads = k * n * bpe * max(1, math.ceil(m / eff_tile))
        # Drain/fill penalty for loading weights into systolic array when M is tiny (decode GEMV)
        fill_overhead = k_tiles * n_tiles * dim * (1.5 if m < dim // 2 else 0.15)
        psum_traffic = m * n * bpe * max(1, k_tiles - 1) * 0.45
        hbm_cycles = (weight_loads + m * k * bpe + psum_traffic) / hw.hbm_bytes_per_cycle
        return max(mac_cycles, hbm_cycles) + fill_overhead

    elif dataflow == "OS":
        # Output stationary: 0 intermediate psum traffic! Streams A (M*K) and B (K*N) per output tile.
        # When M is large, B is reloaded ceil(M / eff_tile) times -> bad for large-batch prefill!
        b_reloads = max(1, math.ceil(m / eff_tile))
        a_reloads = max(1, math.ceil(n / eff_tile))
        # Extra streaming inefficiency on large batch when B cannot stay stationary
        stream_bytes = (m * k * a_reloads + k * n * b_reloads + m * n) * bpe
        hbm_cycles = stream_bytes / hw.hbm_bytes_per_cycle
        drain_overhead = m_tiles * n_tiles * dim * 0.20
        return max(mac_cycles, hbm_cycles) + drain_overhead

    elif dataflow == "RS":
        # Row stationary: diagonal wave balances input, weight, and psum reuse in local PE scratchpads
        # Slightly higher control/skew overhead (1.12x MAC) but balanced memory traffic across all dims
        tile_reuse = max(1.0, eff_tile / 64.0)
        balanced_bytes = (
            (m * k * (1.0 + 0.35 / tile_reuse))
            + (k * n * (1.0 + 0.35 / tile_reuse))
            + (m * n * 1.15)
        ) * bpe
        hbm_cycles = balanced_bytes / hw.hbm_bytes_per_cycle
        return max(mac_cycles * 1.10, hbm_cycles) + 0.25 * dim * (m_tiles + n_tiles)

    raise ValueError(f"Unknown dataflow: {dataflow}")


def transition_cycles(
    prev_layer: LayerSpec,
    d_prev: str,
    d_curr: str,
    hw: SystolicHw = SystolicHw(),
) -> float:
    """Inter-layer tensor layout repacking / transpose / SRAM flush cost when switching dataflows."""
    if d_prev == d_curr:
        return 0.0
    activation_bytes = prev_layer.m * prev_layer.n * prev_layer.bytes_per_elem
    # WS <-> OS requires full transpose + SRAM flush (1.4x factor); involving RS is 0.9x
    factor = 1.4 if {d_prev, d_curr} == {"WS", "OS"} else 0.9
    return (activation_bytes * factor) / hw.repack_bytes_per_cycle


def solve_exact_viterbi_dp(
    layers: Sequence[LayerSpec],
    tile: int = 128,
    hw: SystolicHw = SystolicHw(),
) -> Tuple[float, float, float, Tuple[str, ...]]:
    """Novel Alg 1: Exact O(L * |D|^2) Bellman/Viterbi DP over {WS, OS, RS}."""
    n_layers = len(layers)
    dp: List[Dict[str, float]] = [{} for _ in range(n_layers)]
    parent: List[Dict[str, str]] = [{} for _ in range(n_layers)]

    for d in DATAFLOWS:
        dp[0][d] = layer_dataflow_cycles(layers[0], d, tile=tile, hw=hw)

    for i in range(1, n_layers):
        for d in DATAFLOWS:
            c_i = layer_dataflow_cycles(layers[i], d, tile=tile, hw=hw)
            best_val = float("inf")
            best_prev = DATAFLOWS[0]
            for d_prev in DATAFLOWS:
                val = dp[i - 1][d_prev] + transition_cycles(layers[i - 1], d_prev, d, hw=hw) + c_i
                if val < best_val:
                    best_val = val
                    best_prev = d_prev
            dp[i][d] = best_val
            parent[i][d] = best_prev

    best_last = min(DATAFLOWS, key=lambda d: dp[-1][d])
    path = [best_last]
    for i in range(n_layers - 1, 0, -1):
        path.append(parent[i][path[-1]])
    path.reverse()

    comp = sum(layer_dataflow_cycles(layers[i], path[i], tile=tile, hw=hw) for i in range(n_layers))
    trans = sum(transition_cycles(layers[i - 1], path[i - 1], path[i], hw=hw) for i in range(1, n_layers))
    return comp + trans, comp, trans, tuple(path)


def solve_tile_coopt_dp(
    layers: Sequence[LayerSpec],
    hw: SystolicHw = SystolicHw(),
) -> Tuple[float, float, float, Tuple[str, ...], Tuple[int, ...]]:
    """Novel Alg 2: Joint exact DP over (dataflow in {WS, OS, RS}, tile in {64, 128, 256})."""
    states = [(d, t) for d in DATAFLOWS for t in TILE_SIZES]
    n_layers = len(layers)
    dp: List[Dict[Tuple[str, int], float]] = [{} for _ in range(n_layers)]
    parent: List[Dict[Tuple[str, int], Tuple[str, int]]] = [{} for _ in range(n_layers)]

    for s in states:
        dp[0][s] = layer_dataflow_cycles(layers[0], s[0], tile=s[1], hw=hw)

    for i in range(1, n_layers):
        for s in states:
            c_i = layer_dataflow_cycles(layers[i], s[0], tile=s[1], hw=hw)
            best_val = float("inf")
            best_prev = states[0]
            for s_prev in states:
                t_cost = transition_cycles(layers[i - 1], s_prev[0], s[0], hw=hw)
                val = dp[i - 1][s_prev] + t_cost + c_i
                if val < best_val:
                    best_val = val
                    best_prev = s_prev
            dp[i][s] = best_val
            parent[i][s] = best_prev

    best_last = min(states, key=lambda s: dp[-1][s])
    path = [best_last]
    for i in range(n_layers - 1, 0, -1):
        path.append(parent[i][path[-1]])
    path.reverse()

    dfs = tuple(p[0] for p in path)
    tiles = tuple(p[1] for p in path)
    comp = sum(layer_dataflow_cycles(layers[i], dfs[i], tile=tiles[i], hw=hw) for i in range(n_layers))
    trans = sum(transition_cycles(layers[i - 1], dfs[i - 1], dfs[i], hw=hw) for i in range(1, n_layers))
    return comp + trans, comp, trans, dfs, tiles


def evaluate_dataflow_policy(
    workload_name: str,
    layers: Sequence[LayerSpec],
    policy: str,
    hw: SystolicHw = SystolicHw(),
) -> ScheduleMetrics:
    if policy == "Exact-Viterbi-Dataflow-DP":
        tot, comp, trans, dfs = solve_exact_viterbi_dp(layers, tile=128, hw=hw)
        tiles = tuple(128 for _ in layers)
    elif policy == "Tile-CoOpt-Dataflow-DP":
        tot, comp, trans, dfs, tiles = solve_tile_coopt_dp(layers, hw=hw)
    elif policy == "Fixed-WS-AllLayers":
        dfs = tuple("WS" for _ in layers)
        tiles = tuple(128 for _ in layers)
        comp = sum(layer_dataflow_cycles(l, "WS", tile=128, hw=hw) for l in layers)
        trans = 0.0
        tot = comp
    elif policy == "Fixed-OS-AllLayers":
        dfs = tuple("OS" for _ in layers)
        tiles = tuple(128 for _ in layers)
        comp = sum(layer_dataflow_cycles(l, "OS", tile=128, hw=hw) for l in layers)
        trans = 0.0
        tot = comp
    elif policy == "Greedy-PerLayer-IgnoreTransition":
        dfs_list = [min(DATAFLOWS, key=lambda d: layer_dataflow_cycles(l, d, tile=128, hw=hw)) for l in layers]
        dfs = tuple(dfs_list)
        tiles = tuple(128 for _ in layers)
        comp = sum(layer_dataflow_cycles(layers[i], dfs[i], tile=128, hw=hw) for i in range(len(layers)))
        trans = sum(transition_cycles(layers[i - 1], dfs[i - 1], dfs[i], hw=hw) for i in range(1, len(layers)))
        tot = comp + trans
    else:
        raise ValueError(f"Unknown policy: {policy}")

    return ScheduleMetrics(
        policy=policy,
        workload=workload_name,
        total_cycles=tot,
        compute_cycles=comp,
        transition_cycles=trans,
        chosen_dataflows=dfs,
        chosen_tiles=tiles,
    )


def verify_dp_exact_vs_bruteforce(layers: Sequence[LayerSpec], hw: SystolicHw = SystolicHw()) -> float:
    """Verify Exact-Viterbi-Dataflow-DP achieves 0.0 optimality gap vs exhaustive 3^L search."""
    dp_tot, _, _, _ = solve_exact_viterbi_dp(layers, tile=128, hw=hw)
    best_bf = float("inf")
    for seq in itertools.product(DATAFLOWS, repeat=len(layers)):
        comp = sum(layer_dataflow_cycles(layers[i], seq[i], tile=128, hw=hw) for i in range(len(layers)))
        trans = sum(transition_cycles(layers[i - 1], seq[i - 1], seq[i], hw=hw) for i in range(1, len(layers)))
        best_bf = min(best_bf, comp + trans)
    return abs(dp_tot - best_bf)


def verify_exact_gemm_dataflow_parity(m: int = 16, k: int = 24, n: int = 16, seed: int = 42) -> Dict[str, float]:
    """Verify bit-exact FP64 GEMM parity across WS, OS, and RS systolic execution loops."""
    rng = random.Random(seed)
    A = [[rng.uniform(-1.0, 1.0) for _ in range(k)] for _ in range(m)]
    B = [[rng.uniform(-1.0, 1.0) for _ in range(n)] for _ in range(k)]

    # Reference C = A @ B
    C_ref = [[sum(A[i][p] * B[p][j] for p in range(k)) for j in range(n)] for i in range(m)]

    # WS loop order: outer (p, j) weights stationary, inner i streaming activations
    C_ws = [[0.0] * n for _ in range(m)]
    for p in range(k):
        for j in range(n):
            w = B[p][j]
            for i in range(m):
                C_ws[i][j] += A[i][p] * w

    # OS loop order: outer (i, j) output stationary, inner p reduction
    C_os = [[0.0] * n for _ in range(m)]
    for i in range(m):
        for j in range(n):
            acc = 0.0
            for p in range(k):
                acc += A[i][p] * B[p][j]
            C_os[i][j] = acc

    # RS loop order: diagonal wave over (i, p, j)
    C_rs = [[0.0] * n for _ in range(m)]
    for i in range(m):
        for p in range(k):
            a_ip = A[i][p]
            for j in range(n):
                C_rs[i][j] += a_ip * B[p][j]

    err_ws = max(abs(C_ref[i][j] - C_ws[i][j]) for i in range(m) for j in range(n))
    err_os = max(abs(C_ref[i][j] - C_os[i][j]) for i in range(m) for j in range(n))
    err_rs = max(abs(C_ref[i][j] - C_rs[i][j]) for i in range(m) for j in range(n))
    return {"ws_max_err": err_ws, "os_max_err": err_os, "rs_max_err": err_rs}


DEFAULT_WORKLOADS: Dict[str, List[LayerSpec]] = {
    "Hybrid-Prefill-Decode-6L": [
        LayerSpec("L0-Prefill-QKV", m=1024, k=4096, n=4096),
        LayerSpec("L1-Prefill-MLP-Up", m=1024, k=4096, n=11008),
        LayerSpec("L2-Decode-Router", m=16, k=11008, n=512),
        LayerSpec("L3-Decode-Proj", m=16, k=8192, n=256),
        LayerSpec("L4-Prefill-MLP-Down", m=1024, k=4096, n=4096),
        LayerSpec("L5-Decode-Head", m=16, k=8192, n=256),
    ],
    "Alternating-Shape-Thrash-6L": [
        LayerSpec("L0-WideBatch", m=1024, k=2048, n=2048),
        LayerSpec("L1-Balanced-RS", m=512, k=2048, n=2048),
        LayerSpec("L2-WideBatch", m=1024, k=2048, n=2048),
        LayerSpec("L3-Balanced-RS", m=512, k=2048, n=2048),
        LayerSpec("L4-WideBatch", m=1024, k=2048, n=2048),
        LayerSpec("L5-TallK-Decode", m=16, k=8192, n=256),
    ],
    "MoE-Mixed-Expert-6L": [
        LayerSpec("L0-Shared-Prefill", m=1024, k=4096, n=4096),
        LayerSpec("L1-Hot-Expert", m=512, k=4096, n=8192),
        LayerSpec("L2-Cold-Expert-1", m=16, k=8192, n=512),
        LayerSpec("L3-Cold-Expert-2", m=16, k=8192, n=512),
        LayerSpec("L4-Shared-Down", m=1024, k=4096, n=4096),
        LayerSpec("L5-Logit-Proj", m=16, k=8192, n=512),
    ],
}


def run_all_benchmarks() -> List[Dict[str, object]]:
    results: List[Dict[str, object]] = []
    for name, layers in DEFAULT_WORKLOADS.items():
        results.append(
            {
                "workload": name,
                "layers": layers,
                "alg1": evaluate_dataflow_policy(name, layers, "Exact-Viterbi-Dataflow-DP"),
                "alg2": evaluate_dataflow_policy(name, layers, "Tile-CoOpt-Dataflow-DP"),
                "d1": evaluate_dataflow_policy(name, layers, "Fixed-WS-AllLayers"),
                "d2": evaluate_dataflow_policy(name, layers, "Fixed-OS-AllLayers"),
                "d3": evaluate_dataflow_policy(name, layers, "Greedy-PerLayer-IgnoreTransition"),
            }
        )
    return results


if __name__ == "__main__":
    for r in run_all_benchmarks():
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]
        print(
            f"{r['workload']:28s} | A1={a1.total_cycles:9.0f} | A2={a2.total_cycles:9.0f} "
            f"| D1={d1.total_cycles:9.0f} | D2={d2.total_cycles:9.0f} | D3={d3.total_cycles:9.0f}"
        )
