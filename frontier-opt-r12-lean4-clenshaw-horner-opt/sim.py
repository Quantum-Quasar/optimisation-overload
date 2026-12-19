"""Horner's Method & Estrin's O(log n) Parallel-Depth Polynomial Evaluation.

Implements:
  1. Naive monomial power-by-power evaluation (`n(n+1)/2` multiplications)
  2. Horner's method (`n` multiplications, serial `n`-FMA dependency chain)
  3. Estrin's pairwise binary-tree evaluation (`O(log2 n)` critical-path FMA depth)
  4. Superscalar out-of-order FMA pipeline simulator (4-cycle FMA latency, 2-wide issue)
     scheduling the exact dependency DAG of Horner vs Estrin
  5. Exact integer & FP64 accuracy + 100,000-point vectorized throughput benchmarks
     for degrees n = 8, 16, 32, 64.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Exact Integer & Vectorized Floating-Point Polynomial Evaluators
# ---------------------------------------------------------------------------

def naive_poly_int(coeffs: Sequence[int], x: int) -> int:
    """Exact arbitrary-precision integer naive monomial evaluation: sum c_k * x^k."""
    acc = 0
    for k, c in enumerate(coeffs):
        xp = 1
        for _ in range(k):
            xp *= x
        acc += c * xp
    return acc


def horner_poly_int(coeffs: Sequence[int], x: int) -> int:
    """Exact arbitrary-precision integer Horner evaluation."""
    acc = 0
    for c in reversed(coeffs):
        acc = acc * x + c
    return acc


def estrin_poly_int(coeffs: Sequence[int], x: int) -> int:
    """Exact arbitrary-precision integer Estrin pairwise-tree evaluation."""
    if not coeffs:
        return 0
    cur = list(coeffs)
    xp = x
    while len(cur) > 1:
        nxt: List[int] = []
        i = 0
        n = len(cur)
        while i + 1 < n:
            nxt.append(cur[i] + cur[i + 1] * xp)
            i += 2
        if i < n:
            nxt.append(cur[i])
        cur = nxt
        xp = xp * xp
    return cur[0]


def naive_poly_vec(coeffs: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Naive power-by-power vectorized FP64 polynomial evaluation (`n(n+1)/2` mults)."""
    out = np.zeros_like(x, dtype=np.float64)
    if len(coeffs) == 0:
        return out
    out += coeffs[0]
    for k in range(1, len(coeffs)):
        xp = x.copy()
        for _ in range(k - 1):
            xp = xp * x
        out = out + coeffs[k] * xp
    return out


def horner_poly_vec(coeffs: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Horner's method vectorized FP64 evaluation (`n` FMAs, serial depth `n`)."""
    out = np.zeros_like(x, dtype=np.float64)
    if len(coeffs) == 0:
        return out
    out[:] = coeffs[-1]
    for c in coeffs[-2::-1]:
        out = out * x + c
    return out


def estrin_poly_vec(coeffs: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Estrin's parallel binary-tree vectorized FP64 evaluation (`O(log2 n)` FMA depth)."""
    if len(coeffs) == 0:
        return np.zeros_like(x, dtype=np.float64)
    if len(coeffs) == 1:
        return np.full_like(x, coeffs[0], dtype=np.float64)

    # First level uses scalar coefficients directly with x
    cur: List[np.ndarray] = []
    n = len(coeffs)
    i = 0
    while i + 1 < n:
        cur.append(coeffs[i] + coeffs[i + 1] * x)
        i += 2
    if i < n:
        cur.append(np.full_like(x, coeffs[i], dtype=np.float64))

    xp = x * x
    while len(cur) > 1:
        nxt: List[np.ndarray] = []
        j = 0
        m = len(cur)
        while j + 1 < m:
            nxt.append(cur[j] + cur[j + 1] * xp)
            j += 2
        if j < m:
            nxt.append(cur[j])
        cur = nxt
        if len(cur) > 1:
            xp = xp * xp
    return cur[0]


# ---------------------------------------------------------------------------
# Multiplication Counts & Superscalar FMA Pipeline Simulator
# ---------------------------------------------------------------------------

def naive_mult_count(degree: int) -> int:
    """Exact multiplication count for naive power-by-power evaluation: n(n+1)/2."""
    return degree * (degree + 1) // 2


def horner_mult_count(degree: int) -> int:
    """Exact multiplication count for Horner's method: n."""
    return degree


def estrin_tree_depth(degree: int) -> int:
    """Exact critical-path FMA depth of Estrin's tree for degree `n` (`n+1` coeffs)."""
    L = degree + 1
    depth = 0
    while L > 1:
        L = (L + 1) // 2
        depth += 1
    return depth


@dataclass
class DagNode:
    node_id: int
    deps: Tuple[int, ...]
    latency: int


def build_horner_dag(degree: int, fma_latency: int = 4) -> List[DagNode]:
    """Build exact serial FMA dependency DAG for degree-`n` Horner evaluation."""
    nodes: List[DagNode] = []
    for k in range(degree):
        deps = (k - 1,) if k > 0 else ()
        nodes.append(DagNode(node_id=k, deps=deps, latency=fma_latency))
    return nodes


def build_estrin_dag(degree: int, fma_latency: int = 4) -> List[DagNode]:
    """Build exact parallel FMA + power-squaring dependency DAG for Estrin evaluation."""
    nodes: List[DagNode] = []
    next_id = 0
    # Track node_id producing each active coefficient (-1 means constant input, ready at cycle 0)
    cur_ids: List[int] = [-1] * (degree + 1)
    # x^1 is ready at cycle 0 (-1); x^(2^level) is computed by squaring previous power in parallel
    xp_id = -1

    while len(cur_ids) > 1:
        nxt_ids: List[int] = []
        i = 0
        m = len(cur_ids)
        while i + 1 < m:
            deps_list = [d for d in (cur_ids[i], cur_ids[i + 1], xp_id) if d >= 0]
            nid = next_id
            next_id += 1
            nodes.append(DagNode(node_id=nid, deps=tuple(deps_list), latency=fma_latency))
            nxt_ids.append(nid)
            i += 2
        if i < m:
            nxt_ids.append(cur_ids[i])
        cur_ids = nxt_ids
        if len(cur_ids) > 1:
            sq_deps = (xp_id,) if xp_id >= 0 else ()
            xp_id = next_id
            next_id += 1
            nodes.append(DagNode(node_id=xp_id, deps=sq_deps, latency=fma_latency))
    return nodes


def simulate_superscalar_pipeline(
    dag: List[DagNode], issue_width: int = 2
) -> Dict[str, int]:
    """Cycle-accurate list scheduler for an `issue_width`-wide superscalar FMA pipeline."""
    if not dag:
        return {"total_cycles": 0, "critical_path_cycles": 0, "total_ops": 0}

    n = len(dag)
    ready_at: Dict[int, int] = {}
    issued: set[int] = set()
    cycle = 0

    # Also compute theoretical infinite-width critical path
    cp: Dict[int, int] = {}
    for node in dag:
        start = max((cp[d] for d in node.deps), default=0)
        cp[node.node_id] = start + node.latency
    critical_path = max(cp.values(), default=0)

    while len(issued) < n:
        # Find all unissued instructions whose dependencies have completed by `cycle`
        runnable = [
            node
            for node in dag
            if node.node_id not in issued
            and all(d in ready_at and ready_at[d] <= cycle for d in node.deps)
        ]
        if runnable:
            for node in runnable[:issue_width]:
                issued.add(node.node_id)
                ready_at[node.node_id] = cycle + node.latency
            cycle += 1
        else:
            # Advance directly to earliest dependency completion cycle
            next_c = min(
                ready_at[d]
                for node in dag
                if node.node_id not in issued
                for d in node.deps
                if d in ready_at and ready_at[d] > cycle
            )
            cycle = next_c

    total_cycles = max(ready_at.values(), default=0)
    return {
        "total_cycles": total_cycles,
        "critical_path_cycles": critical_path,
        "total_ops": n,
    }


# ---------------------------------------------------------------------------
# Benchmark Runner
# ---------------------------------------------------------------------------

@dataclass
class DegreeBenchmark:
    degree: int
    naive_mults: int
    horner_mults: int
    mult_reduction: float
    horner_depth: int
    estrin_depth: int
    horner_cycles: int
    estrin_cycles: int
    ilp_speedup: float
    int_exact_match: bool
    float_horner_vs_naive_err: float
    float_estrin_vs_horner_err: float
    naive_time_ms: float
    horner_time_ms: float
    estrin_time_ms: float


def run_degree_benchmark(
    degree: int,
    num_points: int = 100_000,
    fma_latency: int = 4,
    issue_width: int = 2,
    seed: int = 42,
) -> DegreeBenchmark:
    rng = np.random.default_rng(seed + degree)
    # Well-conditioned bounded coefficients on x in [-0.75, 0.75] for FP64 stability
    coeffs_f = rng.uniform(-0.5, 0.5, size=degree + 1) / np.sqrt(degree + 1)
    x_f = rng.uniform(-0.75, 0.75, size=num_points)

    # Exact integer equivalence test
    coeffs_i = [int(v) for v in rng.integers(-5, 6, size=degree + 1)]
    int_ok = all(
        naive_poly_int(coeffs_i, xv) == horner_poly_int(coeffs_i, xv) == estrin_poly_int(coeffs_i, xv)
        for xv in (-3, -1, 0, 1, 2, 3)
    )

    t0 = time.perf_counter()
    y_naive = naive_poly_vec(coeffs_f, x_f)
    t_naive = (time.perf_counter() - t0) * 1e3

    t0 = time.perf_counter()
    y_horner = horner_poly_vec(coeffs_f, x_f)
    t_horner = (time.perf_counter() - t0) * 1e3

    t0 = time.perf_counter()
    y_estrin = estrin_poly_vec(coeffs_f, x_f)
    t_estrin = (time.perf_counter() - t0) * 1e3

    h_pipe = simulate_superscalar_pipeline(build_horner_dag(degree, fma_latency), issue_width)
    e_pipe = simulate_superscalar_pipeline(build_estrin_dag(degree, fma_latency), issue_width)

    nm = naive_mult_count(degree)
    hm = horner_mult_count(degree)

    return DegreeBenchmark(
        degree=degree,
        naive_mults=nm,
        horner_mults=hm,
        mult_reduction=nm / max(hm, 1),
        horner_depth=degree,
        estrin_depth=estrin_tree_depth(degree),
        horner_cycles=h_pipe["total_cycles"],
        estrin_cycles=e_pipe["total_cycles"],
        ilp_speedup=h_pipe["total_cycles"] / max(e_pipe["total_cycles"], 1),
        int_exact_match=int_ok,
        float_horner_vs_naive_err=float(np.max(np.abs(y_horner - y_naive))),
        float_estrin_vs_horner_err=float(np.max(np.abs(y_estrin - y_horner))),
        naive_time_ms=t_naive,
        horner_time_ms=t_horner,
        estrin_time_ms=t_estrin,
    )


def main() -> None:
    print("=== Horner & Estrin Polynomial Optimization Benchmarks (100k pts, 4-cyc FMA, 2-wide) ===")
    print(
        f"{'Deg':>4} {'NaiveM':>7} {'HornerM':>8} {'MultCut':>8} "
        f"{'H-Cyc':>6} {'E-Cyc':>6} {'ILP Spd':>8} {'FloatErr':>10} {'NaiveMs':>8} {'HornMs':>8} {'EstrMs':>8}"
    )
    for deg in (8, 16, 32, 64):
        b = run_degree_benchmark(deg, num_points=100_000, fma_latency=4, issue_width=2)
        print(
            f"{b.degree:>4d} {b.naive_mults:>7d} {b.horner_mults:>8d} {b.mult_reduction:>7.2f}x "
            f"{b.horner_cycles:>6d} {b.estrin_cycles:>6d} {b.ilp_speedup:>7.2f}x "
            f"{b.float_estrin_vs_horner_err:>10.2e} {b.naive_time_ms:>8.2f} {b.horner_time_ms:>8.2f} {b.estrin_time_ms:>8.2f}"
        )


if __name__ == "__main__":
    main()
