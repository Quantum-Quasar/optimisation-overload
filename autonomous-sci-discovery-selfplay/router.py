"""
autonomous-sci-discovery-selfplay/router.py

Novel Algorithm 2: `MultiOracle-BudgetPareto-Router`
Exact discrete concave marginal-gain allocator + continuous KKT water-filling
exascale router across heterogeneous scientific oracles:
  - Formal-Lean4 (`AsyncProof-PUCT-RAG`)
  - Bio-FlashTri (`FlashTri-DP-Chunk` + DAP-2D)
  - Mat-HubSplitBSR (`HubSplit-BSR-GraphTC` + `Fused-GraphTC-Attn`)

Also enforces Little's Law CPU Lean worker provisioning and hardware HBM/BSR
density guardrails. Pure Python + NumPy, deterministic.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from oracles import (
    BiomolecularOracleConfig,
    FormalOracleConfig,
    MaterialsOracleConfig,
)


@dataclass(frozen=True)
class OracleYieldCurve:
    """
    Concave saturating expected verified discovery yield curve for oracle k:
      Y_k(b_k) = weight * (1 - exp(-mu * q_accel * b_k))
    where:
      - weight (w_k): frontier scientific novelty weight
      - mu (mu_k): base discovery curvature per unaccelerated compute unit
      - q_accel (q_k): kernel/algorithmic throughput multiplier
    """

    name: str
    weight: float
    mu: float
    q_accel: float

    @property
    def rate(self) -> float:
        return self.mu * self.q_accel

    def yield_at(self, budget: float) -> float:
        return self.weight * (1.0 - math.exp(-self.rate * budget))

    def marginal_gain_discrete(self, budget: int) -> float:
        return self.yield_at(budget + 1) - self.yield_at(budget)

    def marginal_derivative(self, budget: float) -> float:
        return self.weight * self.rate * math.exp(-self.rate * budget)


def default_exascale_oracle_curves(
    accelerated: bool = True,
    formal_cfg: FormalOracleConfig | None = None,
    bio_cfg: BiomolecularOracleConfig | None = None,
    mat_cfg: MaterialsOracleConfig | None = None,
    unit: str = "gpu",
) -> List[OracleYieldCurve]:
    """
    Three coupled scientific discovery oracles grounded in the verified speedups
    of AsyncProof-PUCT-RAG, FlashTri-DP-Chunk, and HubSplit-BSR-GraphTC.

    Heterogeneous frontier weights and per-GPU base discovery curvatures reflect
    real exascale cost asymmetry:
      - Formal-Lean4: highest frontier novelty weight (1.80), medium base rate
      - Bio-FlashTri (N=5120): high novelty weight (1.40), heavy per-candidate cost (low mu)
      - Mat-HubSplitBSR (3D crystal GNN): fast screening (high mu), lower per-hit weight (0.55)
    """
    f_cfg = formal_cfg or FormalOracleConfig()
    b_cfg = bio_cfg or BiomolecularOracleConfig()
    m_cfg = mat_cfg or MaterialsOracleConfig()

    if accelerated:
        q_formal = f_cfg.throughput_multiplier(use_subgoal=True)
        q_bio = b_cfg.throughput_multiplier()
        q_mat = m_cfg.throughput_multiplier()
    else:
        q_formal = 1.0
        q_bio = 1.0
        q_mat = 1.0

    # Unit scaling: "gpu" for 1024-GPU KKT, "pod" for 32-pod (32 GPUs/pod) discrete allocation
    scale = 32.0 if unit == "pod" else 1.0

    return [
        OracleYieldCurve(name="Formal-Lean4", weight=1.80, mu=0.00024 * scale, q_accel=q_formal),
        OracleYieldCurve(name="Bio-FlashTri", weight=1.40, mu=0.00010 * scale, q_accel=q_bio),
        OracleYieldCurve(name="Mat-HubSplitBSR", weight=0.55, mu=0.00062 * scale, q_accel=q_mat),
    ]


def total_yield(curves: Sequence[OracleYieldCurve], alloc: Sequence[float]) -> float:
    return float(sum(c.yield_at(b) for c, b in zip(curves, alloc)))


def allocate_discrete_exact(
    curves: Sequence[OracleYieldCurve],
    total_budget: int,
) -> Tuple[List[int], float]:
    """
    Exact discrete steepest-marginal-gain allocator for separable concave objectives.
    By discrete concavity (strictly decreasing marginal gains) and swap-invariance
    (machine-checked in proofs.lean Theorem 7), greedy allocation achieves exact
    global optimality (0.00e+00 gap vs brute-force integer enumeration).
    """
    k = len(curves)
    alloc = [0] * k
    for _ in range(total_budget):
        best_idx = 0
        best_gain = curves[0].marginal_gain_discrete(alloc[0])
        for i in range(1, k):
            g = curves[i].marginal_gain_discrete(alloc[i])
            if g > best_gain:
                best_gain = g
                best_idx = i
        alloc[best_idx] += 1
    return alloc, total_yield(curves, alloc)


def allocate_discrete_bruteforce(
    curves: Sequence[OracleYieldCurve],
    total_budget: int,
) -> Tuple[List[int], float]:
    """
    Exhaustive brute-force integer enumeration over all compositions sum(b_k) = total_budget.
    Used to verify exact 0.00e+00 optimality gap of `allocate_discrete_exact`.
    """
    k = len(curves)
    best_alloc: List[int] = [0] * k
    best_val = -1.0

    if k == 3:
        for b0 in range(total_budget + 1):
            for b1 in range(total_budget - b0 + 1):
                b2 = total_budget - b0 - b1
                val = total_yield(curves, (b0, b1, b2))
                if val > best_val:
                    best_val = val
                    best_alloc = [b0, b1, b2]
        return best_alloc, best_val

    for bars in itertools.combinations(range(total_budget + k - 1), k - 1):
        prev = -1
        comp = []
        for bar in bars:
            comp.append(bar - prev - 1)
            prev = bar
        comp.append(total_budget + k - 1 - prev - 1)
        val = total_yield(curves, comp)
        if val > best_val:
            best_val = val
            best_alloc = comp
    return best_alloc, best_val


def allocate_continuous_kkt(
    curves: Sequence[OracleYieldCurve],
    total_budget: float,
    tol: float = 1e-13,
) -> Dict[str, object]:
    """
    Exact continuous KKT water-filling solver for exascale GPU clusters:
      maximize sum_k w_k (1 - exp(-r_k b_k))
      s.t. sum_k b_k = B, b_k >= 0.
    KKT condition: b_k(lambda) = max(0, (1 / r_k) * ln(w_k * r_k / lambda)).
    Solved via exact bisection on log(lambda) to < 1e-13 stationarity residual.
    """
    rates = np.array([c.rate for c in curves], dtype=np.float64)
    init_slopes = np.array([c.weight * c.rate for c in curves], dtype=np.float64)

    max_slope = float(np.max(init_slopes))
    lo_log = math.log(max_slope) - float(np.max(rates)) * total_budget - 50.0
    hi_log = math.log(max_slope)

    for _ in range(120):
        mid_log = 0.5 * (lo_log + hi_log)
        lam = math.exp(mid_log)
        b = np.maximum(0.0, np.log(init_slopes / lam) / rates)
        s = float(np.sum(b))
        if abs(s - total_budget) <= tol * max(1.0, total_budget):
            break
        if s > total_budget:
            lo_log = mid_log
        else:
            hi_log = mid_log

    lam = math.exp(0.5 * (lo_log + hi_log))
    b = np.maximum(0.0, np.log(init_slopes / lam) / rates)
    active = b > 1e-12
    active_grads = init_slopes[active] * np.exp(-rates[active] * b[active])
    kkt_residual = float(np.max(np.abs(active_grads - lam))) if np.any(active) else 0.0

    u_alloc = [total_budget / len(curves)] * len(curves)
    opt_y = total_yield(curves, b.tolist())
    uni_y = total_yield(curves, u_alloc)

    return {
        "alloc": b.tolist(),
        "fractions": (b / total_budget).tolist(),
        "lambda_kkt": lam,
        "kkt_residual": kkt_residual,
        "budget_error": abs(float(np.sum(b)) - total_budget),
        "optimal_yield": opt_y,
        "uniform_yield": uni_y,
        "yield_gain_abs": opt_y - uni_y,
        "yield_gain_pct": 100.0 * (opt_y - uni_y) / max(1e-12, uni_y),
    }


def plan_exascale_cluster_allocation(
    total_gpus: int = 1024,
    gpu_model: str = "B200",
    bio_residues: int = 5120,
    mat_block_density: float = 0.6037,
) -> Dict[str, object]:
    """
    Full MultiOracle-BudgetPareto-Router plan for an exascale GPU cluster:
      1. Solves discrete GPU slice allocation (in 32-GPU pods) for exact optimality.
      2. Provisions Little's Law Lean 4 CPU worker pool so Formal GPU utilization >= 95%.
      3. Enforces FlashTri-DP-Chunk HBM ceiling and HubSplit-BSR-GraphTC density gate.
    """
    formal_cfg = FormalOracleConfig()
    bio_cfg = BiomolecularOracleConfig(n_residues=bio_residues)
    mat_cfg = MaterialsOracleConfig()

    pod_size = 32
    n_pods = total_gpus // pod_size
    pod_curves = default_exascale_oracle_curves(
        accelerated=True, formal_cfg=formal_cfg, bio_cfg=bio_cfg, mat_cfg=mat_cfg, unit="pod"
    )

    exact_pods, exact_yield = allocate_discrete_exact(pod_curves, n_pods)
    bf_pods, bf_yield = allocate_discrete_bruteforce(pod_curves, n_pods)
    opt_gap = abs(exact_yield - bf_yield)

    uni_pods = [n_pods // 3, n_pods // 3, n_pods - 2 * (n_pods // 3)]
    uni_yield = total_yield(pod_curves, uni_pods)

    formal_gpus = exact_pods[0] * pod_size
    bio_gpus = exact_pods[1] * pod_size
    mat_gpus = exact_pods[2] * pod_size

    workers_per_formal_gpu = formal_cfg.min_cpu_workers_for_saturation()
    total_cpu_workers = formal_gpus * workers_per_formal_gpu
    formal_gpu_util = formal_cfg.async_gpu_utilization(workers_per_formal_gpu)

    flashtri_mem_gb = bio_cfg.flashtri_quadratic_memory_gb(bio_residues)
    naive_tri_mem_gb = bio_cfg.naive_autograd_total_gb(bio_residues)
    flashtri_fits = bio_cfg.fits_in_hbm(use_flashtri=True, gpu=gpu_model, n=bio_residues)
    naive_fits = bio_cfg.fits_in_hbm(use_flashtri=False, gpu=gpu_model, n=bio_residues)
    mat_kernel_mode = mat_cfg.select_kernel_mode(mat_block_density, gpu=gpu_model)

    return {
        "total_gpus": total_gpus,
        "pod_size": pod_size,
        "n_pods": n_pods,
        "exact_pods": exact_pods,
        "bruteforce_pods": bf_pods,
        "optimality_gap": opt_gap,
        "exact_yield": exact_yield,
        "uniform_yield": uni_yield,
        "pareto_gain_pct": 100.0 * (exact_yield - uni_yield) / max(1e-12, uni_yield),
        "gpu_allocation": {
            "Formal-Lean4": formal_gpus,
            "Bio-FlashTri": bio_gpus,
            "Mat-HubSplitBSR": mat_gpus,
        },
        "formal_workers_per_gpu": workers_per_formal_gpu,
        "total_lean_cpu_workers": total_cpu_workers,
        "formal_gpu_utilization": formal_gpu_util,
        "flashtri_mem_gb": flashtri_mem_gb,
        "naive_tri_mem_gb": naive_tri_mem_gb,
        "flashtri_fits_hbm": flashtri_fits,
        "naive_tri_fits_hbm": naive_fits,
        "mat_kernel_mode": mat_kernel_mode,
    }
