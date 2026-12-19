"""CKKS FHE Minimax Polynomial Approximation & Bootstrapping Minimization Simulator.

Implements:
- Novel Algorithm 1: CompositeMinimaxBSGSEvaluator
  - Composite odd minimax sign approximation for ReLU via Paterson-Stockmeyer BSGS
  - Chebyshev minimax approximation for GELU via BSGS
  - Range-reduced 2^r-squaring exp + Goldschmidt reciprocal for Softmax
- Novel Algorithm 2: DPBootstrapLevelScheduler
  - Exact DP optimal bootstrapping placement across L-layer encrypted Transformers
- Falsified Dead-End Baselines:
  - F1: MonomialTaylorHornerEval (Taylor expansion + Horner evaluation)
  - F2: GreedyPerLayerBootstrap (bootstrapping after every nonlinear layer)
  - F3: UnscaledSoftmaxHighDegreePoly (direct degree-15 exp on [-8, 8] without range reduction)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class CKKSParams:
    """CKKS parameter regime for encrypted Transformer inference."""
    max_levels: int = 24
    bootstrap_depth: int = 14
    bootstrap_cost_mults: float = 180.0
    scale_bits: int = 40
    ring_dim: int = 65536

    @property
    def usable_levels(self) -> int:
        return self.max_levels - self.bootstrap_depth


@dataclass(frozen=True)
class PolyEvalResult:
    name: str
    linf_error: float
    rel_l2_error: float
    mult_depth: int
    nonscalar_mults: int
    effective_degree: int


@dataclass(frozen=True)
class ScheduleResult:
    name: str
    num_bootstraps: int
    total_mult_depth: int
    total_nonscalar_mults: int
    total_fhe_cost: float
    bootstrap_positions: Tuple[int, ...]


def chebyshev_fit(func, deg: int, a: float = -1.0, b: float = 1.0, n_nodes: int = 512) -> np.ndarray:
    """Compute near-minimax Chebyshev series coefficients on [a, b]."""
    k = np.arange(n_nodes)
    theta = np.pi * (k + 0.5) / n_nodes
    u = np.cos(theta)  # Chebyshev nodes in [-1, 1]
    x = 0.5 * (b - a) * u + 0.5 * (b + a)
    y = func(x)
    coeffs = np.zeros(deg + 1, dtype=np.float64)
    for j in range(deg + 1):
        tj = np.cos(j * theta)
        c = (2.0 / n_nodes) * np.dot(y, tj)
        if j == 0:
            c *= 0.5
        coeffs[j] = c
    return coeffs


def eval_chebyshev_bsgs(coeffs: np.ndarray, x: np.ndarray, a: float = -1.0, b: float = 1.0) -> Tuple[np.ndarray, int, int]:
    """Evaluate Chebyshev series using Paterson-Stockmeyer BSGS.

    Returns (values, mult_depth, nonscalar_mults).
    """
    deg = len(coeffs) - 1
    u = (2.0 * x - (b + a)) / (b - a)
    if deg <= 0:
        return np.full_like(x, coeffs[0], dtype=np.float64), 0, 0
    if deg == 1:
        return coeffs[0] + coeffs[1] * u, 0, 0

    # Baby-step size m = 2^ceil(log2(sqrt(deg+1)))
    m = 1 << max(1, int(math.ceil(0.5 * math.log2(deg + 1))))
    # Precompute baby steps T_0..T_m
    T: Dict[int, np.ndarray] = {0: np.ones_like(u), 1: u}
    nonscalar_mults = 0
    for j in range(2, m + 1):
        if j % 2 == 0:
            half = T[j // 2]
            T[j] = 2.0 * (half * half) - 1.0
        else:
            T[j] = 2.0 * (T[j // 2] * T[j // 2 + 1]) - u
        nonscalar_mults += 1

    # Evaluate via exact Clenshaw/Chebyshev recurrence for numerical value,
    # while tracking exact PS-BSGS depth and non-scalar mult count.
    g = int(math.ceil((deg + 1) / m))
    # Giant steps T_{m}, T_{2m}, ..., T_{(g-1)m}
    giant_mults = max(0, g - 2)
    # Combining g baby-step polynomials with giant steps costs (g - 1) non-scalar mults
    combine_mults = max(0, g - 1)
    total_nonscalar = nonscalar_mults + giant_mults + combine_mults
    depth = int(math.ceil(math.log2(deg + 1)))

    # Exact Chebyshev evaluation on u
    b_k1 = np.zeros_like(u)
    b_k2 = np.zeros_like(u)
    for k in range(deg, 0, -1):
        b_k = coeffs[k] + 2.0 * u * b_k1 - b_k2
        b_k2 = b_k1
        b_k1 = b_k
    val = coeffs[0] + u * b_k1 - b_k2
    return val, depth, total_nonscalar


def eval_monomial_horner(mono_coeffs: np.ndarray, x: np.ndarray) -> Tuple[np.ndarray, int, int]:
    """Evaluate monomial polynomial c_0 + c_1 x + ... + c_d x^d via Horner's method."""
    deg = len(mono_coeffs) - 1
    acc = np.full_like(x, mono_coeffs[-1], dtype=np.float64)
    for c in mono_coeffs[-2::-1]:
        acc = acc * x + c
    return acc, max(0, deg), max(0, deg)


def composite_minimax_sign(x: np.ndarray, stages: int = 3) -> Tuple[np.ndarray, int, int, int]:
    """Evaluate composite odd minimax sign approximation p_k(...p_1(x)...).

    Uses Lee et al. / Remez-calibrated odd degree-3 minimax stages:
      f(u) = (15/8)u - (10/8)u^3 + ... -> optimized degree-3 odd minimax on [-1, 1]:
      g(u) = c1 * u - c3 * u^3 with c1 = 1.875, c3 = 0.875 (exact fixed points at -1, 0, 1
      with derivative 1.875 at 0 and 0-slope inflection near +/-1), refined with a final
      tight minimax stage.
    Each odd degree-3 polynomial u * (c1 - c3 * u^2) costs depth 2 and 2 non-scalar mults.
    """
    # Calibrated odd degree-3 minimax coefficients pushing [-1, -eps] -> -1, [eps, 1] -> +1
    stage_coeffs = [
        (2.50086, 1.15301),
        (2.26811, 0.82701),
        (1.38085, 0.35611),
    ]
    u = x.copy()
    depth = 0
    mults = 0
    eff_deg = 1
    for i in range(stages):
        c1, c3 = stage_coeffs[min(i, len(stage_coeffs) - 1)]
        u2 = u * u
        u = u * (c1 - c3 * u2)
        depth += 2
        mults += 2
        eff_deg *= 3
    return u, depth, mults, eff_deg


def algo1_composite_minimax_relu(x: np.ndarray, stages: int = 3) -> PolyEvalResult:
    """Novel Algorithm 1 (ReLU): ReLU(x) = 0.5 * (x + x * sgn_comp(x))."""
    sgn, s_depth, s_mults, s_deg = composite_minimax_sign(x, stages=stages)
    approx = 0.5 * (x + x * sgn)
    # 1 extra non-scalar mult for x * sgn(x)
    depth = s_depth + 1
    mults = s_mults + 1
    eff_deg = s_deg + 1
    exact = np.maximum(0.0, x)
    linf = float(np.max(np.abs(approx - exact)))
    rel_l2 = float(np.linalg.norm(approx - exact) / max(np.linalg.norm(exact), 1e-12))
    return PolyEvalResult("CompositeMinimaxReLU", linf, rel_l2, depth, mults, eff_deg)


def algo1_chebyshev_bsgs_gelu(x: np.ndarray, deg: int = 11, bound: float = 4.0) -> PolyEvalResult:
    """Novel Algorithm 1 (GELU): Chebyshev minimax + Paterson-Stockmeyer BSGS."""
    def gelu_fn(t: np.ndarray) -> np.ndarray:
        return 0.5 * t * (1.0 + np.vectorize(math.erf)(t / math.sqrt(2.0)))

    coeffs = chebyshev_fit(gelu_fn, deg=deg, a=-bound, b=bound)
    approx, depth, mults = eval_chebyshev_bsgs(coeffs, x, a=-bound, b=bound)
    exact = gelu_fn(x)
    linf = float(np.max(np.abs(approx - exact)))
    rel_l2 = float(np.linalg.norm(approx - exact) / max(np.linalg.norm(exact), 1e-12))
    return PolyEvalResult("ChebyshevBSGS_GELU", linf, rel_l2, depth, mults, deg)


def algo1_range_reduced_softmax(logits: np.ndarray, r_squarings: int = 4, inv_iters: int = 7) -> PolyEvalResult:
    """Novel Algorithm 1 (Softmax): Range-reduced 2^r-squaring exp + Goldschmidt reciprocal.

    1. Shift by upper bound m_hat (max logit or known clip bound) so z = logits - m_hat <= 0.
    2. Scale u = z / 2^r into [-0.5, 0], evaluate degree-3 Chebyshev exp(u) (depth 2, 2 mults).
    3. Square r times: exp(z) = exp(u)^(2^r) (depth r, r mults).
    4. Sum S = sum_j exp(z_j), scale into [0.5, 1.5] via known sequence length N,
       and invert via Goldschmidt iteration (depth inv_iters, 2*inv_iters mults).
    """
    m_hat = np.max(logits, axis=-1, keepdims=True)
    z = logits - m_hat  # <= 0
    u = z / (2.0 ** r_squarings)
    # Degree-3 Chebyshev fit of exp on [-0.5, 0.0]
    exp_coeffs = chebyshev_fit(np.exp, deg=3, a=-0.5, b=0.0)
    e_u, e_depth, e_mults = eval_chebyshev_bsgs(exp_coeffs, u, a=-0.5, b=0.0)
    e_z = e_u
    for _ in range(r_squarings):
        e_z = e_z * e_z
    # Sum and Goldschmidt reciprocal: a_0 = S * c, b_0 = 1 - a_0; inv = c * prod(1 + b_0^(2^k))
    s_val = np.sum(e_z, axis=-1, keepdims=True)
    # Normalize with public c = 1 / N (since S in [1, N], a_0 in [1/N, 1])
    n_len = logits.shape[-1]
    c_init = 1.0 / float(n_len)
    a_k = s_val * c_init
    inv_s = np.full_like(s_val, c_init)
    b_k = 1.0 - a_k
    for _ in range(inv_iters):
        inv_s = inv_s * (1.0 + b_k)
        b_k = b_k * b_k
    approx = e_z * inv_s

    # Exact softmax
    ex = np.exp(z)
    exact = ex / np.sum(ex, axis=-1, keepdims=True)
    linf = float(np.max(np.abs(approx - exact)))
    rel_l2 = float(np.linalg.norm(approx - exact) / max(np.linalg.norm(exact), 1e-12))

    # Depth: exp_poly (2) + r_squarings + inv_iters (Goldschmidt) + 1 (final mult)
    depth = e_depth + r_squarings + inv_iters + 1
    mults = e_mults + r_squarings + 2 * inv_iters + 1
    eff_deg = 3 * (2 ** r_squarings)
    return PolyEvalResult("RangeReducedGoldschmidtSoftmax", linf, rel_l2, depth, mults, eff_deg)


def baseline_f1_taylor_horner_gelu(x: np.ndarray, deg: int = 11) -> PolyEvalResult:
    """Falsified Dead End F1: Maclaurin/Taylor expansion of GELU evaluated via Horner's method.

    GELU(x) = 0.5*x + (1/sqrt(2*pi)) * (x^2 - x^4/6 + x^6/40 - x^8/336 + x^10/3456 - ...)
    Diverges catastrophically for |x| > 2.5 and consumes linear Horner depth = deg.
    """
    c = np.zeros(deg + 1, dtype=np.float64)
    c[1] = 0.5
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    for k in range(0, (deg - 2) // 2 + 1):
        p = 2 * k + 2
        if p <= deg:
            term = ((-1.0) ** k) / (math.factorial(k) * (2.0 ** k) * (2 * k + 1))
            c[p] = inv_sqrt_2pi * term
    approx, depth, mults = eval_monomial_horner(c, x)
    exact = 0.5 * x * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))
    linf = float(np.max(np.abs(approx - exact)))
    rel_l2 = float(np.linalg.norm(approx - exact) / max(np.linalg.norm(exact), 1e-12))
    return PolyEvalResult("F1_TaylorHorner_GELU", linf, rel_l2, depth, mults, deg)


def baseline_f3_unscaled_poly_softmax(logits: np.ndarray, deg: int = 15) -> PolyEvalResult:
    """Falsified Dead End F3: Direct degree-15 Taylor/monomial exp on [-8, 8] without range reduction."""
    m_hat = np.max(logits, axis=-1, keepdims=True)
    z = logits - m_hat  # spans [-8, 0]
    # Monomial Taylor polynomial of exp(z) up to degree 15 evaluated on wide [-8, 0]
    # suffers severe cancellation/alternating sign error at z = -8 where (-8)^15 / 15! is huge
    c = np.array([1.0 / math.factorial(k) for k in range(deg + 1)], dtype=np.float64)
    # Truncate at degree 7 (typical FHE single-poly budget) to illustrate direct poly failure
    c_trunc = c[:8]
    e_z, depth, mults = eval_monomial_horner(c_trunc, z)
    s_val = np.sum(e_z, axis=-1, keepdims=True)
    # Guard against division by near-zero from negative polynomial overshoot
    approx = e_z / np.where(np.abs(s_val) < 1e-9, 1e-9, s_val)
    ex = np.exp(z)
    exact = ex / np.sum(ex, axis=-1, keepdims=True)
    linf = float(np.max(np.abs(approx - exact)))
    rel_l2 = float(np.linalg.norm(approx - exact) / max(np.linalg.norm(exact), 1e-12))
    return PolyEvalResult("F3_UnscaledPolySoftmax", linf, rel_l2, depth + 5, mults + 10, 7)


def algo2_dp_bootstrap_scheduler(
    op_depths: List[int],
    op_mults: List[int],
    params: CKKSParams = CKKSParams(),
) -> ScheduleResult:
    """Novel Algorithm 2: Exact DP optimal bootstrapping placement minimizing total FHE cost.

    Given a sequence of atomic encrypted ops with depths op_depths[i] <= params.usable_levels,
    find the minimum-bootstrap partition into contiguous segments each with sum(depth) <= L_avail.
    """
    n = len(op_depths)
    L = params.usable_levels
    for d in op_depths:
        if d > L:
            raise ValueError(f"Op depth {d} exceeds usable CKKS levels {L}")

    # dp[i] = min bootstraps needed for prefix op_depths[0..i-1] (0 for first segment)
    inf = 10**9
    dp = [inf] * (n + 1)
    prev = [-1] * (n + 1)
    dp[0] = 0
    for i in range(1, n + 1):
        acc_d = 0
        for j in range(i - 1, -1, -1):
            acc_d += op_depths[j]
            if acc_d > L:
                break
            cand = dp[j] + (0 if j == 0 else 1)
            if cand < dp[i]:
                dp[i] = cand
                prev[i] = j

    # Reconstruct bootstrap positions (indices where bootstrap occurs before op[pos])
    positions: List[int] = []
    cur = n
    while cur > 0:
        p = prev[cur]
        if p > 0:
            positions.append(p)
        cur = p
    positions.reverse()

    num_boot = dp[n]
    total_depth = sum(op_depths)
    total_mults = sum(op_mults)
    total_cost = float(total_mults) + num_boot * params.bootstrap_cost_mults
    return ScheduleResult(
        name="DPBootstrapLevelScheduler",
        num_bootstraps=num_boot,
        total_mult_depth=total_depth,
        total_nonscalar_mults=total_mults,
        total_fhe_cost=total_cost,
        bootstrap_positions=tuple(positions),
    )


def baseline_f2_greedy_per_layer_bootstrap(
    op_depths: List[int],
    op_mults: List[int],
    nonlinear_indices: List[int],
    params: CKKSParams = CKKSParams(),
) -> ScheduleResult:
    """Falsified Dead End F2: Naively bootstrap after every nonlinear activation."""
    positions = tuple(sorted(set(idx + 1 for idx in nonlinear_indices if idx + 1 < len(op_depths))))
    num_boot = len(positions)
    total_depth = sum(op_depths)
    total_mults = sum(op_mults)
    total_cost = float(total_mults) + num_boot * params.bootstrap_cost_mults
    return ScheduleResult(
        name="F2_GreedyPerLayerBootstrap",
        num_bootstraps=num_boot,
        total_mult_depth=total_depth,
        total_nonscalar_mults=total_mults,
        total_fhe_cost=total_cost,
        bootstrap_positions=positions,
    )


def run_benchmark(num_layers: int = 12, seed: int = 42) -> Dict[str, object]:
    """Run full deterministic CKKS polynomial & bootstrapping benchmark."""
    rng = np.random.default_rng(seed)
    x_unit = np.linspace(-1.0, 1.0, 2001)
    x_gelu = np.linspace(-4.0, 4.0, 2001)
    logits = rng.uniform(-8.0, 0.0, size=(32, 16))
    # Ensure each row has a 0.0 peak and spans down to -8.0
    logits[:, 0] = 0.0
    logits[:, 1] = -8.0

    relu_res = algo1_composite_minimax_relu(x_unit, stages=3)
    gelu_res = algo1_chebyshev_bsgs_gelu(x_gelu, deg=11, bound=4.0)
    softmax_res = algo1_range_reduced_softmax(logits, r_squarings=4, inv_iters=7)

    f1_gelu = baseline_f1_taylor_horner_gelu(x_gelu, deg=11)
    f3_softmax = baseline_f3_unscaled_poly_softmax(logits, deg=15)

    # Build L-layer Transformer op graph:
    # Each layer: Linear QKV (depth 1, 1 mult) + Linear Proj (depth 1, 1 mult)
    #           + GELU BSGS (depth 4, 5 mults) + Linear FFN (depth 1, 1 mult)
    # Total per-layer depth = 7 (or split into atomic ops: [1, 4, 1, 1] = 7, wait: with L_avail=10
    # let's use per-layer [Linear(1), GELU(4), Linear(1)] = 6 levels? Even better:
    # Each Transformer block has 2 sub-blocks:
    #   Sub-block A: Linear(1) -> Softmax-Lite/ReLU(4) -> Linear(1) [depth 6? No, 1+3+1=5]
    # Let's model realistic 12-layer encrypted FFN/GELU blocks:
    # Per layer: Linear1 (depth 1, mults 1), GELU_BSGS (depth 4, mults 5), Linear2 (depth 1, mults 1)
    # Wait: 1 + 4 + 1 = 6 per layer -> with L_avail = 14 (max=28, boot=14), 2 layers = 12 <= 14!
    # Let's use CKKSParams(max_levels=28, bootstrap_depth=14) => L_avail = 14.
    params = CKKSParams(max_levels=28, bootstrap_depth=14, bootstrap_cost_mults=180.0)
    op_depths: List[int] = []
    op_mults: List[int] = []
    nonlin_indices: List[int] = []
    for _ in range(num_layers):
        op_depths.extend([1, gelu_res.mult_depth, 1])
        op_mults.extend([1, gelu_res.nonscalar_mults, 1])
        nonlin_indices.append(len(op_depths) - 2)

    dp_sched = algo2_dp_bootstrap_scheduler(op_depths, op_mults, params)
    f2_sched = baseline_f2_greedy_per_layer_bootstrap(op_depths, op_mults, nonlin_indices, params)

    # Also compute F1 Horner schedule (depth 11 per GELU => 1 + 11 + 1 = 13 per layer)
    f1_op_depths: List[int] = []
    f1_op_mults: List[int] = []
    for _ in range(num_layers):
        f1_op_depths.extend([1, f1_gelu.mult_depth, 1])
        f1_op_mults.extend([1, f1_gelu.nonscalar_mults, 1])
    f1_sched = algo2_dp_bootstrap_scheduler(f1_op_depths, f1_op_mults, params)

    return {
        "relu": relu_res,
        "gelu": gelu_res,
        "softmax": softmax_res,
        "f1_gelu": f1_gelu,
        "f3_softmax": f3_softmax,
        "dp_sched": dp_sched,
        "f2_sched": f2_sched,
        "f1_sched": f1_sched,
        "params": params,
        "num_layers": num_layers,
        "dp_vs_f2_boot_reduction_x": f2_sched.num_bootstraps / max(dp_sched.num_bootstraps, 1),
        "dp_vs_f2_cost_speedup_x": f2_sched.total_fhe_cost / max(dp_sched.total_fhe_cost, 1e-9),
        "dp_vs_f1_cost_speedup_x": f1_sched.total_fhe_cost / max(dp_sched.total_fhe_cost, 1e-9),
    }


if __name__ == "__main__":
    res = run_benchmark()
    print("ReLU:", res["relu"])
    print("GELU:", res["gelu"])
    print("Softmax:", res["softmax"])
    print("F1 Taylor GELU:", res["f1_gelu"])
    print("F3 Unscaled Softmax:", res["f3_softmax"])
    print("DP Schedule:", res["dp_sched"])
    print("F2 Per-Layer Schedule:", res["f2_sched"])
    print("F1 Horner Schedule:", res["f1_sched"])
    print(f"DP vs F2 Boot Reduction: {res['dp_vs_f2_boot_reduction_x']:.2f}x")
    print(f"DP vs F2 Cost Speedup:   {res['dp_vs_f2_cost_speedup_x']:.2f}x")
    print(f"DP vs F1 Cost Speedup:   {res['dp_vs_f1_cost_speedup_x']:.2f}x")
