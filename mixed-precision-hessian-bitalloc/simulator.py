"""Layer-Wise & Channel-Wise Optimal Mixed-Precision Bit Allocation (2/3/4/6/8-bit)
via Exact Hutchinson Trace Hessian Multiple-Choice Knapsack DP.

Implements:
- Exact Hessian trace, Rademacher Hutchinson, Hutch++ deflated trace, and Gaussian Hutchinson
- Novel Algorithm 1: Exact-Hutchinson-Knapsack-DP (layer-wise exact MCKP DP over {2,3,4,6,8}-bit)
- Novel Algorithm 2: ChannelGroup-Pareto-MCKP (two-level channel-group exact MCKP DP)
- Dead End D1: Uniform-4Bit-Allocation (homogeneous 4-bit baseline)
- Dead End D2: Greedy-Ratio-BitAlloc (greedy marginal gain-per-bit heuristic, provably suboptimal)
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Dict, List, Tuple
import numpy as np

BIT_CHOICES = (2, 3, 4, 6, 8)


def hutchinson_rademacher_trace(h_mat: np.ndarray, n_probes: int, rng: np.random.Generator) -> float:
    """Rademacher Hutchinson trace estimator: E[z^T H z] = Tr(H), 0 diagonal variance."""
    n = h_mat.shape[0]
    z = rng.choice([-1.0, 1.0], size=(n, n_probes))
    hz = h_mat @ z
    return float(np.mean(np.sum(z * hz, axis=0)))


def hutchinson_gaussian_trace(h_mat: np.ndarray, n_probes: int, rng: np.random.Generator) -> float:
    """Gaussian Hutchinson trace estimator: suffers extra 2 * sum_i H_ii^2 diagonal variance."""
    n = h_mat.shape[0]
    z = rng.standard_normal((n, n_probes))
    hz = h_mat @ z
    return float(np.mean(np.sum(z * hz, axis=0)))


def hutch_plus_plus_trace(h_mat: np.ndarray, n_probes: int, rng: np.random.Generator) -> float:
    """Hutch++ variance-reduced trace estimator (O(1/m) error on spiked Hessians)."""
    n = h_mat.shape[0]
    m_sub = max(1, n_probes // 3)
    m_rem = max(1, n_probes - 2 * m_sub)
    s = rng.choice([-1.0, 1.0], size=(n, m_sub))
    q, _ = np.linalg.qr(h_mat @ s, mode="reduced")
    # Exact trace on top subspace Q
    tr_top = float(np.trace(q.T @ (h_mat @ q)))
    # Rademacher Hutchinson on orthogonal complement (I - QQ^T) H (I - QQ^T)
    g = rng.choice([-1.0, 1.0], size=(n, m_rem))
    g_proj = g - q @ (q.T @ g)
    hg = h_mat @ g_proj
    tr_res = float(np.mean(np.sum(g_proj * hg, axis=0)))
    return tr_top + tr_res


def quantization_mse_factor(bits: int) -> float:
    """Uniform quantizer distortion factor proportional to 2^(-2*b) (exact 4x drop per bit)."""
    return 4.0 ** (-bits)


@dataclass
class LayerSpec:
    name: str
    size_units: int  # Parameter count in discrete units (e.g., millions of params)
    hessian_trace: float
    channel_traces: Tuple[float, ...]  # Per-channel-group Hessian traces summing to hessian_trace


def build_transformer_hessian_workload(n_layers: int = 12, groups_per_layer: int = 4) -> List[LayerSpec]:
    """Build realistic heterogeneous transformer workload (Attention + FFN layers with channel skew)."""
    layers: List[LayerSpec] = []
    # Channel-group Hessian skew: 1 outlier channel group carries 76% of the layer's Hessian trace
    skew = np.array([0.76, 0.14, 0.06, 0.04], dtype=np.float64)
    if groups_per_layer != 4:
        skew = np.geomspace(1.0, 0.05, groups_per_layer)
        skew /= np.sum(skew)

    for idx in range(n_layers):
        # First & last layers + Attention QKV/O have high Hessian trace, small size (1-2 units);
        # Middle FFN layers have low Hessian trace, large size (3-4 units).
        if idx in (0, n_layers - 1):
            size_u = 2
            tr = 120.0 if idx == 0 else 95.0
        elif idx % 2 == 0:
            # Attention projection
            size_u = 1
            tr = 35.0 + 15.0 * ((idx % 3) == 0)
        else:
            # FFN up/down projection (3x larger, much flatter Hessian)
            size_u = 3
            tr = 3.5 + 1.5 * ((idx % 4) == 1)
        ch_tr = tuple(float(tr * s) for s in skew)
        layers.append(LayerSpec(name=f"L{idx:02d}", size_units=size_u, hessian_trace=tr, channel_traces=ch_tr))
    return layers


def solve_mckp_exact_dp(
    item_sizes: List[int],
    item_costs: List[List[float]],
    bit_choices: Tuple[int, ...] = BIT_CHOICES,
    budget_bit_units: int = 0,
) -> Tuple[float, List[int]]:
    """Novel Algorithm 1 & 2 core: Exact Multiple-Choice Knapsack DP.

    Minimizes sum_i item_costs[i][choice_i] subject to sum_i item_sizes[i] * bit_choices[choice_i] <= budget.
    """
    n_items = len(item_sizes)
    inf = 1e30
    dp = np.full(budget_bit_units + 1, inf, dtype=np.float64)
    dp[0] = 0.0
    back_choice = np.full((n_items, budget_bit_units + 1), -1, dtype=np.int64)
    back_prev_b = np.full((n_items, budget_bit_units + 1), -1, dtype=np.int64)

    for i in range(n_items):
        sz = item_sizes[i]
        costs_i = item_costs[i]
        new_dp = np.full(budget_bit_units + 1, inf, dtype=np.float64)
        for c_idx, b in enumerate(bit_choices):
            w = sz * b
            cost_val = costs_i[c_idx]
            if w > budget_bit_units:
                continue
            cand = dp[: budget_bit_units + 1 - w] + cost_val
            target_slice = new_dp[w:]
            better = cand < target_slice
            if np.any(better):
                idxs = np.nonzero(better)[0] + w
                new_dp[idxs] = cand[better]
                back_choice[i, idxs] = c_idx
                back_prev_b[i, idxs] = idxs - w
        dp = new_dp

    best_b = int(np.argmin(dp))
    best_cost = float(dp[best_b])
    if best_cost >= inf * 0.5:
        raise ValueError("Budget infeasible for minimum bit-width")

    chosen_bits = [0] * n_items
    cur_b = best_b
    for i in range(n_items - 1, -1, -1):
        c_idx = int(back_choice[i, cur_b])
        chosen_bits[i] = bit_choices[c_idx]
        cur_b = int(back_prev_b[i, cur_b])
    return best_cost, chosen_bits


def solve_mckp_bruteforce(
    item_sizes: List[int],
    item_costs: List[List[float]],
    bit_choices: Tuple[int, ...] = BIT_CHOICES,
    budget_bit_units: int = 0,
) -> Tuple[float, List[int]]:
    """Exact exhaustive enumeration for small N <= 7 to certify 0.0 optimality gap of DP."""
    best_cost = 1e30
    best_bits: List[int] = []
    n_items = len(item_sizes)
    for combo in product(range(len(bit_choices)), repeat=n_items):
        used = sum(item_sizes[i] * bit_choices[combo[i]] for i in range(n_items))
        if used <= budget_bit_units:
            cost = sum(item_costs[i][combo[i]] for i in range(n_items))
            if cost < best_cost:
                best_cost = cost
                best_bits = [bit_choices[c] for c in combo]
    return best_cost, best_bits


def solve_greedy_ratio(
    item_sizes: List[int],
    item_costs: List[List[float]],
    bit_choices: Tuple[int, ...] = BIT_CHOICES,
    budget_bit_units: int = 0,
) -> Tuple[float, List[int]]:
    """Dead End D2: Greedy marginal perturbation-reduction-per-bit upgrade heuristic."""
    n_items = len(item_sizes)
    choice_idx = [0] * n_items
    used = sum(item_sizes[i] * bit_choices[0] for i in range(n_items))
    if used > budget_bit_units:
        raise ValueError("Budget infeasible")

    while True:
        best_ratio = -1.0
        best_move = None
        for i in range(n_items):
            cur = choice_idx[i]
            if cur + 1 >= len(bit_choices):
                continue
            nxt = cur + 1
            delta_b = item_sizes[i] * (bit_choices[nxt] - bit_choices[cur])
            if used + delta_b > budget_bit_units:
                continue
            delta_loss = item_costs[i][cur] - item_costs[i][nxt]
            ratio = delta_loss / float(delta_b)
            if ratio > best_ratio:
                best_ratio = ratio
                best_move = (i, nxt, delta_b)
        if best_move is None:
            break
        i, nxt, delta_b = best_move
        choice_idx[i] = nxt
        used += delta_b

    total_cost = sum(item_costs[i][choice_idx[i]] for i in range(n_items))
    return float(total_cost), [bit_choices[c] for c in choice_idx]


def evaluate_bit_allocation_methods(
    layers: List[LayerSpec],
    avg_bits: float = 4.0,
) -> Dict[str, Tuple[float, float]]:
    """Compare Uniform-4b, Greedy-Ratio, Layer-Wise Exact MCKP DP, and Channel-Group Exact MCKP DP."""
    total_units = sum(l.size_units for l in layers)
    layer_budget = int(round(total_units * avg_bits))

    # Layer-wise problem: cost(i, b) = 0.5 * Tr(H_i) * 4^(-b)
    l_sizes = [l.size_units for l in layers]
    l_costs = [[0.5 * l.hessian_trace * quantization_mse_factor(b) for b in BIT_CHOICES] for l in layers]

    uniform_cost = sum(0.5 * l.hessian_trace * quantization_mse_factor(4) for l in layers)
    greedy_cost, greedy_bits = solve_greedy_ratio(l_sizes, l_costs, BIT_CHOICES, layer_budget)
    layer_dp_cost, layer_dp_bits = solve_mckp_exact_dp(l_sizes, l_costs, BIT_CHOICES, layer_budget)

    # Channel-group problem (each layer split into G equal channel groups)
    g_cnt = len(layers[0].channel_traces)
    ch_sizes: List[int] = []
    ch_costs: List[List[float]] = []
    for l in layers:
        for tr_g in l.channel_traces:
            ch_sizes.append(l.size_units)  # in quarter-units (scaled by g_cnt)
            ch_costs.append([0.5 * tr_g * quantization_mse_factor(b) for b in BIT_CHOICES])
    ch_budget = layer_budget * g_cnt
    ch_dp_cost, ch_dp_bits = solve_mckp_exact_dp(ch_sizes, ch_costs, BIT_CHOICES, ch_budget)

    return {
        "uniform_4bit": (float(uniform_cost), 4.0),
        "greedy_layer": (
            float(greedy_cost),
            sum(s * b for s, b in zip(l_sizes, greedy_bits)) / float(total_units),
        ),
        "exact_layer_dp": (
            float(layer_dp_cost),
            sum(s * b for s, b in zip(l_sizes, layer_dp_bits)) / float(total_units),
        ),
        "exact_channel_dp": (
            float(ch_dp_cost),
            sum(s * b for s, b in zip(ch_sizes, ch_dp_bits)) / float(total_units * g_cnt),
        ),
    }


def greedy_counterexample_instance() -> Tuple[float, float, List[int], List[int]]:
    """Explicit 3-layer integer counterexample proving Greedy-Ratio is strictly suboptimal vs Exact DP."""
    # Sizes: layer 0 has size 5, layers 1 & 2 have size 3 each; budget = 28 bit-units (base 2-bit uses 22, 6 left)
    # Upgrading layer 0 from 2->3 costs 5 bit-units (gain 50 => ratio 10.0), leaving 1 bit-unit (unusable!).
    # Upgrading layers 1 & 2 from 2->3 costs 3+3=6 bit-units (gain 28+28=56 => ratio 9.33 each), total gain 56 > 50!
    sizes = [5, 3, 3]
    costs = [
        [100.0, 50.0, 25.0, 10.0, 2.0],
        [60.0, 32.0, 16.0, 6.0, 1.0],
        [60.0, 32.0, 16.0, 6.0, 1.0],
    ]
    budget = 28
    g_cost, g_bits = solve_greedy_ratio(sizes, costs, BIT_CHOICES, budget)
    dp_cost, dp_bits = solve_mckp_exact_dp(sizes, costs, BIT_CHOICES, budget)
    return g_cost, dp_cost, g_bits, dp_bits
