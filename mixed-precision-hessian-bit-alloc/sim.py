"""Deterministic DP/IP solver and simulator for Hessian-Trace Mixed-Precision
Bitwidth Allocation (`HessianIP-BitAlloc`) across `{2, 3, 4, 8}`-bit formats.

Compares:
1. `HessianIP-BitAlloc` (Exact Multiple-Choice Knapsack DP over {2, 3, 4, 8}-bit)
2. Uniform 3-bit (3.00 bpw)
3. Uniform 4-bit (4.00 bpw)
4. Heuristic Edge-FP16 (first/last 2 layers in 16-bit, interior dropped to hit budget)
Plus graveyard ablations: Uniform 2-bit, L2-Norm-Only (ignoring Tr(H_l)), and Greedy Marginal-Ratio.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import itertools
import math
import numpy as np

BITWIDTHS: Tuple[int, ...] = (2, 3, 4, 8)


@dataclass
class LayerSensitivityModel:
    """Per-layer Fisher/Hessian-trace, weight variance, and parameter count profile."""

    name: str
    num_layers: int
    fp16_ppl: float
    param_units: np.ndarray       # int [L] (relative layer param counts; 1 unit = base block)
    params_m: np.ndarray          # float [L] (millions of parameters per layer)
    hessian_trace: np.ndarray     # float [L] Tr(H_l) > 0
    weight_var: np.ndarray        # float [L] sigma_l^2 > 0
    outlier_layer: np.ndarray     # bool [L] (heavy-tailed activation/weight outliers)
    ppl_scale: float              # calibrated sensitivity -> delta log-PPL factor
    seed: int

    def layer_mse(self, layer_idx: int, bits: int) -> float:
        """Per-layer quantization MSE at `bits` (4x reduction per bit + 2-bit outlier cliff)."""
        if bits >= 16:
            return 0.0
        # Exact 4x-per-bit scaling: MSE(b) = var / 4^(b - 2)
        base_mse = float(self.weight_var[layer_idx]) / (4.0 ** (bits - 2))
        # Outlier layers suffer clipping distortion at aggressive 2-bit quantization
        if bits == 2 and bool(self.outlier_layer[layer_idx]):
            base_mse *= 2.4
        elif bits == 3 and bool(self.outlier_layer[layer_idx]):
            base_mse *= 1.25
        return base_mse

    def layer_perturbation(self, layer_idx: int, bits: int) -> float:
        """Second-order quadratic perturbation Omega_l(b) = 0.5 * Tr(H_l) * MSE_l(b)."""
        return 0.5 * float(self.hessian_trace[layer_idx]) * self.layer_mse(layer_idx, bits)

    def build_cost_table(self, bitwidths: Sequence[int] = BITWIDTHS) -> np.ndarray:
        """Return [L, K] matrix of quadratic perturbations for each (layer, bitwidth)."""
        L = self.num_layers
        K = len(bitwidths)
        table = np.zeros((L, K), dtype=np.float64)
        for l in range(L):
            for k, b in enumerate(bitwidths):
                table[l, k] = self.layer_perturbation(l, b)
        return table


def generate_llm_profile(
    num_layers: int,
    seed: int = 42,
    heterogeneous_params: bool = False,
) -> LayerSensitivityModel:
    """Generate deterministic 32-layer (8B) or 80-layer (70B) LLM Hessian-trace profile.

    Captures empirical HAWQ-V2 / SqueezeLLM / massive-activation findings:
    - Edge layers (first 2, last 2): high Hessian trace (12x..24x median).
    - Interior outlier spike layers (~12% of middle layers): extreme Hessian trace
      (18x..42x median) with low-to-moderate weight norm (high curvature, missed by
      Edge-FP16 and L2-only heuristics!).
    - Remaining interior layers: log-normal heavy-tailed sensitivity.
    """
    rng = np.random.default_rng(seed + num_layers * 131)

    if num_layers == 32:
        name = "LLM-8B (32-layer)"
        fp16_ppl = 5.45
        base_params_m = 220.0
        ppl_scale = 0.0042
    elif num_layers == 80:
        name = "LLM-70B (80-layer)"
        fp16_ppl = 3.20
        base_params_m = 820.0
        ppl_scale = 0.0017
    else:
        name = f"LLM-Small ({num_layers}-layer)"
        fp16_ppl = 6.00
        base_params_m = 100.0
        ppl_scale = 0.015

    if heterogeneous_params:
        param_units = rng.integers(1, 5, size=num_layers, dtype=int)
    else:
        param_units = np.ones(num_layers, dtype=int)
    params_m = param_units.astype(np.float64) * base_params_m

    # Base log-normal Hessian trace across layers
    h_trace = rng.lognormal(mean=0.0, sigma=0.65, size=num_layers)
    # Weight variance (deliberately NOT perfectly correlated with Tr(H_l)!)
    w_var = rng.lognormal(mean=0.0, sigma=0.45, size=num_layers)
    outlier = np.zeros(num_layers, dtype=bool)

    # Edge layers (first 2, last 2)
    edge_idx = [0, 1, num_layers - 2, num_layers - 1]
    for i in edge_idx:
        h_trace[i] = rng.uniform(14.0, 24.0)
        outlier[i] = True

    # Interior high-curvature spike layers (missed by Edge-FP16 heuristic!)
    n_spikes = max(1, num_layers // 8)
    interior = np.arange(3, num_layers - 3)
    spike_idx = rng.choice(interior, size=min(n_spikes, len(interior)), replace=False)
    for i in spike_idx:
        h_trace[i] = rng.uniform(20.0, 42.0)
        # Low-to-moderate weight norm despite huge Hessian trace (classic attention outlier)
        w_var[i] = rng.uniform(0.45, 0.85)
        outlier[i] = True

    # A few high-weight-norm, low-Hessian-trace layers (traps L2-only heuristic!)
    non_spike = np.setdiff1d(interior, spike_idx)
    trap_idx = rng.choice(non_spike, size=min(n_spikes, len(non_spike)), replace=False)
    for i in trap_idx:
        h_trace[i] = rng.uniform(0.18, 0.40)
        w_var[i] = rng.uniform(2.8, 4.2)

    return LayerSensitivityModel(
        name=name,
        num_layers=num_layers,
        fp16_ppl=fp16_ppl,
        param_units=param_units,
        params_m=params_m,
        hessian_trace=h_trace,
        weight_var=w_var,
        outlier_layer=outlier,
        ppl_scale=ppl_scale,
        seed=seed,
    )


@dataclass
class AllocationResult:
    """Evaluation result for a bitwidth allocation policy."""

    policy_name: str
    model_name: str
    bitwidths: np.ndarray          # int [L]
    avg_bpw: float
    total_bit_units: int
    budget_bit_units: int
    memory_gb: float
    total_perturbation: float
    estimated_ppl: float
    ppl_delta_vs_fp16: float
    bit_histogram: Dict[int, int]


def evaluate_allocation(
    model: LayerSensitivityModel,
    policy_name: str,
    bits: np.ndarray,
    budget_bit_units: int,
) -> AllocationResult:
    """Compute exact memory footprint, Hessian quadratic perturbation, and PPL."""
    bits_arr = np.asarray(bits, dtype=int)
    total_units = int(np.sum(model.param_units * bits_arr))
    total_param_units = int(np.sum(model.param_units))
    avg_bpw = total_units / float(total_param_units)
    # Exact weight memory in GB (decimal GB = bytes / 1e9, or GiB = bytes / 2^30)
    total_bytes = float(np.sum(model.params_m * 1e6 * bits_arr / 8.0))
    memory_gb = total_bytes / (1024.0 ** 3)

    omega = sum(model.layer_perturbation(l, int(bits_arr[l])) for l in range(model.num_layers))
    ppl = model.fp16_ppl * math.exp(min(10.0, model.ppl_scale * omega))
    hist: Dict[int, int] = {}
    for b in sorted(set(int(x) for x in bits_arr)):
        hist[b] = int(np.sum(bits_arr == b))

    return AllocationResult(
        policy_name=policy_name,
        model_name=model.name,
        bitwidths=bits_arr,
        avg_bpw=avg_bpw,
        total_bit_units=total_units,
        budget_bit_units=budget_bit_units,
        memory_gb=memory_gb,
        total_perturbation=omega,
        estimated_ppl=ppl,
        ppl_delta_vs_fp16=ppl - model.fp16_ppl,
        bit_histogram=hist,
    )


def solve_hessian_ip_dp(
    model: LayerSensitivityModel,
    target_avg_bpw: float,
    bitwidths: Tuple[int, ...] = BITWIDTHS,
) -> AllocationResult:
    """Exact Multiple-Choice Knapsack DP solver (`HessianIP-BitAlloc`).

    Minimizes sum_{l=0..L-1} Omega_l(b_l) subject to sum_l param_units[l] * b_l <= B.
    Provably globally optimal over the discrete integer set `bitwidths`.
    """
    L = model.num_layers
    total_param_units = int(np.sum(model.param_units))
    B = int(math.floor(target_avg_bpw * total_param_units + 1e-9))
    min_possible = int(np.sum(model.param_units) * min(bitwidths))
    assert B >= min_possible, f"Budget {B} below minimum feasible {min_possible}"

    cost_table = model.build_cost_table(bitwidths)
    INF = 1e30

    # dp[l, c] = minimum perturbation for layers 0..l-1 using exact bit-units c
    dp = np.full((L + 1, B + 1), INF, dtype=np.float64)
    choice = np.full((L, B + 1), -1, dtype=int)
    dp[0, 0] = 0.0

    for l in range(L):
        w = int(model.param_units[l])
        prev = dp[l]
        valid_prev = prev < INF * 0.5
        valid_c = np.flatnonzero(valid_prev)
        for k, b in enumerate(bitwidths):
            c_step = w * b
            pert = cost_table[l, k]
            dst = valid_c + c_step
            in_bounds = dst <= B
            src_idx = valid_c[in_bounds]
            dst_idx = dst[in_bounds]
            cand = prev[src_idx] + pert
            improved = cand < dp[l + 1, dst_idx]
            upd_dst = dst_idx[improved]
            dp[l + 1, upd_dst] = cand[improved]
            choice[l, upd_dst] = k

    # Pick optimal feasible budget <= B
    best_c = int(np.argmin(dp[L]))
    assert dp[L, best_c] < INF * 0.5, "No feasible allocation found"

    # Backtrack optimal bitwidths
    bits = np.zeros(L, dtype=int)
    curr_c = best_c
    for l in range(L - 1, -1, -1):
        k = int(choice[l, curr_c])
        b = bitwidths[k]
        bits[l] = b
        curr_c -= int(model.param_units[l]) * b
    assert curr_c == 0

    return evaluate_allocation(
        model, f"HessianIP-BitAlloc ({target_avg_bpw:.2f} bpw)", bits, B
    )


def solve_brute_force(
    model: LayerSensitivityModel,
    target_avg_bpw: float,
    bitwidths: Tuple[int, ...] = BITWIDTHS,
) -> AllocationResult:
    """Exact brute-force enumeration for small L (verifies DP 0.0 optimality gap)."""
    L = model.num_layers
    total_param_units = int(np.sum(model.param_units))
    B = int(math.floor(target_avg_bpw * total_param_units + 1e-9))
    cost_table = model.build_cost_table(bitwidths)

    best_omega = float("inf")
    best_bits = None
    for combo in itertools.product(range(len(bitwidths)), repeat=L):
        b_vec = [bitwidths[k] for k in combo]
        if sum(int(model.param_units[l]) * b_vec[l] for l in range(L)) <= B:
            om = sum(cost_table[l, combo[l]] for l in range(L))
            if om < best_omega:
                best_omega = om
                best_bits = np.array(b_vec, dtype=int)
    assert best_bits is not None
    return evaluate_allocation(model, "Brute-Force Global Optimum", best_bits, B)


def solve_uniform(model: LayerSensitivityModel, bits_val: int) -> AllocationResult:
    """Uniform quantization baseline (all layers at `bits_val`)."""
    B = int(np.sum(model.param_units) * bits_val)
    bits = np.full(model.num_layers, bits_val, dtype=int)
    return evaluate_allocation(model, f"Uniform {bits_val}-bit ({bits_val:.2f} bpw)", bits, B)


def solve_heuristic_edge_fp16(
    model: LayerSensitivityModel,
    target_avg_bpw: float = 3.0,
    edge_count_each_side: int = 2,
) -> AllocationResult:
    """Heuristic Edge-FP16 baseline: keeps first/last `edge_count_each_side` layers in FP16
    and allocates remaining interior layers uniformly (3-bit / 2-bit) to fit `target_avg_bpw`.
    """
    L = model.num_layers
    total_param_units = int(np.sum(model.param_units))
    B = int(math.floor(target_avg_bpw * total_param_units + 1e-9))
    bits = np.full(L, 2, dtype=int)

    # Pin first/last 2 layers to FP16 (16-bit)
    for i in range(edge_count_each_side):
        bits[i] = 16
        bits[L - 1 - i] = 16

    # Spend any remaining bit budget upgrading interior layers sequentially (2 -> 3 -> 4)
    # without Hessian awareness
    interior = list(range(edge_count_each_side, L - edge_count_each_side))
    used = int(np.sum(model.param_units * bits))
    for target_b in (3, 4):
        for i in interior:
            delta_u = int(model.param_units[i]) * (target_b - int(bits[i]))
            if delta_u > 0 and used + delta_u <= B:
                bits[i] = target_b
                used += delta_u

    return evaluate_allocation(
        model, f"Heuristic Edge-FP16 ({target_avg_bpw:.2f} bpw)", bits, B
    )


def solve_l2_norm_only(
    model: LayerSensitivityModel,
    target_avg_bpw: float = 3.0,
    bitwidths: Tuple[int, ...] = BITWIDTHS,
) -> AllocationResult:
    """Graveyard ablation: DP minimizing weight-norm MSE only (ignoring Tr(H_l) == 1)."""
    unweighted = LayerSensitivityModel(
        name=model.name,
        num_layers=model.num_layers,
        fp16_ppl=model.fp16_ppl,
        param_units=model.param_units,
        params_m=model.params_m,
        hessian_trace=np.ones(model.num_layers, dtype=np.float64),
        weight_var=model.weight_var,
        outlier_layer=model.outlier_layer,
        ppl_scale=model.ppl_scale,
        seed=model.seed,
    )
    res_uw = solve_hessian_ip_dp(unweighted, target_avg_bpw, bitwidths)
    # Re-evaluate its bit allocation on the TRUE Hessian-weighted model
    return evaluate_allocation(
        model, f"L2-Norm-Only Alloc ({target_avg_bpw:.2f} bpw)", res_uw.bitwidths, res_uw.budget_bit_units
    )


def solve_greedy_marginal(
    model: LayerSensitivityModel,
    target_avg_bpw: float = 3.0,
    bitwidths: Tuple[int, ...] = BITWIDTHS,
) -> AllocationResult:
    """Graveyard ablation: Greedy step-by-step marginal gain/bit heuristic.

    Starts all layers at min(bitwidths)=2 and greedily picks the single-step upgrade
    (b -> next_b) with maximum (delta_Omega / delta_bits) that fits in budget.
    Fails on non-convex {2, 3, 4, 8} jumps & heterogeneous layer sizes!
    """
    L = model.num_layers
    total_param_units = int(np.sum(model.param_units))
    B = int(math.floor(target_avg_bpw * total_param_units + 1e-9))
    idx = np.zeros(L, dtype=int)
    used = int(np.sum(model.param_units) * bitwidths[0])

    while True:
        best_ratio = -1.0
        best_l = -1
        best_cost = 0
        for l in range(L):
            k = int(idx[l])
            if k + 1 >= len(bitwidths):
                continue
            b_cur = bitwidths[k]
            b_nxt = bitwidths[k + 1]
            c_add = int(model.param_units[l]) * (b_nxt - b_cur)
            if used + c_add <= B:
                gain = model.layer_perturbation(l, b_cur) - model.layer_perturbation(l, b_nxt)
                ratio = gain / float(c_add)
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_l = l
                    best_cost = c_add
        if best_l < 0:
            break
        idx[best_l] += 1
        used += best_cost

    bits = np.array([bitwidths[k] for k in idx], dtype=int)
    return evaluate_allocation(
        model, f"Greedy Marginal ({target_avg_bpw:.2f} bpw)", bits, B
    )


def run_benchmark_suite(seed: int = 42) -> Dict[str, Dict[str, AllocationResult]]:
    """Run full comparison on 32-layer (8B) and 80-layer (70B) LLM profiles."""
    out: Dict[str, Dict[str, AllocationResult]] = {}
    for L in (32, 80):
        m = generate_llm_profile(num_layers=L, seed=seed)
        out[f"{L}L"] = {
            "uniform_2": solve_uniform(m, 2),
            "uniform_3": solve_uniform(m, 3),
            "uniform_4": solve_uniform(m, 4),
            "edge_fp16_3bpw": solve_heuristic_edge_fp16(m, target_avg_bpw=3.0),
            "edge_fp16_4bpw": solve_heuristic_edge_fp16(m, target_avg_bpw=4.0),
            "l2_only_3bpw": solve_l2_norm_only(m, target_avg_bpw=3.0),
            "hessian_ip_3bpw": solve_hessian_ip_dp(m, target_avg_bpw=3.0),
            "hessian_ip_35bpw": solve_hessian_ip_dp(m, target_avg_bpw=3.5),
            "hessian_ip_4bpw": solve_hessian_ip_dp(m, target_avg_bpw=4.0),
        }
    return out


if __name__ == "__main__":
    suite = run_benchmark_suite(seed=42)
    for key, pols in suite.items():
        print(f"\n=== {key} Profile ===")
        for _, r in pols.items():
            print(
                f"  {r.policy_name:34s} | bpw={r.avg_bpw:4.2f} | mem={r.memory_gb:5.2f}GB "
                f"| Omega={r.total_perturbation:8.2f} | PPL={r.estimated_ppl:7.3f} "
                f"(+{r.ppl_delta_vs_fp16:6.3f}) | hist={r.bit_histogram}"
            )

    # Also test Greedy vs Exact DP on heterogeneous-param 7-layer instance
    m_het = generate_llm_profile(num_layers=7, seed=8, heterogeneous_params=True)
    r_dp = solve_hessian_ip_dp(m_het, target_avg_bpw=2.75)
    r_bf = solve_brute_force(m_het, target_avg_bpw=2.75)
    r_gr = solve_greedy_marginal(m_het, target_avg_bpw=2.75)
    print(
        f"\n=== Heterogeneous 7L Optimality Check (2.75 bpw) ===\n"
        f"  DP    Omega={r_dp.total_perturbation:.6f} (bpw={r_dp.avg_bpw:.3f})\n"
        f"  Brute Omega={r_bf.total_perturbation:.6f} (gap={abs(r_dp.total_perturbation - r_bf.total_perturbation):.2e})\n"
        f"  Greedy Omega={r_gr.total_perturbation:.6f} (suboptimal by +{(r_gr.total_perturbation / r_dp.total_perturbation - 1)*100:.2f}%)"
    )
