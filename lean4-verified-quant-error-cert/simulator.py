"""Machine-checked affine-quantization error-propagation certifier for multi-layer residual MLPs.

Compares 2 novel algorithms (`Exact-Affine-Interval-Certifier`,
`Sensitivity-Guided-MixedPrec-CertAlloc`) against 3 falsified dead-end baselines
(`D1: Naive-Additive-Error-NoLipschitz`, `D2: Uniform-INT4-Uncertified`,
`D3: Loose-Submult-GlobalMaxNorm`) across 4-, 6-, and 8-layer residual MLP blocks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class ResidualMlpLayer:
    w1: np.ndarray  # (d_hid, d_in)
    w2: np.ndarray  # (d_in, d_hid)


@dataclass(frozen=True)
class CertResult:
    policy: str
    workload: str
    certified_bound: float
    actual_max_err: float
    error_budget: float
    is_sound: bool
    meets_budget: bool
    avg_bits: float
    tightness_ratio: float  # certified_bound / max(1e-12, actual_max_err)


def affine_quantize(x: np.ndarray, bits: int) -> Tuple[np.ndarray, float]:
    """Per-tensor affine quantization returning (dequantized_x, half_step_bound)."""
    qmax = (1 << bits) - 1
    xmin = float(np.min(x))
    xmax = float(np.max(x))
    if xmax <= xmin + 1e-12:
        return x.copy(), 0.0
    scale = (xmax - xmin) / qmax
    zp = int(round(-xmin / scale))
    zp = max(0, min(qmax, zp))
    q = np.clip(np.round(x / scale) + zp, 0, qmax)
    x_hat = (q - zp) * scale
    # Exact worst-case per-coordinate rounding error <= scale / 2
    max_coord_err = float(np.max(np.abs(x_hat - x)))
    return x_hat, max(0.5 * scale, max_coord_err)


def linf_operator_norm(w: np.ndarray) -> float:
    """Exact induced L-infinity matrix norm: max_i sum_j |W_ij|."""
    return float(np.max(np.sum(np.abs(w), axis=1)))


def generate_residual_mlp(num_layers: int, d_in: int = 16, d_hid: int = 32, seed: int = 42) -> List[ResidualMlpLayer]:
    """Deterministic multi-layer residual MLP with heterogeneous layer sensitivities."""
    rng = np.random.default_rng(seed)
    layers: List[ResidualMlpLayer] = []
    for l_idx in range(num_layers):
        # Earlier layers have stronger coherent residual gain (higher downstream amplification)
        gain = 0.18 if l_idx < num_layers // 2 else 0.10
        mean_bias = 0.065 if l_idx < num_layers // 2 else 0.035
        w1 = rng.normal(mean_bias, gain / np.sqrt(d_in), size=(d_hid, d_in))
        w2 = rng.normal(mean_bias, gain / np.sqrt(d_hid), size=(d_in, d_hid))
        layers.append(ResidualMlpLayer(w1=w1, w2=w2))
    return layers


def _eval_network_and_cert(
    layers: List[ResidualMlpLayer],
    bit_alloc: List[int],
    xs: np.ndarray,
) -> Tuple[float, float, float, float]:
    """Run exact FP64 vs quantized residual MLP and compute:
    - exact sound affine/interval certificate `E_L`
    - empirical max L-inf error over `xs`
    - naive additive (unsound) error sum `E_naive`
    - loose global max-norm worst-case bound `E_loose`
    """
    h_ref = xs.copy()
    h_q = xs.copy()

    # Quantize input at layer-0 bitwidth
    h_q, e_in = affine_quantize(h_q, bit_alloc[0])
    e_cert = e_in
    e_naive = e_in
    b_in = float(np.max(np.abs(h_q)))

    max_prod_norm = 0.0
    max_local_delta = 0.0

    for layer, bits in zip(layers, bit_alloc):
        w1_q, _ = affine_quantize(layer.w1, bits)
        w2_q, _ = affine_quantize(layer.w2, bits)

        # Exact operator norm of weight quantization perturbation
        eps_w1 = linf_operator_norm(w1_q - layer.w1)
        eps_w2 = linf_operator_norm(w2_q - layer.w2)
        n_w1 = linf_operator_norm(layer.w1)
        n_w2 = linf_operator_norm(layer.w2)
        max_prod_norm = max(max_prod_norm, n_w1 * n_w2)

        # Reference forward pass
        mid_ref = np.maximum(0.0, h_ref @ layer.w1.T)
        h_ref = h_ref + mid_ref @ layer.w2.T

        # Quantized forward pass with activation affine quantization
        u_q_raw = h_q @ w1_q.T
        u_q, delta_a1 = affine_quantize(u_q_raw, bits)
        mid_q = np.maximum(0.0, u_q)
        b_mid = float(np.max(np.abs(mid_q)))

        out_q_raw = mid_q @ w2_q.T
        out_q, delta_a2 = affine_quantize(out_q_raw, bits)
        h_q = h_q + out_q

        # Exact sound layer-wise residual error propagation (ReLU is 1-Lipschitz)
        e_mid = n_w1 * e_cert + eps_w1 * b_in + delta_a1
        local_delta = n_w2 * (eps_w1 * b_in + delta_a1) + eps_w2 * b_mid + delta_a2
        e_cert = e_cert + n_w2 * e_mid + eps_w2 * b_mid + delta_a2

        # Dead End D1: naive additive sum of activation rounding steps only (ignores Lipschitz & weight norms)
        e_naive += delta_a1 + delta_a2

        # Track worst-case local delta for Dead End D3
        max_local_delta = max(max_local_delta, local_delta)
        b_in = float(np.max(np.abs(h_q)))

    actual_max_err = float(np.max(np.abs(h_q - h_ref)))

    # Dead End D3: coarse global worst-case submultiplicative product bound
    # Uses 1.5x conservative norm inflation & global max across layers without layer-wise tightening
    L = len(layers)
    amp_loose = 1.0 + 1.5 * max_prod_norm
    e_loose = e_in * (amp_loose ** L)
    for k in range(L):
        e_loose += max_local_delta * (amp_loose ** k) * 1.5

    return e_cert, actual_max_err, e_naive, e_loose


def run_exact_affine_certifier(
    layers: List[ResidualMlpLayer], xs: np.ndarray, budget: float, workload: str
) -> CertResult:
    """Novel Algorithm 1: Uniform INT8 Exact Affine/Interval Error-Propagation Certifier."""
    bits = [8] * len(layers)
    e_cert, actual, _, _ = _eval_network_and_cert(layers, bits, xs)
    return CertResult(
        policy="Exact-Affine-Interval-Certifier",
        workload=workload,
        certified_bound=e_cert,
        actual_max_err=actual,
        error_budget=budget,
        is_sound=(actual <= e_cert + 1e-12),
        meets_budget=(e_cert <= budget),
        avg_bits=8.0,
        tightness_ratio=e_cert / max(1e-12, actual),
    )


def run_sensitivity_mixed_prec_alloc(
    layers: List[ResidualMlpLayer], xs: np.ndarray, budget: float, workload: str
) -> CertResult:
    """Novel Algorithm 2: Backward-sensitivity-guided INT4/INT8 allocator under certified budget."""
    L = len(layers)
    # Compute backward downstream amplification sensitivity S_l = prod_{k > l} (1 + ||W2_k|| * ||W1_k||)
    layer_amps = [1.0 + linf_operator_norm(ly.w2) * linf_operator_norm(ly.w1) for ly in layers]
    sens = [1.0] * L
    acc = 1.0
    for l_idx in range(L - 1, -1, -1):
        sens[l_idx] = acc
        acc *= layer_amps[l_idx]

    # Try downgrading least-sensitive layers (lowest sens * local norm) from 8-bit to 4-bit
    bits = [8] * L
    candidates = sorted(
        range(L),
        key=lambda i: sens[i] * linf_operator_norm(layers[i].w2) * linf_operator_norm(layers[i].w1),
    )
    for idx in candidates:
        trial = list(bits)
        trial[idx] = 4
        e_cert, _, _, _ = _eval_network_and_cert(layers, trial, xs)
        if e_cert <= budget:
            bits = trial

    e_cert, actual, _, _ = _eval_network_and_cert(layers, bits, xs)
    return CertResult(
        policy="Sensitivity-Guided-MixedPrec-CertAlloc",
        workload=workload,
        certified_bound=e_cert,
        actual_max_err=actual,
        error_budget=budget,
        is_sound=(actual <= e_cert + 1e-12),
        meets_budget=(e_cert <= budget),
        avg_bits=sum(bits) / L,
        tightness_ratio=e_cert / max(1e-12, actual),
    )


def run_d1_naive_additive(
    layers: List[ResidualMlpLayer], xs: np.ndarray, budget: float, workload: str
) -> CertResult:
    """Dead End D1: Naive additive activation rounding sum ignoring Lipschitz & weight-quant error."""
    bits = [8] * len(layers)
    _, actual, e_naive, _ = _eval_network_and_cert(layers, bits, xs)
    return CertResult(
        policy="D1: Naive-Additive-Error-NoLipschitz",
        workload=workload,
        certified_bound=e_naive,
        actual_max_err=actual,
        error_budget=budget,
        is_sound=(actual <= e_naive + 1e-12),
        meets_budget=(e_naive <= budget),
        avg_bits=8.0,
        tightness_ratio=e_naive / max(1e-12, actual),
    )


def run_d2_uniform_int4(
    layers: List[ResidualMlpLayer], xs: np.ndarray, budget: float, workload: str
) -> CertResult:
    """Dead End D2: Uniform INT4 across all layers without sensitivity guidance (violates budget)."""
    bits = [4] * len(layers)
    e_cert, actual, _, _ = _eval_network_and_cert(layers, bits, xs)
    return CertResult(
        policy="D2: Uniform-INT4-Uncertified",
        workload=workload,
        certified_bound=e_cert,
        actual_max_err=actual,
        error_budget=budget,
        is_sound=(actual <= e_cert + 1e-12),
        meets_budget=(e_cert <= budget),
        avg_bits=4.0,
        tightness_ratio=e_cert / max(1e-12, actual),
    )


def run_d3_loose_submult(
    layers: List[ResidualMlpLayer], xs: np.ndarray, budget: float, workload: str
) -> CertResult:
    """Dead End D3: Loose worst-case global submultiplicative product bound (overly conservative)."""
    bits = [8] * len(layers)
    _, actual, _, e_loose = _eval_network_and_cert(layers, bits, xs)
    return CertResult(
        policy="D3: Loose-Submult-GlobalMaxNorm",
        workload=workload,
        certified_bound=e_loose,
        actual_max_err=actual,
        error_budget=budget,
        is_sound=(actual <= e_loose + 1e-12),
        meets_budget=(e_loose <= budget),
        avg_bits=8.0,
        tightness_ratio=e_loose / max(1e-12, actual),
    )


def get_workloads() -> List[Tuple[str, int, int, float]]:
    # (name, num_layers, seed, error_budget_tau)
    return [
        ("ResMLP-4Layer-d16", 4, 42, 8.00),
        ("ResMLP-6Layer-d16", 6, 43, 90.00),
        ("ResMLP-8Layer-d16", 8, 44, 1100.00),
    ]


def run_all_benchmarks() -> List[Dict[str, CertResult]]:
    rows = []
    for name, n_layers, seed, budget in get_workloads():
        layers = generate_residual_mlp(num_layers=n_layers, d_in=16, d_hid=32, seed=seed)
        rng = np.random.default_rng(seed + 100)
        xs_rand = rng.uniform(-1.0, 1.0, size=(32, 16))
        # Include adversarial coherent inputs that align with weight quantization bias
        xs_adv = np.vstack([np.ones((1, 16)), -np.ones((1, 16)), np.full((1, 16), 0.99)])
        xs = np.vstack([xs_rand, xs_adv])
        rows.append(
            {
                "workload": name,
                "alg1": run_exact_affine_certifier(layers, xs, budget, name),
                "alg2": run_sensitivity_mixed_prec_alloc(layers, xs, budget, name),
                "d1": run_d1_naive_additive(layers, xs, budget, name),
                "d2": run_d2_uniform_int4(layers, xs, budget, name),
                "d3": run_d3_loose_submult(layers, xs, budget, name),
            }
        )
    return rows
