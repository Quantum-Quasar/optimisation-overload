#!/usr/bin/env python3
"""MoE Expert Shared-Base + Low-Rank Delta Factorization (SharedBase-DeltaSVD) Simulator.

Eliminates redundant cross-expert linear-subspace computation in top-k MoE routing:
    sum_{e in top-k} g_e (x (W_base + U_e V_e^T))
  = (sum_{e in top-k} g_e) (x W_base) + sum_{e in top-k} g_e ((x U_e) V_e^T)

When gates are softmax-normalized (sum_{e in top-k} g_e = 1), x W_base is computed ONCE
per token instead of k times, eliminating (k-1) full-rank expert GEMMs per token and
compressing total expert weights by 3x-7x.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Analytical FLOP, HBM Bandwidth & Parameter Cost Models
# ---------------------------------------------------------------------------

def dense_moe_macs(k: int, d_in: int, d_out: int) -> int:
    """MACs per token for dense top-k MoE: k * d_in * d_out."""
    return k * d_in * d_out


def factored_moe_macs(k: int, r: int, d_in: int, d_out: int) -> int:
    """MACs per token for SharedBase-DeltaSVD top-k MoE: d_in*d_out + k*r*(d_in+d_out)."""
    return d_in * d_out + k * r * (d_in + d_out)


def dense_moe_flops(k: int, d_in: int, d_out: int) -> int:
    return 2 * dense_moe_macs(k, d_in, d_out)


def factored_moe_flops(k: int, r: int, d_in: int, d_out: int) -> int:
    return 2 * factored_moe_macs(k, r, d_in, d_out)


def dense_moe_params(num_experts: int, d_in: int, d_out: int) -> int:
    return num_experts * d_in * d_out


def factored_moe_params(num_experts: int, r: int, d_in: int, d_out: int) -> int:
    return d_in * d_out + num_experts * r * (d_in + d_out)


def dense_decode_hbm_bytes(k: int, d_in: int, d_out: int, bytes_per_param: int = 2) -> int:
    """Active weight bytes streamed from HBM per decode token (batch=1)."""
    return k * d_in * d_out * bytes_per_param


def factored_decode_hbm_bytes(
    k: int, r: int, d_in: int, d_out: int, bytes_per_param: int = 2
) -> int:
    """Active weight bytes streamed from HBM per decode token for SharedBase-DeltaSVD."""
    return (d_in * d_out + k * r * (d_in + d_out)) * bytes_per_param


def flop_crossover_max_rank(k: int, d_in: int, d_out: int) -> float:
    """Strict upper bound on rank r for FLOP & active-HBM dominance."""
    return ((k - 1) * d_in * d_out) / (k * (d_in + d_out))


def memory_crossover_max_rank(num_experts: int, d_in: int, d_out: int) -> float:
    """Strict upper bound on rank r for total parameter compression."""
    return ((num_experts - 1) * d_in * d_out) / (num_experts * (d_in + d_out))


# ---------------------------------------------------------------------------
# Dense vs Factored Forward Kernels
# ---------------------------------------------------------------------------

def dense_topk_moe_forward(
    x: np.ndarray,
    weights: np.ndarray,
    topk_idx: np.ndarray,
    topk_gates: np.ndarray,
) -> np.ndarray:
    """Reference dense top-k MoE forward: y_t = sum_{j=0}^{k-1} g_{t,j} (x_t @ W_{idx[t,j]})."""
    batch, _ = x.shape
    _, _, d_out = weights.shape
    y = np.zeros((batch, d_out), dtype=np.float64)
    k = topk_idx.shape[1]
    for t in range(batch):
        acc = np.zeros(d_out, dtype=np.float64)
        for j in range(k):
            e = topk_idx[t, j]
            acc += topk_gates[t, j] * (x[t] @ weights[e])
        y[t] = acc
    return y


def factored_topk_moe_forward(
    x: np.ndarray,
    w_base: np.ndarray,
    u_factors: np.ndarray,
    v_factors: np.ndarray,
    topk_idx: np.ndarray,
    topk_gates: np.ndarray,
    assume_unit_gate_sum: bool = True,
) -> np.ndarray:
    """SharedBase-DeltaSVD factored top-k MoE forward.

    Computes x @ W_base ONCE per token, then adds k low-rank delta projections:
        y_t = s_t * (x_t @ W_base) + sum_{j=0}^{k-1} g_{t,j} * ((x_t @ U_e) @ V_e^T)
    where s_t = 1.0 if assume_unit_gate_sum else sum_j g_{t,j}.
    """
    base_out = x @ w_base  # Single shared GEMM across all tokens (1x instead of kx)
    if not assume_unit_gate_sum:
        gate_sums = np.sum(topk_gates, axis=1, keepdims=True)
        y = gate_sums * base_out
    else:
        y = base_out.copy()

    batch, k = topk_idx.shape
    for t in range(batch):
        xt = x[t]
        for j in range(k):
            e = topk_idx[t, j]
            # Associative low-rank projection: (x_t @ U_e) @ V_e^T, O(r*(d_in+d_out))
            latent = xt @ u_factors[e]
            y[t] += topk_gates[t, j] * (latent @ v_factors[e].T)
    return y


def naive_independent_svd_forward(
    x: np.ndarray,
    u_factors: np.ndarray,
    v_factors: np.ndarray,
    topk_idx: np.ndarray,
    topk_gates: np.ndarray,
) -> np.ndarray:
    """Naive per-expert low-rank SVD without shared base subtraction."""
    batch, k = topk_idx.shape
    d_out = v_factors.shape[1]
    y = np.zeros((batch, d_out), dtype=np.float64)
    for t in range(batch):
        xt = x[t]
        for j in range(k):
            e = topk_idx[t, j]
            y[t] += topk_gates[t, j] * ((xt @ u_factors[e]) @ v_factors[e].T)
    return y


# ---------------------------------------------------------------------------
# Factorization Algorithms
# ---------------------------------------------------------------------------

def factorize_shared_base_svd(
    weights: np.ndarray, rank: int, base_mode: str = "mean"
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Factorize E expert matrices W_e into W_base + U_e V_e^T via truncated SVD.

    Args:
        weights: shape (E, d_in, d_out)
        rank: target delta rank r
        base_mode: "mean" (Frobenius-optimal W_base = mean(W_e)) or "first" (W_base = W_0)
    Returns:
        (w_base, u_factors, v_factors) where U_e is (d_in, r) and V_e is (d_out, r)
    """
    num_experts, d_in, d_out = weights.shape
    if base_mode == "mean":
        w_base = np.mean(weights, axis=0)
    elif base_mode == "first":
        w_base = weights[0].copy()
    else:
        raise ValueError(f"Unknown base_mode: {base_mode}")

    u_factors = np.zeros((num_experts, d_in, rank), dtype=np.float64)
    v_factors = np.zeros((num_experts, d_out, rank), dtype=np.float64)
    for e in range(num_experts):
        delta = weights[e] - w_base
        u, s, vt = np.linalg.svd(delta, full_matrices=False)
        sqrt_s = np.sqrt(s[:rank])
        u_factors[e] = u[:, :rank] * sqrt_s[None, :]
        v_factors[e] = vt[:rank, :].T * sqrt_s[None, :]
    return w_base, u_factors, v_factors


def factorize_independent_svd(
    weights: np.ndarray, rank: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Naive independent rank-r SVD of each expert matrix W_e without shared base."""
    num_experts, d_in, d_out = weights.shape
    u_factors = np.zeros((num_experts, d_in, rank), dtype=np.float64)
    v_factors = np.zeros((num_experts, d_out, rank), dtype=np.float64)
    for e in range(num_experts):
        u, s, vt = np.linalg.svd(weights[e], full_matrices=False)
        sqrt_s = np.sqrt(s[:rank])
        u_factors[e] = u[:, :rank] * sqrt_s[None, :]
        v_factors[e] = vt[:rank, :].T * sqrt_s[None, :]
    return u_factors, v_factors


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------

def run_exact_equivalence_experiment(seed: int = 42) -> Dict[str, float]:
    """Verify exact algebraic equivalence (<1e-12) when W_e = W_base + U_e V_e^T."""
    rng = np.random.default_rng(seed)
    num_experts, k, d_in, d_out, rank, batch = 16, 4, 128, 128, 16, 64

    w_base = rng.standard_normal((d_in, d_out)) / np.sqrt(d_in)
    u_factors = rng.standard_normal((num_experts, d_in, rank)) / np.sqrt(d_in)
    v_factors = rng.standard_normal((num_experts, d_out, rank)) / np.sqrt(rank)
    weights = np.array([w_base + u_factors[e] @ v_factors[e].T for e in range(num_experts)])

    x = rng.standard_normal((batch, d_in))
    router_logits = rng.standard_normal((batch, num_experts))
    topk_idx = np.argsort(router_logits, axis=1)[:, -k:]
    topk_logits = np.take_along_axis(router_logits, topk_idx, axis=1)
    # Softmax top-k gates (sum == 1.0)
    exp_l = np.exp(topk_logits - np.max(topk_logits, axis=1, keepdims=True))
    softmax_gates = exp_l / np.sum(exp_l, axis=1, keepdims=True)

    y_dense = dense_topk_moe_forward(x, weights, topk_idx, softmax_gates)
    y_factored = factored_topk_moe_forward(
        x, w_base, u_factors, v_factors, topk_idx, softmax_gates, assume_unit_gate_sum=True
    )
    max_abs_err_softmax = float(np.max(np.abs(y_dense - y_factored)))
    rel_l2_err_softmax = float(
        np.linalg.norm(y_dense - y_factored) / np.linalg.norm(y_dense)
    )

    # Sigmoid non-unit gates (sum != 1.0): compare general scaled vs buggy unscaled
    sigmoid_gates = 1.0 / (1.0 + np.exp(-topk_logits))
    y_dense_sig = dense_topk_moe_forward(x, weights, topk_idx, sigmoid_gates)
    y_factored_sig_scaled = factored_topk_moe_forward(
        x, w_base, u_factors, v_factors, topk_idx, sigmoid_gates, assume_unit_gate_sum=False
    )
    y_factored_sig_unscaled = factored_topk_moe_forward(
        x, w_base, u_factors, v_factors, topk_idx, sigmoid_gates, assume_unit_gate_sum=True
    )

    return {
        "softmax_max_abs_err": max_abs_err_softmax,
        "softmax_rel_l2_err": rel_l2_err_softmax,
        "sigmoid_scaled_max_abs_err": float(np.max(np.abs(y_dense_sig - y_factored_sig_scaled))),
        "sigmoid_unscaled_bug_max_abs_err": float(
            np.max(np.abs(y_dense_sig - y_factored_sig_unscaled))
        ),
        "sigmoid_unscaled_bug_rel_l2_err": float(
            np.linalg.norm(y_dense_sig - y_factored_sig_unscaled)
            / np.linalg.norm(y_dense_sig)
        ),
    }


def run_scaling_sweep(d_in: int = 4096, d_out: int = 4096) -> List[Dict[str, float]]:
    """Sweep k in {2,4,6,8}, E in {8,16,32,64}, r in {64,128,256,512} for FLOP/HBM/memory."""
    rows: List[Dict[str, float]] = []
    configs = [
        (8, 2, 128),
        (8, 2, 256),
        (16, 4, 128),
        (16, 4, 256),
        (32, 4, 256),
        (32, 6, 256),
        (64, 6, 256),
        (64, 8, 128),
        (64, 8, 256),
        (64, 8, 512),
        # Crossover violation regime (Graveyard #2): k=2, r=1280 > r_max=1024
        (16, 2, 1280),
    ]
    for num_experts, k, r in configs:
        d_flops = dense_moe_flops(k, d_in, d_out)
        f_flops = factored_moe_flops(k, r, d_in, d_out)
        flop_reduction_pct = (1.0 - f_flops / d_flops) * 100.0
        flop_speedup = d_flops / f_flops

        d_hbm = dense_decode_hbm_bytes(k, d_in, d_out, bytes_per_param=2)
        f_hbm = factored_decode_hbm_bytes(k, r, d_in, d_out, bytes_per_param=2)
        hbm_savings_pct = (1.0 - f_hbm / d_hbm) * 100.0

        d_params = dense_moe_params(num_experts, d_in, d_out)
        f_params = factored_moe_params(num_experts, r, d_in, d_out)
        param_compression = d_params / f_params

        rows.append(
            {
                "E": num_experts,
                "k": k,
                "r": r,
                "d_in": d_in,
                "d_out": d_out,
                "flop_crossover_rmax": flop_crossover_max_rank(k, d_in, d_out),
                "mem_crossover_rmax": memory_crossover_max_rank(num_experts, d_in, d_out),
                "flop_reduction_pct": round(flop_reduction_pct, 2),
                "flop_speedup": round(flop_speedup, 3),
                "hbm_bw_savings_pct": round(hbm_savings_pct, 2),
                "param_compression_x": round(param_compression, 3),
                "dense_active_mb": round(d_hbm / (1024**2), 2),
                "factored_active_mb": round(f_hbm / (1024**2), 2),
            }
        )
    return rows


def synthesize_correlated_experts(
    num_experts: int = 16,
    d_in: int = 256,
    d_out: int = 256,
    true_delta_rank: int = 16,
    noise_std: float = 0.015,
    seed: int = 123,
) -> np.ndarray:
    """Generate correlated MoE expert weights: full-rank shared base + low-rank task delta + noise."""
    rng = np.random.default_rng(seed)
    # Full-rank shared base (typical pretrained dense FFN replicated into experts)
    w_shared = rng.standard_normal((d_in, d_out)) / np.sqrt(d_in)
    # Power-law decaying singular values for task-specific expert specialization
    decay = np.array([1.0 / (i + 1) ** 0.7 for i in range(true_delta_rank)], dtype=np.float64)
    decay = decay / np.linalg.norm(decay) * 0.45 * np.sqrt(d_out)

    weights = np.zeros((num_experts, d_in, d_out), dtype=np.float64)
    for e in range(num_experts):
        u_raw, _ = np.linalg.qr(rng.standard_normal((d_in, true_delta_rank)))
        v_raw, _ = np.linalg.qr(rng.standard_normal((d_out, true_delta_rank)))
        delta_lr = (u_raw * decay[None, :]) @ v_raw.T
        noise = rng.standard_normal((d_in, d_out)) * (noise_std / np.sqrt(d_in))
        weights[e] = w_shared + delta_lr + noise
    return weights


def run_svd_approximation_experiment(seed: int = 123) -> List[Dict[str, float]]:
    """Compare SharedBase-DeltaSVD vs Naive Independent SVD vs First-Expert Base SVD."""
    num_experts, k, d_in, d_out, batch = 16, 4, 256, 256, 128
    weights = synthesize_correlated_experts(
        num_experts=num_experts,
        d_in=d_in,
        d_out=d_out,
        true_delta_rank=16,
        noise_std=0.015,
        seed=seed,
    )
    rng = np.random.default_rng(seed + 1)
    x = rng.standard_normal((batch, d_in))
    router_logits = rng.standard_normal((batch, num_experts))
    topk_idx = np.argsort(router_logits, axis=1)[:, -k:]
    topk_logits = np.take_along_axis(router_logits, topk_idx, axis=1)
    exp_l = np.exp(topk_logits - np.max(topk_logits, axis=1, keepdims=True))
    gates = exp_l / np.sum(exp_l, axis=1, keepdims=True)

    y_exact = dense_topk_moe_forward(x, weights, topk_idx, gates)
    total_w_norm = float(np.linalg.norm(weights))

    results: List[Dict[str, float]] = []
    for rank in [4, 8, 16, 32]:
        # 1. SharedBase-DeltaSVD (mean base)
        w_base_mean, u_m, v_m = factorize_shared_base_svd(weights, rank=rank, base_mode="mean")
        w_hat_mean = np.array([w_base_mean + u_m[e] @ v_m[e].T for e in range(num_experts)])
        frob_err_mean = float(np.linalg.norm(weights - w_hat_mean) / total_w_norm)
        y_mean = factored_topk_moe_forward(x, w_base_mean, u_m, v_m, topk_idx, gates, True)
        out_l2_mean = float(np.linalg.norm(y_exact - y_mean) / np.linalg.norm(y_exact))
        cos_mean = float(
            np.mean(
                np.sum(y_exact * y_mean, axis=1)
                / (np.linalg.norm(y_exact, axis=1) * np.linalg.norm(y_mean, axis=1))
            )
        )

        # 2. Naive Independent SVD (no shared base)
        u_ind, v_ind = factorize_independent_svd(weights, rank=rank)
        w_hat_ind = np.array([u_ind[e] @ v_ind[e].T for e in range(num_experts)])
        frob_err_ind = float(np.linalg.norm(weights - w_hat_ind) / total_w_norm)
        y_ind = naive_independent_svd_forward(x, u_ind, v_ind, topk_idx, gates)
        out_l2_ind = float(np.linalg.norm(y_exact - y_ind) / np.linalg.norm(y_exact))
        cos_ind = float(
            np.mean(
                np.sum(y_exact * y_ind, axis=1)
                / (np.linalg.norm(y_exact, axis=1) * np.linalg.norm(y_ind, axis=1))
            )
        )

        # 3. Arbitrary First-Expert Base (W_base = W_0)
        w_base_first, u_f, v_f = factorize_shared_base_svd(weights, rank=rank, base_mode="first")
        w_hat_first = np.array([w_base_first + u_f[e] @ v_f[e].T for e in range(num_experts)])
        frob_err_first = float(np.linalg.norm(weights - w_hat_first) / total_w_norm)
        y_first = factored_topk_moe_forward(x, w_base_first, u_f, v_f, topk_idx, gates, True)
        out_l2_first = float(np.linalg.norm(y_exact - y_first) / np.linalg.norm(y_exact))

        param_comp = dense_moe_params(num_experts, d_in, d_out) / factored_moe_params(
            num_experts, rank, d_in, d_out
        )
        flop_red = (
            1.0 - factored_moe_flops(k, rank, d_in, d_out) / dense_moe_flops(k, d_in, d_out)
        ) * 100.0

        results.append(
            {
                "rank": rank,
                "param_compression_x": round(param_comp, 3),
                "flop_reduction_pct": round(flop_red, 2),
                "shared_mean_frob_err": round(frob_err_mean, 5),
                "shared_mean_out_rel_l2": round(out_l2_mean, 5),
                "shared_mean_cos_sim": round(cos_mean, 6),
                "naive_ind_frob_err": round(frob_err_ind, 5),
                "naive_ind_out_rel_l2": round(out_l2_ind, 5),
                "naive_ind_cos_sim": round(cos_ind, 6),
                "first_base_frob_err": round(frob_err_first, 5),
                "first_base_out_rel_l2": round(out_l2_first, 5),
            }
        )
    return results


def run_all_experiments() -> Dict[str, object]:
    return {
        "exact_equivalence": run_exact_equivalence_experiment(),
        "scaling_sweep": run_scaling_sweep(),
        "svd_approximation": run_svd_approximation_experiment(),
    }


def main() -> None:
    report = run_all_experiments()
    print("=== SharedBase-DeltaSVD MoE Simulation Report ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
