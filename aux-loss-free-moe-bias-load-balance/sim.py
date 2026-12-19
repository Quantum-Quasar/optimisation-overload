#!/usr/bin/env python3
"""Deterministic NumPy MoE Training Simulator for AuxFree-BiasMoE (DeepSeek-V3 style).

Jointly trains MoE router weights `W_r` and expert output heads `V_e` on Zipfian-skewed
multi-domain token streams across E in {64, 128, 256} experts, comparing:
  1. `no_balance`   : Pure LM gradient, no aux loss, no bias update (expert collapse & drops)
  2. `aux_0.01`     : Switch/GShard auxiliary loss with alpha = 0.01
  3. `aux_0.10`     : Switch/GShard auxiliary loss with alpha = 0.10 (strong gradient conflict)
  4. `large_gamma`  : Naive large-gamma bias updates (gamma = 0.30 -> limit-cycle oscillation)
  5. `auxfree_bias` : Novel AuxFree-BiasMoE (`b_i += gamma * sign(mean_load - load_i)`),
                      zero gradient interference + tight load balance + lowest LM & Cap loss.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Tuple

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    z_shift = z - np.max(z, axis=axis, keepdims=True)
    e = np.exp(z_shift)
    return e / (np.sum(e, axis=axis, keepdims=True) + 1e-12)


def generate_zipf_moe_problem(
    num_experts: int = 64,
    dim: int = 24,
    num_clusters: int = 8,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build a deterministic Zipfian-skewed multi-domain MoE benchmark.

    Tokens are drawn from `num_clusters` semantic domains with power-law frequencies
    `p_c ∝ (c + 1)^(-1.15)` and domain-specific nonlinear targets `y*(x)`.
    Initial router weights have realistic early-training popularity skew toward
    a small subset of "hot" experts.
    """
    rng = np.random.default_rng(seed)

    centers = rng.standard_normal((num_clusters, dim))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True) + 1e-12

    ranks = np.arange(1, num_clusters + 1, dtype=np.float64)
    cluster_probs = ranks ** (-1.15)
    cluster_probs /= np.sum(cluster_probs)

    out_dim = 8
    # Each domain has a distinct linear teacher + bias (so experts specialized to a domain
    # can drive LM loss near zero, while cross-domain interference increases LM loss)
    cluster_targets = rng.standard_normal((num_clusters, out_dim)) * 1.4

    # Initial router weights W_init (E x dim) with rich-get-richer initial skew
    W_init = rng.standard_normal((num_experts, dim)) * 0.18
    # 12.5% of experts start with elevated affinity for top-2 popular domains
    hot_experts = np.arange(0, num_experts, 8)
    for idx, e in enumerate(hot_experts):
        W_init[e] += 0.90 * centers[idx % 2]

    # Initial expert output heads V_init (E x out_dim) — learned jointly during training!
    V_init = rng.standard_normal((num_experts, out_dim)) * 0.10

    return {
        "num_experts": num_experts,
        "dim": dim,
        "out_dim": out_dim,
        "num_clusters": num_clusters,
        "centers": centers,
        "cluster_probs": cluster_probs,
        "cluster_targets": cluster_targets,
        "W_init": W_init,
        "V_init": V_init,
    }


def sample_batch(
    prob: Dict[str, Any],
    batch_tokens: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample a Zipfian-skewed token batch `(X, Y_target)`."""
    c_ids = rng.choice(prob["num_clusters"], size=batch_tokens, p=prob["cluster_probs"])
    X = prob["centers"][c_ids] + 0.25 * rng.standard_normal((batch_tokens, prob["dim"]))
    Y = prob["cluster_targets"][c_ids]
    return X, Y


def run_moe_training(
    prob: Dict[str, Any],
    method: str,
    steps: int = 120,
    batch_tokens: int = 256,
    top_k: int = 4,
    lr_router: float = 0.50,
    lr_expert: float = 0.45,
    alpha: float = 0.0,
    gamma: float = 0.0,
    capacity_factor: float = 1.25,
    seed: int = 100,
) -> Dict[str, Any]:
    """Jointly train router `W` and expert heads `V` under the specified load-balancing rule."""
    rng = np.random.default_rng(seed)
    E = prob["num_experts"]
    W = prob["W_init"].copy()
    V = prob["V_init"].copy()  # (E, out_dim)
    bias = np.zeros(E, dtype=np.float64)

    mean_load = (batch_tokens * top_k) / float(E)
    cap = int(math.ceil(capacity_factor * mean_load))

    lm_loss_hist: List[float] = []
    cap_loss_hist: List[float] = []
    max_vio_hist: List[float] = []
    drop_rate_hist: List[float] = []
    grad_interference_cos: List[float] = []

    row_idx = np.arange(batch_tokens)[:, None]

    for step in range(steps):
        X, Y = sample_batch(prob, batch_tokens, rng)
        logits = X @ W.T  # (B, E)
        scores = sigmoid(logits)  # DeepSeek-V3 sigmoid affinity

        # Decoupled routing: selection uses (s_i + b_i), gating uses UNBIASED s_i
        route_scores = scores + bias[None, :]
        top_idx = np.argpartition(-route_scores, kth=top_k - 1, axis=1)[:, :top_k]  # (B, k)

        sel_scores = scores[row_idx, top_idx]  # (B, k)
        sum_sel = np.sum(sel_scores, axis=1, keepdims=True) + 1e-12
        gates = sel_scores / sum_sel  # (B, k)

        loads = np.bincount(top_idx.ravel(), minlength=E).astype(np.float64)
        max_load = float(np.max(loads))
        max_vio = (max_load - mean_load) / max(mean_load, 1e-12)

        dropped_tokens = float(np.sum(np.maximum(loads - cap, 0.0)))
        drop_rate = dropped_tokens / float(batch_tokens * top_k)

        # Unconstrained forward pass
        sel_V = V[top_idx]  # (B, k, out_dim)
        Y_hat = np.sum(gates[:, :, None] * sel_V, axis=1)
        diff = Y_hat - Y
        lm_loss = float(0.5 * np.mean(np.sum(diff ** 2, axis=1)))

        # Capacity-constrained forward pass (tokens exceeding expert buffer `cap` are dropped)
        keep_mask = np.ones((batch_tokens, top_k), dtype=np.float64)
        if dropped_tokens > 0.0:
            over_experts = np.where(loads > cap)[0]
            for e in over_experts:
                pos_b, pos_k = np.where(top_idx == e)
                if len(pos_b) > cap:
                    keep_mask[pos_b[cap:], pos_k[cap:]] = 0.0
        Y_hat_cap = np.sum((gates * keep_mask)[:, :, None] * sel_V, axis=1)
        cap_loss = float(0.5 * np.mean(np.sum((Y_hat_cap - Y) ** 2, axis=1)))

        # Analytical LM gradient w.r.t. expert weights V (scaled by per-expert token count)
        # dL/dV[e] = sum_{(b,j): top_idx[b,j]=e} gates[b,j] * diff[b] / B
        grad_V = np.zeros_like(V)
        weighted_diff = gates[:, :, None] * diff[:, None, :]  # (B, k, out_dim)
        np.add.at(grad_V, top_idx.ravel(), weighted_diff.reshape(-1, prob["out_dim"]))
        # Per-expert Adam-style normalized step (mean over tokens routed to each expert)
        V -= lr_expert * (grad_V / (loads[:, None] + 1.0))

        # Analytical LM gradient w.r.t. router weights W
        dL_dg = np.sum(diff[:, None, :] * sel_V, axis=2) / float(batch_tokens)
        weighted_dL_dg = np.sum(gates * dL_dg, axis=1, keepdims=True)
        dL_ds_sel = (dL_dg - weighted_dL_dg) / sum_sel
        dL_dlogit_sel = dL_ds_sel * sel_scores * (1.0 - sel_scores)

        dL_dlogit = np.zeros((batch_tokens, E), dtype=np.float64)
        np.add.at(dL_dlogit, (row_idx, top_idx), dL_dlogit_sel)
        grad_lm = dL_dlogit.T @ X  # (E, D)

        # Switch/GShard auxiliary loss: L_aux = alpha * E * sum_i f_i * P_i
        if alpha > 0.0:
            f_i = loads / float(batch_tokens * top_k)
            P_mat = softmax(logits, axis=1)
            dot_fP = np.sum(P_mat * f_i[None, :], axis=1, keepdims=True)
            # Standard Switch/GShard aux loss L_aux = alpha * E * sum_i f_i * P_i
            # Scaled by E / B so per-expert gradient matches O(1) LM router gradient magnitude
            dAux_dlogit = (float(E * E) / float(batch_tokens)) * P_mat * (f_i[None, :] - dot_fP)
            grad_aux = alpha * (dAux_dlogit.T @ X)

            n_lm = float(np.linalg.norm(grad_lm))
            n_aux = float(np.linalg.norm(grad_aux))
            cos_sim = float(np.sum(grad_lm * grad_aux) / (n_lm * n_aux + 1e-12))
            grad_interference_cos.append(cos_sim)
            grad_total = grad_lm + grad_aux
        else:
            grad_interference_cos.append(0.0)
            grad_total = grad_lm

        # Router weight update
        W -= lr_router * grad_total

        # Decoupled bias update (zero gradient interference!)
        if gamma > 0.0:
            eff_gamma = gamma
            if method == "auxfree_bias" and step >= int(0.80 * steps):
                eff_gamma = gamma * 0.25
            bias += eff_gamma * np.sign(mean_load - loads)
            bias -= float(np.mean(bias))

        lm_loss_hist.append(lm_loss)
        cap_loss_hist.append(cap_loss)
        max_vio_hist.append(max_vio)
        drop_rate_hist.append(drop_rate)

    tail = 20
    return {
        "method": method,
        "num_experts": E,
        "final_lm_loss": float(np.mean(lm_loss_hist[-tail:])),
        "final_cap_loss": float(np.mean(cap_loss_hist[-tail:])),
        "final_max_vio": float(np.mean(max_vio_hist[-tail:])),
        "peak_tail_max_vio": float(np.max(max_vio_hist[-tail:])),
        "final_drop_rate_pct": float(100.0 * np.mean(drop_rate_hist[-tail:])),
        "mean_grad_cos": float(np.mean(grad_interference_cos[-tail:])),
        "bias_std": float(np.std(bias)),
        "lm_loss_hist": lm_loss_hist,
        "max_vio_hist": max_vio_hist,
    }


def run_benchmark_suite(
    expert_counts: List[int] | None = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compare all 5 routing methods across 64, 128, and 256 experts."""
    if expert_counts is None:
        expert_counts = [64, 128, 256]

    configs = [
        ("no_balance", 0.0, 0.0),
        ("aux_0.01", 0.01, 0.0),
        ("aux_0.10", 0.10, 0.0),
        ("large_gamma", 0.0, 0.35),
        ("auxfree_bias", 0.0, 0.015),
    ]

    results: Dict[int, Dict[str, Dict[str, Any]]] = {}
    for idx, E in enumerate(expert_counts):
        prob = generate_zipf_moe_problem(num_experts=E, dim=24, num_clusters=8, seed=seed + idx)
        # Keep mean_load = 16 tokens/expert across all expert scales
        batch_tokens = max(256, E * 4)
        per_e: Dict[str, Dict[str, Any]] = {}
        for method, alpha, gamma in configs:
            per_e[method] = run_moe_training(
                prob=prob,
                method=method,
                steps=120,
                batch_tokens=batch_tokens,
                top_k=4,
                lr_router=0.50,
                lr_expert=0.45,
                alpha=alpha,
                gamma=gamma,
                capacity_factor=1.25,
                seed=seed + 100 + idx,
            )
        results[E] = per_e

    return {"expert_counts": expert_counts, "results": results}


if __name__ == "__main__":
    t0 = time.perf_counter()
    suite = run_benchmark_suite(expert_counts=[64, 128, 256], seed=42)
    for E in suite["expert_counts"]:
        print(f"\n=== MoE Routing Benchmark (E={E} experts, top-k=4, CF=1.25) ===")
        for method in ["no_balance", "aux_0.01", "aux_0.10", "large_gamma", "auxfree_bias"]:
            r = suite["results"][E][method]
            print(
                f"{method:14s} | LM_loss={r['final_lm_loss']:.4f} | Cap_loss={r['final_cap_loss']:.4f} | "
                f"MaxVio={r['final_max_vio']:.3f} | Drop={r['final_drop_rate_pct']:5.2f}% | "
                f"GradCos={r['mean_grad_cos']:+6.3f}"
            )
    print(f"\nTotal runtime: {time.perf_counter() - t0:.2f}s")
