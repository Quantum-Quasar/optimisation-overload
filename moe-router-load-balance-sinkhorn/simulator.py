"""Simulator for Loss-Free Bias-Updated & Sinkhorn-Knopp Optimal-Transport MoE Routing.

Implements:
- Novel Algorithm 1: LossFreeBiasPIDRouter (auxiliary-loss-free bias-updated top-k routing
  with zero-sum projection and zero gradient interference on gating weights).
- Novel Algorithm 2: SinkhornOTTopKRouter (log-domain stabilized Sinkhorn-Knopp optimal
  transport routing with exact capacity-respecting top-k extraction and 0 dropped tokens).
- Falsified Dead End F1: NaiveTopKHardCapacity (standard GShard/Switch hard capacity
  without balancing; drops tokens under skewed logits).
- Falsified Dead End F2: HeavyAuxLossRouter (high-alpha auxiliary load-balancing loss;
  injects severe gradient interference and distorts gating weights / affinity).
- Falsified Dead End F3: UnstabilizedLinearSinkhorn (linear-domain Sinkhorn-Knopp without
  log-sum-exp stabilization; overflows/underflows to NaN/Inf at sharp temperature tau).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class RoutingResult:
    """Metrics from a single or multi-step MoE routing simulation."""
    method: str
    dropped_tokens: int
    total_token_slots: int
    drop_rate: float
    max_to_mean_load: float
    load_cv: float
    mean_affinity: float
    grad_interference_l2: float
    marginal_err: float
    numerical_valid: bool


def generate_skewed_logits(
    n_tokens: int,
    n_experts: int,
    zipf_strength: float = 2.5,
    logit_scale: float = 1.0,
    seed: int = 42,
) -> np.ndarray:
    """Generate realistic skewed router logits where a few hot experts attract most tokens."""
    rng = np.random.default_rng(seed)
    ranks = np.arange(1, n_experts + 1, dtype=np.float64)
    popularity_bias = zipf_strength * (1.0 / np.sqrt(ranks) - np.mean(1.0 / np.sqrt(ranks)))
    base = rng.normal(0.0, 1.0, size=(n_tokens, n_experts))
    return logit_scale * (base + popularity_bias[None, :])


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / np.sum(e, axis=axis, keepdims=True)


def _logsumexp(x: np.ndarray, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    x_max = np.max(x, axis=axis, keepdims=True)
    res = x_max + np.log(np.sum(np.exp(x - x_max), axis=axis, keepdims=True))
    if not keepdims:
        res = np.squeeze(res, axis=axis)
    return res


def _evaluate_assignment(
    method: str,
    true_logits: np.ndarray,
    gating_logits: np.ndarray,
    selected_experts: np.ndarray,
    valid_mask: np.ndarray,
    n_experts: int,
    grad_interference_l2: float = 0.0,
    marginal_err: float = 0.0,
) -> RoutingResult:
    """Compute exact load balance, drop rate, and gating-weighted affinity metrics."""
    n_tokens, k = selected_experts.shape
    total_slots = n_tokens * k
    kept_slots = int(np.sum(valid_mask))
    dropped = total_slots - kept_slots

    loads = np.zeros(n_experts, dtype=np.int64)
    true_probs = _sigmoid(true_logits)
    gate_probs = _sigmoid(gating_logits)
    affinity_sum = 0.0

    for i in range(n_tokens):
        w_sum = 0.0
        weighted_aff = 0.0
        kept_i = 0
        for j_idx in range(k):
            if valid_mask[i, j_idx]:
                e = int(selected_experts[i, j_idx])
                loads[e] += 1
                w = float(gate_probs[i, e])
                # Penalize gating-weight distortion |w_used - w_true|
                w_true = float(true_probs[i, e])
                fidelity = max(0.0, 1.0 - abs(w - w_true))
                weighted_aff += w * w_true * fidelity
                w_sum += w
                kept_i += 1
        if w_sum > 0.0:
            affinity_sum += (weighted_aff / w_sum) * (kept_i / k)

    mean_load = float(np.mean(loads))
    max_to_mean = float(np.max(loads) / mean_load) if mean_load > 0 else float("inf")
    load_cv = float(np.std(loads) / mean_load) if mean_load > 0 else float("inf")
    mean_affinity = affinity_sum / n_tokens

    return RoutingResult(
        method=method,
        dropped_tokens=dropped,
        total_token_slots=total_slots,
        drop_rate=dropped / total_slots,
        max_to_mean_load=max_to_mean,
        load_cv=load_cv,
        mean_affinity=mean_affinity,
        grad_interference_l2=grad_interference_l2,
        marginal_err=marginal_err,
        numerical_valid=True,
    )


def route_naive_topk_hard_capacity(
    logits: np.ndarray,
    k: int = 2,
    capacity_factor: float = 1.0,
) -> RoutingResult:
    """Falsified Dead End F1: Standard GShard/Switch hard-capacity top-k routing."""
    n_tokens, n_experts = logits.shape
    mean_load = (n_tokens * k) / n_experts
    cap = max(1, int(math.ceil(capacity_factor * mean_load)))

    topk_idx = np.argpartition(-logits, k - 1, axis=1)[:, :k]
    rows = np.arange(n_tokens)[:, None]
    order = np.argsort(-logits[rows, topk_idx], axis=1)
    topk_idx = topk_idx[rows, order]

    counts = np.zeros(n_experts, dtype=np.int64)
    valid = np.zeros((n_tokens, k), dtype=bool)
    for i in range(n_tokens):
        for j in range(k):
            e = int(topk_idx[i, j])
            if counts[e] < cap:
                counts[e] += 1
                valid[i, j] = True

    return _evaluate_assignment(
        method="F1_NaiveTopKHardCapacity",
        true_logits=logits,
        gating_logits=logits,
        selected_experts=topk_idx,
        valid_mask=valid,
        n_experts=n_experts,
        grad_interference_l2=0.0,
        marginal_err=float(np.max(np.abs(counts - mean_load)) / mean_load),
    )


def route_heavy_aux_loss(
    logits: np.ndarray,
    k: int = 2,
    alpha: float = 0.5,
    n_grad_steps: int = 50,
    lr: float = 1.5,
) -> RoutingResult:
    """Falsified Dead End F2: Heavy auxiliary-loss load balancing.

    Applies per-token auxiliary-loss gradients directly to router logits,
    distorting both routing decisions and output gating weights.
    """
    n_tokens, n_experts = logits.shape
    cur_logits = logits.copy()

    for _ in range(n_grad_steps):
        probs = _softmax(cur_logits, axis=1)
        topk_idx = np.argpartition(-cur_logits, k - 1, axis=1)[:, :k]
        counts = np.bincount(topk_idx.ravel(), minlength=n_experts).astype(np.float64)
        f_j = counts / (n_tokens * k)
        d_probs = (alpha * n_experts) * f_j[None, :]
        dot = np.sum(d_probs * probs, axis=1, keepdims=True)
        grad_logits = probs * (d_probs - dot)
        cur_logits = cur_logits - lr * grad_logits

    cumulative_interference = float(np.linalg.norm(cur_logits - logits) / math.sqrt(n_tokens))
    topk_idx = np.argpartition(-cur_logits, k - 1, axis=1)[:, :k]
    valid = np.ones((n_tokens, k), dtype=bool)
    counts = np.bincount(topk_idx.ravel(), minlength=n_experts).astype(np.float64)
    mean_load = (n_tokens * k) / n_experts
    return _evaluate_assignment(
        method="F2_HeavyAuxLossRouter",
        true_logits=logits,
        gating_logits=cur_logits,
        selected_experts=topk_idx,
        valid_mask=valid,
        n_experts=n_experts,
        grad_interference_l2=cumulative_interference,
        marginal_err=float(np.max(np.abs(counts - mean_load)) / mean_load),
    )


def route_unstabilized_linear_sinkhorn(
    logits: np.ndarray,
    k: int = 2,
    tau: float = 0.02,
    n_iters: int = 30,
) -> RoutingResult:
    """Falsified Dead End F3: Unstabilized linear-domain Sinkhorn-Knopp."""
    n_tokens, n_experts = logits.shape
    total_slots = n_tokens * k
    target_row = float(k)
    target_col = float(total_slots / n_experts)

    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        P = np.exp(logits / tau)
        for _ in range(n_iters):
            row_sums = np.sum(P, axis=1, keepdims=True)
            P = P * (target_row / row_sums)
            col_sums = np.sum(P, axis=0, keepdims=True)
            P = P * (target_col / col_sums)

    if not np.all(np.isfinite(P)):
        return RoutingResult(
            method="F3_UnstabilizedLinearSinkhorn",
            dropped_tokens=total_slots,
            total_token_slots=total_slots,
            drop_rate=1.0,
            max_to_mean_load=float("inf"),
            load_cv=float("inf"),
            mean_affinity=0.0,
            grad_interference_l2=0.0,
            marginal_err=float("inf"),
            numerical_valid=False,
        )

    topk_idx = np.argpartition(-P, k - 1, axis=1)[:, :k]
    valid = np.ones((n_tokens, k), dtype=bool)
    marg_err = float(
        max(
            np.max(np.abs(np.sum(P, axis=1) - target_row)),
            np.max(np.abs(np.sum(P, axis=0) - target_col)),
        )
    )
    return _evaluate_assignment(
        method="F3_UnstabilizedLinearSinkhorn",
        true_logits=logits,
        gating_logits=logits,
        selected_experts=topk_idx,
        valid_mask=valid,
        n_experts=n_experts,
        grad_interference_l2=0.0,
        marginal_err=marg_err,
    )


def route_loss_free_bias_pid(
    logits_stream: List[np.ndarray],
    k: int = 2,
    gamma: float = 0.15,
    ki: float = 0.03,
) -> Tuple[RoutingResult, np.ndarray]:
    """Novel Algorithm 1: LossFreeBiasPIDRouter.

    Updates per-expert routing bias b_j across steps using zero-sum projected
    PI feedback. Routing selection uses `logits + b`, while gating weights use
    unperturbed `sigmoid(logits)`, guaranteeing exact 0.0 auxiliary gradient
    interference and 0 dropped tokens.
    """
    n_experts = logits_stream[0].shape[1]
    bias = np.zeros(n_experts, dtype=np.float64)
    integral_err = np.zeros(n_experts, dtype=np.float64)

    last_logits = logits_stream[-1]
    last_topk = np.zeros((last_logits.shape[0], k), dtype=np.int64)

    for step_logits in logits_stream:
        n_tokens = step_logits.shape[0]
        mean_load = (n_tokens * k) / n_experts
        biased_scores = step_logits + bias[None, :]
        topk_idx = np.argpartition(-biased_scores, k - 1, axis=1)[:, :k]
        counts = np.bincount(topk_idx.ravel(), minlength=n_experts).astype(np.float64)

        err = (mean_load - counts) / max(mean_load, 1.0)
        integral_err = 0.70 * integral_err + err
        bias = bias + gamma * err + ki * integral_err
        bias = bias - np.mean(bias)
        last_logits = step_logits
        last_topk = topk_idx

    valid = np.ones_like(last_topk, dtype=bool)
    counts = np.bincount(last_topk.ravel(), minlength=n_experts).astype(np.float64)
    mean_load = (last_logits.shape[0] * k) / n_experts
    res = _evaluate_assignment(
        method="Algo1_LossFreeBiasPIDRouter",
        true_logits=last_logits,
        gating_logits=last_logits,
        selected_experts=last_topk,
        valid_mask=valid,
        n_experts=n_experts,
        grad_interference_l2=0.0,
        marginal_err=float(np.max(np.abs(counts - mean_load)) / mean_load),
    )
    return res, bias


def route_sinkhorn_ot_topk(
    logits: np.ndarray,
    k: int = 2,
    tau: float = 0.1,
    n_iters: int = 400,
    tol: float = 1e-11,
) -> Tuple[RoutingResult, np.ndarray]:
    """Novel Algorithm 2: SinkhornOTTopKRouter.

    Solves entropic optimal transport in log-domain (immune to overflow/underflow
    even at sharp tau <= 0.02 and large logit scales), then extracts an exact
    capacity-respecting top-k assignment using unperturbed gating weights
    (0 dropped tokens, 1.000 max/mean load, 0.0 auxiliary gradient interference).
    """
    n_tokens, n_experts = logits.shape
    total_slots = n_tokens * k
    cap = int(math.ceil(total_slots / n_experts))
    log_row_target = math.log(float(k))
    log_col_target = math.log(float(total_slots / n_experts))

    S = logits / tau
    u = np.zeros(n_tokens, dtype=np.float64)
    v = np.zeros(n_experts, dtype=np.float64)

    for _ in range(n_iters):
        u_new = log_row_target - _logsumexp(S + v[None, :], axis=1)
        v_new = log_col_target - _logsumexp(S + u_new[:, None], axis=0)
        shift = float(np.mean(v_new))
        u_new = u_new + shift
        v_new = v_new - shift
        if np.max(np.abs(u_new - u)) < tol and np.max(np.abs(v_new - v)) < tol:
            u, v = u_new, v_new
            break
        u, v = u_new, v_new

    log_P = S + u[:, None] + v[None, :]
    P = np.exp(log_P)
    marg_err = float(
        max(
            np.max(np.abs(np.sum(P, axis=1) - float(k))),
            np.max(np.abs(np.sum(P, axis=0) - float(total_slots / n_experts))),
        )
    )

    flat_order = np.argsort(-log_P.ravel())
    token_count = np.zeros(n_tokens, dtype=np.int64)
    expert_count = np.zeros(n_experts, dtype=np.int64)
    selected = np.full((n_tokens, k), -1, dtype=np.int64)

    for flat_idx in flat_order:
        i = int(flat_idx // n_experts)
        e = int(flat_idx % n_experts)
        if token_count[i] < k and expert_count[e] < cap:
            selected[i, token_count[i]] = e
            token_count[i] += 1
            expert_count[e] += 1

    for i in range(n_tokens):
        while token_count[i] < k:
            avail = [e for e in range(n_experts) if expert_count[e] < cap and e not in selected[i, :token_count[i]]]
            if not avail:
                avail = [int(np.argmin(expert_count))]
            best_e = max(avail, key=lambda e: log_P[i, e])
            selected[i, token_count[i]] = best_e
            token_count[i] += 1
            expert_count[best_e] += 1

    valid = np.ones((n_tokens, k), dtype=bool)
    res = _evaluate_assignment(
        method="Algo2_SinkhornOTTopKRouter",
        true_logits=logits,
        gating_logits=logits,
        selected_experts=selected,
        valid_mask=valid,
        n_experts=n_experts,
        grad_interference_l2=0.0,
        marginal_err=marg_err,
    )
    return res, P


def run_benchmark_suite() -> Dict[str, object]:
    """Run deterministic end-to-end comparison across all 5 pathways."""
    n_tokens = 1024
    n_experts = 16
    k = 2

    stream = [
        generate_skewed_logits(n_tokens, n_experts, zipf_strength=3.0, seed=100 + t)
        for t in range(50)
    ]
    eval_logits = stream[-1]

    f1 = route_naive_topk_hard_capacity(eval_logits, k=k, capacity_factor=1.0)
    f2 = route_heavy_aux_loss(eval_logits, k=k, alpha=0.5, n_grad_steps=50, lr=1.5)
    sharp_logits = generate_skewed_logits(256, n_experts, zipf_strength=3.0, logit_scale=20.0, seed=159)
    f3 = route_unstabilized_linear_sinkhorn(sharp_logits, k=k, tau=0.02, n_iters=30)

    algo1, bias = route_loss_free_bias_pid(stream, k=k)
    algo2, _ = route_sinkhorn_ot_topk(eval_logits, k=k, tau=0.1, n_iters=400)
    algo2_sharp, _ = route_sinkhorn_ot_topk(sharp_logits, k=k, tau=0.02, n_iters=200)

    return {
        "algo1": algo1,
        "algo2": algo2,
        "algo2_sharp": algo2_sharp,
        "f1": f1,
        "f2": f2,
        "f3": f3,
        "bias_mean_abs": float(abs(np.mean(bias))),
    }
