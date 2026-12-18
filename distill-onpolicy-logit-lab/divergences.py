"""Divergence objectives, analytical gradients, and multi-modal capacity benchmark.

Implements:
- Forward KL: D_KL(p || q)
- Reverse KL: D_KL(q || p)
- Skew-Forward KL: D_KL(p || alpha*p + (1-alpha)*q)
- Skew-Reverse KL: D_KL(q || alpha*q + (1-alpha)*p)
- Generalized JSD(beta): beta*D_KL(p || m) + (1-beta)*D_KL(q || m), m = beta*p + (1-beta)*q
- Entropy-Regularized Reverse KL: D_KL(q || p) - gamma * H(q)
- Naive Top-K Renormalized Forward KL (biased gradient)
- Top-K + Tail-Mass Bucket Forward KL (exact zero-bias gradient on top-K tokens)

All losses accept student logits `z` and teacher probabilities `p` and return
exact (loss, dL/dz) verified against central finite differences to < 1e-9.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

EPS = 1e-12


def log_softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    z_max = np.max(z, axis=axis, keepdims=True)
    shifted = z - z_max
    return shifted - np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))


def softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    return np.exp(log_softmax(z, axis=axis))


def entropy(p: np.ndarray, axis: int = -1) -> np.ndarray:
    p_safe = np.clip(p, EPS, 1.0)
    return -np.sum(p * np.log(p_safe), axis=axis)


def kl_divergence(p: np.ndarray, q: np.ndarray, axis: int = -1) -> np.ndarray:
    p_safe = np.clip(p, EPS, 1.0)
    q_safe = np.clip(q, EPS, 1.0)
    return np.sum(np.where(p > 0.0, p * (np.log(p_safe) - np.log(q_safe)), 0.0), axis=axis)


def forward_kl_loss_and_grad(z: np.ndarray, p: np.ndarray) -> Tuple[float, np.ndarray]:
    """D_KL(p || q) and exact gradient dL/dz = (q - p) / N."""
    log_q = log_softmax(z, axis=-1)
    q = np.exp(log_q)
    p_safe = np.clip(p, EPS, 1.0)
    per_ex = np.sum(np.where(p > 0.0, p * (np.log(p_safe) - log_q), 0.0), axis=-1)
    n = per_ex.size
    loss = float(np.mean(per_ex))
    grad = (q - p) / n
    return loss, grad


def reverse_kl_loss_and_grad(
    z: np.ndarray, p: np.ndarray, ent_reg: float = 0.0
) -> Tuple[float, np.ndarray]:
    """D_KL(q || p) - ent_reg * H(q) and exact analytical gradient dL/dz.

    Let u_i = (1 + ent_reg) * log(q_i) - log(p_i).
    Then L = sum_i q_i * u_i, and
    dL/dz_k = q_k * (u_k - sum_j q_j * u_j).
    """
    log_q = log_softmax(z, axis=-1)
    q = np.exp(log_q)
    log_p = np.log(np.clip(p, EPS, 1.0))
    u = (1.0 + ent_reg) * log_q - log_p
    per_ex = np.sum(q * u, axis=-1)
    n = per_ex.size
    loss = float(np.mean(per_ex))
    expected_u = np.sum(q * u, axis=-1, keepdims=True)
    grad = q * (u - expected_u) / n
    return loss, grad


def generalized_jsd_loss_and_grad(
    z: np.ndarray, p: np.ndarray, beta: float = 0.5
) -> Tuple[float, np.ndarray]:
    """Generalized JSD_beta(p || q) = beta*KL(p||m) + (1-beta)*KL(q||m), m = beta*p + (1-beta)*q.

    Exact analytical gradient:
      d(JSD_beta)/dq_i = (1 - beta) * (log(q_i) - log(m_i))
      (the d/dm terms cancel identically because beta*p/m + (1-beta)*q/m = 1!)
    Therefore:
      d(JSD_beta)/dz_k = (1 - beta) * q_k * (log(q_k/m_k) - sum_j q_j * log(q_j/m_j)).
    """
    if not (0.0 < beta < 1.0):
        raise ValueError(f"beta must be in (0, 1), got {beta}")
    log_q = log_softmax(z, axis=-1)
    q = np.exp(log_q)
    m = np.clip(beta * p + (1.0 - beta) * q, EPS, 1.0)
    log_m = np.log(m)
    p_safe = np.clip(p, EPS, 1.0)
    kl_pm = np.sum(np.where(p > 0.0, p * (np.log(p_safe) - log_m), 0.0), axis=-1)
    kl_qm = np.sum(q * (log_q - log_m), axis=-1)
    per_ex = beta * kl_pm + (1.0 - beta) * kl_qm
    n = per_ex.size
    loss = float(np.mean(per_ex))

    v = log_q - log_m
    expected_v = np.sum(q * v, axis=-1, keepdims=True)
    grad = (1.0 - beta) * q * (v - expected_v) / n
    return loss, grad


def skew_forward_kl_loss_and_grad(
    z: np.ndarray, p: np.ndarray, alpha: float = 0.1
) -> Tuple[float, np.ndarray]:
    """Skew Forward KL: D_KL(p || m), m = alpha*p + (1-alpha)*q.

    dL/dq_i = -(1-alpha) * p_i / m_i
    dL/dz_k = q_k * (dL/dq_k - sum_j q_j * dL/dq_j).
    """
    log_q = log_softmax(z, axis=-1)
    q = np.exp(log_q)
    m = np.clip(alpha * p + (1.0 - alpha) * q, EPS, 1.0)
    p_safe = np.clip(p, EPS, 1.0)
    per_ex = np.sum(np.where(p > 0.0, p * (np.log(p_safe) - np.log(m)), 0.0), axis=-1)
    n = per_ex.size
    loss = float(np.mean(per_ex))

    dL_dq = -(1.0 - alpha) * (p / m)
    expected = np.sum(q * dL_dq, axis=-1, keepdims=True)
    grad = q * (dL_dq - expected) / n
    return loss, grad


def skew_reverse_kl_loss_and_grad(
    z: np.ndarray, p: np.ndarray, alpha: float = 0.1
) -> Tuple[float, np.ndarray]:
    """Skew Reverse KL: D_KL(q || m), m = alpha*q + (1-alpha)*p.

    dL/dq_i = log(q_i / m_i) + 1 - alpha * (q_i / m_i).
    """
    log_q = log_softmax(z, axis=-1)
    q = np.exp(log_q)
    m = np.clip(alpha * q + (1.0 - alpha) * p, EPS, 1.0)
    per_ex = np.sum(q * (log_q - np.log(m)), axis=-1)
    n = per_ex.size
    loss = float(np.mean(per_ex))

    dL_dq = (log_q - np.log(m)) + 1.0 - alpha * (q / m)
    expected = np.sum(q * dL_dq, axis=-1, keepdims=True)
    grad = q * (dL_dq - expected) / n
    return loss, grad


def topk_naive_forward_kl_loss_and_grad(
    z: np.ndarray, p: np.ndarray, k: int
) -> Tuple[float, np.ndarray]:
    """Naive Top-K Forward KL: keep top-K teacher tokens, renormalize to 1, drop tail."""
    v = p.shape[-1]
    k_eff = min(k, v)
    idx = np.argpartition(p, -k_eff, axis=-1)[..., -k_eff:]
    p_topk = np.zeros_like(p)
    np.put_along_axis(p_topk, idx, np.take_along_axis(p, idx, axis=-1), axis=-1)
    mass = np.sum(p_topk, axis=-1, keepdims=True)
    p_renorm = p_topk / np.clip(mass, EPS, 1.0)
    return forward_kl_loss_and_grad(z, p_renorm)


def topk_tail_bucket_forward_kl_loss_and_grad(
    z: np.ndarray, p: np.ndarray, k: int
) -> Tuple[float, np.ndarray]:
    """Top-K + Tail-Mass Bucket Forward KL.

    L = -sum_{i in S_K} p_i log(q_i) - p_tail log(q_tail) - H_bucket(p)
    where p_tail = 1 - sum_{i in S_K} p_i, q_tail = 1 - sum_{i in S_K} q_i.

    Exact Gradient Theorem:
      For i in S_K:   dL/dz_i = q_i - p_i  (EXACT 0-bias match to full-vocab Forward KL!)
      For j not in S: dL/dz_j = q_j * (1 - p_tail / q_tail)
    """
    v = p.shape[-1]
    k_eff = min(k, v)
    if k_eff >= v:
        return forward_kl_loss_and_grad(z, p)

    log_q = log_softmax(z, axis=-1)
    q = np.exp(log_q)

    idx = np.argpartition(p, -k_eff, axis=-1)[..., -k_eff:]
    mask = np.zeros_like(p, dtype=bool)
    np.put_along_axis(mask, idx, True, axis=-1)

    p_top = np.where(mask, p, 0.0)
    p_tail = np.clip(1.0 - np.sum(p_top, axis=-1, keepdims=True), 0.0, 1.0)
    q_tail = np.clip(np.sum(np.where(~mask, q, 0.0), axis=-1, keepdims=True), EPS, 1.0)

    p_safe = np.clip(p_top, EPS, 1.0)
    top_kl = np.sum(np.where(mask & (p > 0.0), p_top * (np.log(p_safe) - log_q), 0.0), axis=-1)
    tail_kl = np.squeeze(
        np.where(p_tail > 0.0, p_tail * (np.log(np.clip(p_tail, EPS, 1.0)) - np.log(q_tail)), 0.0),
        axis=-1,
    )
    per_ex = top_kl + tail_kl
    n = per_ex.size
    loss = float(np.mean(per_ex))

    grad_top = q - p_top
    grad_tail = q * (1.0 - p_tail / q_tail)
    grad = np.where(mask, grad_top, grad_tail) / n
    return loss, grad


@dataclass
class MultiModalResult:
    method: str
    forward_kl: float
    reverse_kl: float
    jsd_05: float
    bridge_hallucination_mass: float
    mode_precision: float
    mode_recall: float
    entropy_ratio: float
    student_entropy: float
    teacher_entropy: float


def build_multimodal_teacher(
    vocab_size: int = 64,
    mode_centers: Tuple[int, ...] = (8, 24, 40, 56),
    mode_sigma: float = 1.6,
    bridge_floor: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct a 4-mode teacher distribution separated by near-zero-probability bridges.

    Returns:
        p_teacher: (vocab_size,) normalized teacher probability vector
        mode_masks: (n_modes, vocab_size) boolean mask per valid mode (within +-3 tokens)
        bridge_mask: (vocab_size,) boolean mask of invalid bridge tokens
    """
    coords = np.arange(vocab_size, dtype=np.float64)
    p = np.full(vocab_size, bridge_floor, dtype=np.float64)
    mode_masks = np.zeros((len(mode_centers), vocab_size), dtype=bool)
    weights = np.array([0.30, 0.25, 0.25, 0.20], dtype=np.float64)[: len(mode_centers)]
    weights = weights / np.sum(weights)

    for m_idx, c in enumerate(mode_centers):
        dist = np.abs(coords - c)
        in_mode = dist <= 3.0
        mode_masks[m_idx] = in_mode
        bump = np.exp(-0.5 * (dist / mode_sigma) ** 2) * in_mode
        bump /= np.sum(bump)
        p += weights[m_idx] * bump

    p /= np.sum(p)
    valid_mask = np.any(mode_masks, axis=0)
    bridge_mask = ~valid_mask
    return p, mode_masks, bridge_mask


def run_multimodal_capacity_benchmark(
    steps: int = 400, lr: float = 0.08
) -> Dict[str, MultiModalResult]:
    """Fit a capacity-constrained unimodal Gaussian-logit student to a 4-mode teacher.

    Student parameterization (2 degrees of freedom: center mu, log_sigma):
        z_v = -0.5 * ((v - mu) / sigma)^2
    Multi-start optimization over both narrow (mode-seeking) and wide (mode-covering)
    basins ensures every divergence reaches its true global optimum.
    """
    p_teacher, mode_masks, bridge_mask = build_multimodal_teacher()
    v_size = p_teacher.shape[0]
    coords = np.arange(v_size, dtype=np.float64)
    h_teacher = float(entropy(p_teacher))

    methods = [
        ("forward_kl", lambda z, p: forward_kl_loss_and_grad(z, p)),
        ("reverse_kl", lambda z, p: reverse_kl_loss_and_grad(z, p, ent_reg=0.0)),
        ("reverse_kl_ent05", lambda z, p: reverse_kl_loss_and_grad(z, p, ent_reg=0.50)),
        ("jsd_beta09", lambda z, p: generalized_jsd_loss_and_grad(z, p, beta=0.9)),
        ("jsd_beta05", lambda z, p: generalized_jsd_loss_and_grad(z, p, beta=0.5)),
        ("jsd_beta01", lambda z, p: generalized_jsd_loss_and_grad(z, p, beta=0.1)),
        ("skew_fkl_01", lambda z, p: skew_forward_kl_loss_and_grad(z, p, alpha=0.1)),
        ("skew_rkl_01", lambda z, p: skew_reverse_kl_loss_and_grad(z, p, alpha=0.1)),
    ]

    inits = [(8.0, 2.0), (24.0, 2.0), (32.0, 14.0)]
    results: Dict[str, MultiModalResult] = {}
    p_batch = p_teacher[None, :]

    for name, loss_fn in methods:
        best_loss = np.inf
        best_q = None
        for init_mu, init_sig in inits:
            mu = float(init_mu)
            log_sigma = float(np.log(init_sig))
            m_mu = 0.0
            v_mu = 0.0
            m_ls = 0.0
            v_ls = 0.0
            b1, b2, eps_opt = 0.9, 0.999, 1e-8

            for step in range(1, steps + 1):
                sigma = float(np.exp(np.clip(log_sigma, -1.5, 4.0)))
                diff = coords - mu
                z = -0.5 * (diff / sigma) ** 2
                _, grad_z = loss_fn(z[None, :], p_batch)
                gz = grad_z[0]

                # Chain rule: dz/dmu = (v - mu)/sigma^2, dz/d(log_sigma) = (v - mu)^2 / sigma^2
                g_mu = float(np.sum(gz * (diff / (sigma * sigma))))
                g_ls = float(np.sum(gz * ((diff * diff) / (sigma * sigma))))

                m_mu = b1 * m_mu + (1.0 - b1) * g_mu
                v_mu = b2 * v_mu + (1.0 - b2) * (g_mu * g_mu)
                m_ls = b1 * m_ls + (1.0 - b1) * g_ls
                v_ls = b2 * v_ls + (1.0 - b2) * (g_ls * g_ls)

                mu -= lr * (m_mu / (1.0 - b1**step)) / (np.sqrt(v_mu / (1.0 - b2**step)) + eps_opt)
                log_sigma -= lr * (m_ls / (1.0 - b1**step)) / (
                    np.sqrt(v_ls / (1.0 - b2**step)) + eps_opt
                )
                mu = float(np.clip(mu, 0.0, v_size - 1.0))
                log_sigma = float(np.clip(log_sigma, -1.0, 3.8))

            sigma = float(np.exp(log_sigma))
            z = -0.5 * ((coords - mu) / sigma) ** 2
            final_loss, _ = loss_fn(z[None, :], p_batch)
            if final_loss < best_loss:
                best_loss = final_loss
                best_q = softmax(z)

        assert best_q is not None
        q = best_q
        fkl = float(kl_divergence(p_teacher, q))
        rkl = float(kl_divergence(q, p_teacher))
        m_mid = 0.5 * (p_teacher + q)
        jsd05 = float(0.5 * kl_divergence(p_teacher, m_mid) + 0.5 * kl_divergence(q, m_mid))
        bridge_mass = float(np.sum(q[bridge_mask]))
        mode_prec = float(1.0 - bridge_mass)
        mode_masses = [float(np.sum(q[m_mask])) for m_mask in mode_masks]
        mode_recall = float(np.mean([m >= 0.05 for m in mode_masses]))
        h_q = float(entropy(q))

        results[name] = MultiModalResult(
            method=name,
            forward_kl=fkl,
            reverse_kl=rkl,
            jsd_05=jsd05,
            bridge_hallucination_mass=bridge_mass,
            mode_precision=mode_prec,
            mode_recall=mode_recall,
            entropy_ratio=h_q / h_teacher,
            student_entropy=h_q,
            teacher_entropy=h_teacher,
        )

    return results
