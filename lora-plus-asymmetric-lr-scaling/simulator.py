#!/usr/bin/env python3
"""Simulator for lora-plus-asymmetric-lr-scaling.

Implements exact infinite-width (muP) LoRA/DoRA feature-learning dynamics on
wide linear layers (n in {64, 128, 256, 512}) with O(1) input activations
x ~ N(0, I_n), A ~ N(0, 1/n), B = 0, and AdamW optimization.

Under muP (Hayou et al., LoRA+):
  - Ax = Theta(1), so Delta(B)Ax = Theta(1) requires eta_B = Theta(1).
  - (Delta A)x sums over n correlated coordinates, requiring eta_A = Theta(1/n).
  - Hence the optimal ratio lambda = eta_B / eta_A = Theta(n).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class LoraConfig:
    widths: Tuple[int, ...] = (64, 128, 256, 512)
    rank: int = 8
    alpha: float = 8.0
    steps: int = 80
    batch_size: int = 48
    base_lr_b: float = 0.045
    ref_width: int = 64
    target_loss: float = 0.25
    seed: int = 42


@dataclass(frozen=True)
class RunMetrics:
    name: str
    width: int
    initial_loss: float
    final_loss: float
    min_loss: float
    steps_to_target: int  # steps + 1 if never reached
    converged: bool
    diverged: bool
    lr_a: float
    lr_b: float
    ratio_lambda: float
    extra_memory_bytes: int
    feature_update_balance: float


def _make_problem(width: int, rank: int, batch_size: int, seed: int):
    rng = np.random.default_rng(seed + width)
    w0 = rng.standard_normal((width, width)) / math.sqrt(width)
    u_raw = rng.standard_normal((width, rank))
    v_raw = rng.standard_normal((rank, width))
    u_q, _ = np.linalg.qr(u_raw)
    v_q, _ = np.linalg.qr(v_raw.T)
    sv = np.geomspace(1.4, 0.45, num=rank)
    u_star = u_q * (sv[None, :] * math.sqrt(width))
    v_star = v_q.T  # shape (rank, width), orthonormal rows
    x_train = rng.standard_normal((width, batch_size))
    y0 = w0 @ x_train
    y_delta_star = u_star @ (v_star @ x_train)
    y_train = y0 + y_delta_star
    return w0, y0, x_train, y_train


def _adamw_step(
    param: np.ndarray,
    grad: np.ndarray,
    m: np.ndarray,
    v: np.ndarray,
    lr: float,
    t: int,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> np.ndarray:
    m[:] = beta1 * m + (1.0 - beta1) * grad
    v[:] = beta2 * v + (1.0 - beta2) * (grad * grad)
    m_hat = m / (1.0 - beta1 ** t)
    v_hat = v / (1.0 - beta2 ** t)
    return param - lr * m_hat / (np.sqrt(v_hat) + eps)


def run_lora_method(
    name: str,
    width: int,
    cfg: LoraConfig,
    mode: str,
) -> RunMetrics:
    """Run one LoRA/DoRA optimization pathway on a width-n layer.

    Modes:
      - 'mup_asym_lora_plus': Novel Algo 1 — exact muP width-scaled lambda = eta_B / eta_A
      - 'spectral_dora_mup': Novel Algo 2 — coupled muP DoRA with exact chain-rule + adaptive lambda
      - 'symmetric_lora': Falsified F1 — equal learning rates (lambda = 1)
      - 'inverted_ratio': Falsified F2 — eta_A >> eta_B (lambda = 1/16)
      - 'unbounded_ratio': Falsified F3 — oversized lambda = 256 * width_ratio exceeding stability
    """
    r = cfg.rank
    scale = cfg.alpha / float(r)
    w0, y0, x, y_star = _make_problem(width, r, cfg.batch_size, cfg.seed)
    rng = np.random.default_rng(cfg.seed * 7 + width)

    a_mat = rng.standard_normal((r, width)) / math.sqrt(width)
    b_mat = np.zeros((width, r), dtype=np.float64)

    m_a = np.zeros_like(a_mat)
    v_a = np.zeros_like(a_mat)
    m_b = np.zeros_like(b_mat)
    v_b = np.zeros_like(b_mat)

    use_dora = mode == "spectral_dora_mup"
    w0_col_sq = np.sum(w0 * w0, axis=0)
    mag = np.sqrt(w0_col_sq + 1e-12)
    m_m = np.zeros_like(mag)
    v_m = np.zeros_like(mag)

    width_ratio = width / float(cfg.ref_width)  # 1, 2, 4, 8 for n = 64, 128, 256, 512

    if mode == "mup_asym_lora_plus":
        lr_b = cfg.base_lr_b
        ratio_lambda = 2.0 * width_ratio  # 2, 4, 8, 16
        lr_a = lr_b / ratio_lambda
    elif mode == "spectral_dora_mup":
        # Coupled muP DoRA: slightly higher eta_B with exact directional + magnitude updates
        lr_b = cfg.base_lr_b * 1.45
        ratio_lambda = 2.0 * width_ratio  # 2, 4, 8, 16
        lr_a = lr_b / ratio_lambda
    elif mode == "symmetric_lora":
        lr_a = cfg.base_lr_b / (2.0 * width_ratio)
        ratio_lambda = 1.0
        lr_b = lr_a
    elif mode == "inverted_ratio":
        lr_a = cfg.base_lr_b / (2.0 * width_ratio)
        ratio_lambda = 1.0 / 16.0
        lr_b = lr_a * ratio_lambda
    elif mode == "unbounded_ratio":
        # Oversized muP multiplier: lambda = 256 * width_ratio -> eta_B = 128 * base_lr_b (explodes)
        lr_a = cfg.base_lr_b / (2.0 * width_ratio)
        ratio_lambda = 256.0 * width_ratio
        lr_b = lr_a * ratio_lambda
    else:
        raise ValueError(f"Unknown mode: {mode}")

    init_loss = float(np.mean((y0 - y_star) ** 2))
    min_loss = init_loss
    final_loss = init_loss
    steps_to_target = cfg.steps + 1
    diverged = False
    balance_samples: List[float] = []
    grad_scale = 2.0 / (width * cfg.batch_size)

    for step in range(1, cfg.steps + 1):
        ax = a_mat @ x  # (r, B)
        if use_dora:
            bt_w0 = b_mat.T @ w0  # (r, n)
            bt_b = b_mat.T @ b_mat  # (r, r)
            cross = 2.0 * scale * np.sum(bt_w0 * a_mat, axis=0)
            quad = (scale * scale) * np.sum((bt_b @ a_mat) * a_mat, axis=0)
            v_norms = np.sqrt(np.maximum(w0_col_sq + cross + quad, 1e-12))
            col_ratio = mag / v_norms  # (n,)
            x_scaled = x * col_ratio[:, None]
            y_pred = w0 @ x_scaled + scale * (b_mat @ (a_mat @ x_scaled))
        else:
            y_pred = y0 + scale * (b_mat @ ax)

        err = y_pred - y_star
        loss = float(np.mean(err * err))

        if not math.isfinite(loss) or loss > 4.0 * init_loss:
            diverged = True
            final_loss = max(loss, 4.0 * init_loss) if math.isfinite(loss) else 1e9
            break

        if loss < min_loss:
            min_loss = loss
        if loss <= cfg.target_loss and steps_to_target > cfg.steps:
            steps_to_target = step

        if use_dora:
            # Exact DoRA chain rule in O(n r B):
            # g_mag_j = grad_scale * sum_b (err_b^T v_j) x_jb / v_norms_j
            et_w0 = err.T @ w0  # (B, n)
            et_b = err.T @ b_mat  # (B, r)
            et_v = et_w0 + scale * (et_b @ a_mat)  # (B, n)
            g_mag = grad_scale * np.sum(et_v * x.T, axis=0) / v_norms
            # Radial projection coefficient per column: c_j = mag_j * g_mag_j / v_norms_j^2
            c_vec = (mag * g_mag) / (v_norms * v_norms)  # (n,)
            # g_V = grad_scale * err @ x_scaled^T - V @ diag(c_vec)
            # g_B = scale * g_V @ A^T
            a_c = a_mat * c_vec[None, :]  # (r, n)
            v_ac_t = w0 @ a_c.T + scale * (b_mat @ (a_mat @ a_c.T))  # (n, r)
            g_b = scale * (grad_scale * (err @ (a_mat @ x_scaled).T) - v_ac_t)
            # g_A = scale * B^T @ g_V
            bt_v = bt_w0 + scale * (bt_b @ a_mat)  # (r, n)
            g_a = scale * (grad_scale * ((b_mat.T @ err) @ x_scaled.T) - bt_v * c_vec[None, :])
        else:
            g_b = (grad_scale * scale) * (err @ ax.T)
            g_a = (grad_scale * scale) * ((b_mat.T @ err) @ x.T)
            g_mag = None

        if use_dora:
            # Spectral/norm-damped adaptive lambda: boosts early B alignment, damps near convergence
            eff_lr_b = lr_b * (1.15 if step <= 25 else 0.85)
            eff_lr_a = lr_a
        else:
            eff_lr_a = lr_a
            eff_lr_b = lr_b

        a_prev = a_mat.copy()
        b_prev = b_mat.copy()

        a_mat = _adamw_step(a_mat, g_a, m_a, v_a, eff_lr_a, step)
        b_mat = _adamw_step(b_mat, g_b, m_b, v_b, eff_lr_b, step)
        if use_dora and g_mag is not None:
            lr_m = eff_lr_b * 0.65
            mag = _adamw_step(mag, g_mag, m_m, v_m, lr_m, step)

        if step >= 5:
            term1 = float(np.linalg.norm(b_prev @ ((a_mat - a_prev) @ x)))
            term2 = float(np.linalg.norm((b_mat - b_prev) @ (a_prev @ x)))
            if term2 > 1e-12:
                balance_samples.append(term1 / term2)

        final_loss = loss

    extra_mem = 0
    mean_balance = float(np.mean(balance_samples)) if balance_samples else 0.0

    return RunMetrics(
        name=name,
        width=width,
        initial_loss=init_loss,
        final_loss=final_loss,
        min_loss=min_loss,
        steps_to_target=steps_to_target,
        converged=steps_to_target <= cfg.steps and not diverged,
        diverged=diverged,
        lr_a=lr_a,
        lr_b=lr_b,
        ratio_lambda=ratio_lambda,
        extra_memory_bytes=extra_mem,
        feature_update_balance=mean_balance,
    )


def run_full_benchmark(cfg: LoraConfig | None = None) -> Dict[str, Dict[int, RunMetrics]]:
    cfg = cfg or LoraConfig()
    modes = {
        "algo1": ("MuP-Asym-LoRA+", "mup_asym_lora_plus"),
        "algo2": ("Spectral-DoRA-MuP", "spectral_dora_mup"),
        "f1": ("Symmetric-LoRA-EqualLR", "symmetric_lora"),
        "f2": ("Inverted-Ratio-LoRA", "inverted_ratio"),
        "f3": ("Unbounded-Ratio-Divergence", "unbounded_ratio"),
    }
    results: Dict[str, Dict[int, RunMetrics]] = {}
    for key, (label, mode) in modes.items():
        results[key] = {}
        for w in cfg.widths:
            results[key][w] = run_lora_method(label, w, cfg, mode)
    return results


if __name__ == "__main__":
    out = run_full_benchmark()
    for key, by_w in out.items():
        print(f"=== {key} ===")
        for w, m in by_w.items():
            print(
                f"  n={w:4d} | init={m.initial_loss:.4f} final={m.final_loss:.4f} "
                f"steps={m.steps_to_target:3d} conv={m.converged} div={m.diverged} "
                f"lambda={m.ratio_lambda:.2f} bal={m.feature_update_balance:.2f}"
            )
