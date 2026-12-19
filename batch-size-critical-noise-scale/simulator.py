"""
Wave 58 Lab 5: batch-size-critical-noise-scale
Online Gradient Noise Scale (GNS) dynamic critical-batch-size controller
maximizing tokens/sec without crossing the sample-efficiency cliff.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


def estimate_two_scale_gns(
    g_small_sq_norm: float,
    g_big_sq_norm: float,
    b_small: int,
    b_big: int,
) -> tuple[float, float]:
    """
    Exact McCandlish et al. (2018) unbiased two-scale estimator of
    (S = tr(Sigma), G2 = ||G||^2) from two batch scales b_small < b_big:
      E[||G_B||^2] = ||G||^2 + tr(Sigma) / B
    Solving the 2x2 linear system gives unbiased S_hat and G2_hat.
    """
    denom = float(b_big - b_small)
    g2_hat = (b_big * g_big_sq_norm - b_small * g_small_sq_norm) / denom
    s_hat = (g_small_sq_norm - g_big_sq_norm) / (1.0 / b_small - 1.0 / b_big)
    return s_hat, g2_hat


def quantize_pow2_batch(b_raw: float, b_min: int = 16, b_max: int = 2048) -> int:
    b_clamped = max(float(b_min), min(float(b_max), b_raw))
    p = int(round(math.log2(b_clamped)))
    return max(b_min, min(b_max, 1 << p))


@dataclass
class ControllerResult:
    method: str
    reached_target: bool
    steps_to_target: int
    total_examples: int
    total_wall_time_s: float
    avg_examples_per_sec: float
    pareto_cost: float
    final_loss: float
    batch_switches: int
    mean_batch_size: float


def run_gns_controller(
    method: str,
    dim: int = 128,
    target_loss: float = 0.04,
    max_steps: int = 1200,
    b_min: int = 16,
    b_max: int = 2048,
    sigma_per_ex: float = 3.2,
    t_comm_ms: float = 12.0,
    t_compute_ms_per_ex: float = 0.04,
    seed: int = 42,
) -> ControllerResult:
    """
    Simulate stochastic optimization with natural >20x GNS growth over training.
    Wall-clock time per step models fixed AllReduce/launch latency `t_comm_ms`
    plus linear compute `t_compute_ms_per_ex * B`.
    """
    rng = np.random.default_rng(seed)
    idx = np.arange(1, dim + 1, dtype=np.float64)
    eigs = idx ** (-0.5)
    w_star = rng.standard_normal(dim) * 1.5
    w = np.zeros(dim, dtype=np.float64)

    # Optimal base step size for exact gradient (B -> inf)
    lr_inf = 0.38
    # EMA state for online two-scale GNS estimator
    ema_s = 0.0
    ema_g2 = 0.0
    ema_beta = 0.85

    cur_b = 32
    if method == "Fixed-MidBatch-256":
        cur_b = 256
    elif method == "MegaBatch-Past-Cliff":
        cur_b = 2048
    elif method == "TinyBatch-Starved-Throughput":
        cur_b = 16

    total_examples = 0
    total_wall_s = 0.0
    steps_taken = 0
    reached = False
    batch_switches = 0
    batch_history: list[int] = []

    def eval_loss(w_cur: np.ndarray) -> float:
        diff = w_cur - w_star
        return float(0.5 * np.mean(eigs * diff * diff))

    for step in range(1, max_steps + 1):
        steps_taken = step
        diff = w - w_star
        # Exact full-population gradient G(w)
        g_true = eigs * diff
        # True per-example gradient noise variance tr(Sigma) = dim * (sigma_per_ex / dim)^2
        # Split batch of size cur_b into 2 halves (cur_b // 2 each) to compute exact two-scale GNS at zero extra compute!
        b_half = max(1, cur_b // 2)
        noise_scale_half = sigma_per_ex / math.sqrt(b_half)
        g_h1 = g_true + rng.standard_normal(dim) * noise_scale_half
        g_h2 = g_true + rng.standard_normal(dim) * noise_scale_half
        g_big = 0.5 * (g_h1 + g_h2)

        # Two-scale unbiased GNS statistics from the two halves
        g_small_sq = 0.5 * (float(np.dot(g_h1, g_h1)) + float(np.dot(g_h2, g_h2)))
        g_big_sq = float(np.dot(g_big, g_big))
        s_raw, g2_raw = estimate_two_scale_gns(g_small_sq, g_big_sq, b_half, cur_b)

        # Update EMA of S and G2
        if step == 1:
            ema_s = max(s_raw, 1e-12)
            ema_g2 = max(g2_raw, 1e-12)
        else:
            ema_s = ema_beta * ema_s + (1.0 - ema_beta) * max(s_raw, 0.0)
            ema_g2 = ema_beta * ema_g2 + (1.0 - ema_beta) * max(g2_raw, 0.0)

        b_noise_ema = ema_s / max(ema_g2, 1e-12)
        # McCandlish optimal LR scaling: lr(B) = lr_inf * B / (B + B_noise)
        # Using true instantaneous B_noise for step stability on fixed baselines, and estimated B_noise for controllers
        true_s = dim * (sigma_per_ex ** 2)
        true_g2 = float(np.dot(g_true, g_true))
        true_b_noise = true_s / max(true_g2, 1e-12)
        # Use standard B / (B + B_noise) scaling (controllers use their own estimate!)
        b_ref = b_noise_ema if method in ("Online-GNS-CritBatch-Controller", "Pareto-Cost-GNS-Controller") else true_b_noise
        if method == "Unsmoothed-SingleStep-GNS":
            # Raw noisy single-step ratio without EMA or denominator floor
            b_noise_raw = max(s_raw, 1e-12) / max(abs(g2_raw), 1e-12)
            b_ref = b_noise_raw

        lr_step = lr_inf * (cur_b / (cur_b + b_ref))
        # Stability cap for safety
        lr_step = min(lr_step, 0.95)
        w = w - lr_step * g_big

        total_examples += cur_b
        total_wall_s += (t_comm_ms + t_compute_ms_per_ex * cur_b) / 1000.0
        batch_history.append(cur_b)

        loss = eval_loss(w)
        if loss <= target_loss:
            reached = True
            break

        # Controller batch-size update for next step
        next_b = cur_b
        if method == "Online-GNS-CritBatch-Controller":
            # Target B(t) = 1.0 * B_noise_hat(t), quantized to power-of-2 with hysteresis
            cand = quantize_pow2_batch(b_noise_ema, b_min=b_min, b_max=b_max)
            # Only switch when ratio differs by >= 2x (prevents thrashing)
            if cand >= 2 * cur_b or cand * 2 <= cur_b:
                next_b = cand
        elif method == "Pareto-Cost-GNS-Controller":
            # Compute-and-time Pareto knee: B*(t) = sqrt(lambda_t * B_noise_hat(t)) tuned for joint cost
            # Minimizes E + lambda * WallTime where lambda = 4000 ex/s
            b_opt = math.sqrt((t_comm_ms / t_compute_ms_per_ex) * max(b_noise_ema, 1.0))
            next_b = quantize_pow2_batch(b_opt, b_min=b_min, b_max=b_max)
        elif method == "Unsmoothed-SingleStep-GNS":
            # Thrashing: raw single-step estimate with no EMA or hysteresis
            b_noise_raw = max(s_raw, 1e-12) / max(abs(g2_raw), 1e-12)
            next_b = quantize_pow2_batch(b_noise_raw, b_min=b_min, b_max=b_max)

        if next_b != cur_b:
            batch_switches += 1
            cur_b = next_b

    final_loss = eval_loss(w)
    avg_ex_per_sec = total_examples / max(total_wall_s, 1e-9)
    # Combined Pareto cost = total_examples + 5000 * total_wall_time_s (balancing GPU-hours & wall-clock)
    pareto_cost = total_examples + 5000.0 * total_wall_s
    return ControllerResult(
        method=method,
        reached_target=reached,
        steps_to_target=steps_taken,
        total_examples=total_examples,
        total_wall_time_s=total_wall_s,
        avg_examples_per_sec=avg_ex_per_sec,
        pareto_cost=pareto_cost,
        final_loss=final_loss,
        batch_switches=batch_switches,
        mean_batch_size=float(np.mean(batch_history)),
    )


def run_all(seed: int = 42) -> dict[str, ControllerResult]:
    methods = [
        "Fixed-MidBatch-256",
        "Online-GNS-CritBatch-Controller",
        "Pareto-Cost-GNS-Controller",
        "MegaBatch-Past-Cliff",
        "TinyBatch-Starved-Throughput",
        "Unsmoothed-SingleStep-GNS",
    ]
    return {m: run_gns_controller(m, seed=seed) for m in methods}


if __name__ == "__main__":
    res = run_all()
    print(f"{'Method':<32} {'Steps':>6} {'Examples':>10} {'Wall(s)':>8} {'Ex/s':>9} {'Pareto':>10} {'Sw':>4}")
    for m, r in res.items():
        print(
            f"{m:<32} {r.steps_to_target:6d} {r.total_examples:10d} {r.total_wall_time_s:8.3f} "
            f"{r.avg_examples_per_sec:9.1f} {r.pareto_cost:10.1f} {r.batch_switches:4d}"
        )
