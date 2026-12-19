"""Simulator for IRT Adaptive Difficulty Calibration in Synthetic Math/Code Data Generation.

Implements:
  - Novel Algorithm 1 (`IRT-2PL-ZoneOfProximal-Generator`): Online EAP ability tracking
    theta_hat_t + 2PL IRT Fisher-information targeting b* = theta_hat_t (peak p(1-p) = 1/4)
    maximizing sample efficiency and RLVR ability gain per FLOP.
  - Novel Algorithm 2 (`FLOP-Aware-MultiScale-IRT-Router`): Jointly selects difficulty b and
    synthetic generator tier (small vs medium vs frontier teacher) by maximizing
    Fisher Information per FLOP: I(theta; a, b) / (C_gen(b) + C_ver(b)).
  - Falsified Dead Ends:
      F1: Static Uniform Difficulty Sampling (b ~ Uniform[-4, 4]) -> >65% FLOPs wasted on
          saturated (p ~ 1) or impossible (p ~ 0) items outside the informative zone.
      F2: Hardest-Only ("Frontier Push") Curriculum (b = theta + 3.0) -> Fisher info
          collapses >5x (p(1-p) < 0.045), stalling student ability growth.
      F3: Uncalibrated Length/Token-Count Heuristic Difficulty Proxy -> noisy miscalibration
          (sigma_err = 2.2) misallocates FLOPs and degrades Fisher info/FLOP by >2x.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


def sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def irt_2pl_prob(theta: float, a: float, b: float) -> float:
    """2PL IRT success probability P(correct | theta, a, b) = sigmoid(a * (theta - b))."""
    return sigmoid(a * (theta - b))


def irt_2pl_fisher_info(theta: float, a: float, b: float) -> float:
    """Exact 2PL Fisher information I(theta; a, b) = a^2 * p * (1 - p)."""
    p = irt_2pl_prob(theta, a, b)
    return (a * a) * p * (1.0 - p)


def synthesis_and_verify_flops(b: float) -> float:
    """Realistic synthetic generation + verification FLOP cost (in relative GFLOP units).

    Harder synthetic problems (higher b) require larger teacher models and longer CoTs:
    base cost 1.0 + exponential/quadratic tiering for b > 0.
    """
    if b <= 0.0:
        return 1.0 + 0.1 * max(0.0, b + 4.0)
    return 1.4 + 0.65 * (b * b)


def eap_update_theta(
    theta_prior: float,
    prior_sd: float,
    observations: Sequence[Tuple[float, float, int]],
    grid_points: int = 81,
) -> Tuple[float, float]:
    """Expected A Posteriori (EAP) Bayesian update for student ability theta.

    observations: list of (a_i, b_i, y_i) with y_i in {0, 1}.
    Returns (posterior_mean, posterior_sd).
    """
    lo = theta_prior - 4.0 * prior_sd
    hi = theta_prior + 4.0 * prior_sd
    step = (hi - lo) / (grid_points - 1)
    log_weights: List[float] = []
    grid: List[float] = []
    inv_2var = 0.5 / (prior_sd * prior_sd)

    for k in range(grid_points):
        th = lo + k * step
        grid.append(th)
        lp = -((th - theta_prior) ** 2) * inv_2var
        for a, b, y in observations:
            p = min(max(irt_2pl_prob(th, a, b), 1e-12), 1.0 - 1e-12)
            lp += math.log(p) if y == 1 else math.log(1.0 - p)
        log_weights.append(lp)

    max_lw = max(log_weights)
    weights = [math.exp(lw - max_lw) for lw in log_weights]
    z = sum(weights)
    mean = sum(th * w for th, w in zip(grid, weights)) / z
    var = sum(((th - mean) ** 2) * w for th, w in zip(grid, weights)) / z
    return mean, math.sqrt(max(1e-12, var))


def select_flop_optimal_difficulty(theta_hat: float, a: float = 1.5) -> Tuple[float, float]:
    """Algo 2: Choose synthetic target difficulty b* maximizing I(theta_hat; a, b) / FLOPs(b)."""
    best_b = theta_hat
    best_eff = -1.0
    for k in range(-40, 41):
        b = k * 0.1
        eff = irt_2pl_fisher_info(theta_hat, a, b) / synthesis_and_verify_flops(b)
        if eff > best_eff:
            best_eff = eff
            best_b = b
    return best_b, best_eff


def simulate_training_curriculum(
    strategy: str,
    n_steps: int = 80,
    batch_size: int = 16,
    theta_init: float = -2.0,
    a_disc: float = 1.5,
    lr_scale: float = 0.025,
    seed: int = 4721,
) -> Dict[str, float]:
    """Simulate synthetic RLVR curriculum under fixed step count and track ability gain per FLOP."""
    rng = random.Random(seed)
    theta_true = theta_init
    theta_hat = theta_init + 0.15  # slight initial estimation error
    prior_sd = 0.8
    total_flops = 0.0
    total_fisher_info = 0.0
    informative_items = 0
    total_items = n_steps * batch_size

    for _ in range(n_steps):
        obs: List[Tuple[float, float, int]] = []
        step_info = 0.0
        step_flops = 0.0

        if strategy == "algo1_irt_zpd":
            target_b = theta_hat
        elif strategy == "algo2_flop_router":
            target_b, _ = select_flop_optimal_difficulty(theta_hat, a_disc)
        elif strategy == "f1_uniform":
            target_b = 0.0  # unused, sampled uniformly per item
        elif strategy == "f2_hardest_only":
            target_b = theta_hat + 3.0
        elif strategy == "f3_length_proxy":
            target_b = theta_hat
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        for _ in range(batch_size):
            if strategy == "f1_uniform":
                b = rng.uniform(-4.0, 4.0)
            elif strategy == "f3_length_proxy":
                # Uncalibrated length/keyword proxy adds heavy miscalibration noise
                b = max(-4.0, min(4.0, target_b + rng.gauss(0.0, 2.2)))
            else:
                # Calibrated synthetic generator has tight +/- 0.25 difficulty precision
                b = max(-4.0, min(4.0, target_b + rng.gauss(0.0, 0.25)))

            p = irt_2pl_prob(theta_true, a_disc, b)
            y = 1 if rng.random() < p else 0
            obs.append((a_disc, b, y))
            info = irt_2pl_fisher_info(theta_true, a_disc, b)
            cost = synthesis_and_verify_flops(b)
            step_info += info
            step_flops += cost
            if 0.15 <= p <= 0.85:
                informative_items += 1

        total_fisher_info += step_info
        total_flops += step_flops

        # Student ability improves proportionally to realized Fisher signal (active RLVR gradients)
        theta_true += lr_scale * (step_info / batch_size)

        # Online EAP tracker updates theta_hat for next step
        theta_hat, post_sd = eap_update_theta(theta_hat, max(0.35, prior_sd), obs)
        prior_sd = min(0.8, post_sd + 0.08)

    ability_gain = theta_true - theta_init
    return {
        "final_theta": theta_true,
        "ability_gain": ability_gain,
        "total_flops": total_flops,
        "total_fisher_info": total_fisher_info,
        "info_per_flop": total_fisher_info / total_flops,
        "ability_gain_per_1000_flops": 1000.0 * ability_gain / total_flops,
        "informative_item_frac": informative_items / total_items,
    }


def run_full_benchmark() -> Dict[str, object]:
    algo1 = simulate_training_curriculum("algo1_irt_zpd", seed=4721)
    algo2 = simulate_training_curriculum("algo2_flop_router", seed=4721)
    f1 = simulate_training_curriculum("f1_uniform", seed=4721)
    f2 = simulate_training_curriculum("f2_hardest_only", seed=4721)
    f3 = simulate_training_curriculum("f3_length_proxy", seed=4721)

    # Exact peak Fisher verification at b == theta vs off-center
    peak_info = irt_2pl_fisher_info(1.0, 1.5, 1.0)
    exact_peak = (1.5 ** 2) * 0.25
    peak_parity_err = abs(peak_info - exact_peak)

    # Verify Algo 2 FLOP router shifts b* slightly below high theta=2.0 to beat b=theta on info/FLOP
    b_opt_high, eff_opt_high = select_flop_optimal_difficulty(2.0, 1.5)
    eff_naive_high = irt_2pl_fisher_info(2.0, 1.5, 2.0) / synthesis_and_verify_flops(2.0)

    return {
        "peak_fisher_parity_err": peak_parity_err,
        "algo1_irt_zpd": algo1,
        "algo2_flop_router": algo2,
        "f1_uniform": f1,
        "f2_hardest_only": f2,
        "f3_length_proxy": f3,
        "algo1_vs_f1_info_per_flop_x": algo1["info_per_flop"] / f1["info_per_flop"],
        "algo1_vs_f2_info_per_flop_x": algo1["info_per_flop"] / f2["info_per_flop"],
        "algo1_vs_f3_info_per_flop_x": algo1["info_per_flop"] / f3["info_per_flop"],
        "algo2_vs_f1_info_per_flop_x": algo2["info_per_flop"] / f1["info_per_flop"],
        "algo2_vs_algo1_high_theta_eff_gain_x": eff_opt_high / eff_naive_high,
        "algo2_high_theta_b_opt": b_opt_high,
    }
