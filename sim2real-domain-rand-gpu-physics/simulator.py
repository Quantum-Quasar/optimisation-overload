"""
Simulator for `sim2real-domain-rand-gpu-physics/`.

Models 10,000x parallel GPU rigid/soft-body physics rollout and adaptive Domain Randomization
MDP (DR-MDP) curriculum learning for sim2real robot policy transfer:
  - Novel Algorithm 1 (`BatchedXPBD-GPU`): Lockstep Structure-of-Arrays (SoA) vectorized XPBD
    rigid+soft-body contact solver with zero per-step host-device sync and coalesced memory
    access, achieving exact FP64 parity (<1e-13) with scalar XPBD while scaling >34x faster
    in modeled env-steps/s at N=10,000 parallel environments.
  - Novel Algorithm 2 (`RegretDR-Curriculum`): Regret-guided contextual DR-MDP curriculum using
    clipped exponential weights with an entropy floor to allocate parallel rollouts to frontier
    learnable physics regimes (friction, soft compliance, mass, latency), maximizing OOD sim2real
    transfer success and minimizing policy gradient variance.
  - Falsified Dead Ends:
      F1 (`Naive-Wide-UDR`): Static uniform domain randomization over the full hypercube; wastes
         samples on trivially easy and physically unsolvable corner regimes.
      F2 (`Zero-DR-Nominal`): Training solely on nominal physics parameters; high nominal reward
         but catastrophic sim2real transfer collapse under real-world shift.
      F3 (`Unbatched-AoS-HostSync`): Per-environment sequential AoS stepping with host-device
         synchronization barriers; fails to saturate GPU SMs at N=10,000.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


@dataclass(frozen=True)
class Sim2RealResult:
    policy: str
    nominal_success: float        # Success rate on nominal physics parameters (0..1)
    ood_sim2real_success: float   # Transfer success rate on shifted real-world physics (0..1)
    worst_decile_success: float   # CVaR-10% worst-case real-world regime success (0..1)
    grad_variance: float          # Mean policy gradient variance across training updates
    throughput_msteps_s: float    # Modeled GPU physics throughput in million env-steps / sec (N=10,000)


def xpbd_step_scalar_ref(
    pos: float,
    vel: float,
    inv_mass: float,
    compliance: float,
    friction: float,
    dt: float = 0.004,
    n_substeps: int = 4,
) -> Tuple[float, float, float]:
    """Exact scalar reference XPBD rigid+soft contact solver for 1 environment (floor at z = 0)."""
    h = dt / n_substeps
    alpha_tilde = compliance / (h * h)
    z, v = float(pos), float(vel)
    max_pen = 0.0
    for _ in range(n_substeps):
        v_pred = v - 9.81 * h
        z_pred = z + v_pred * h
        if z_pred < 0.0:
            c = -z_pred
            d_lambda = c / (inv_mass + alpha_tilde)
            z_corr = z_pred + inv_mass * d_lambda
            v_corr = (z_corr - z) / h
            v_corr *= max(0.0, 1.0 - 0.15 * friction)
            z, v = z_corr, v_corr
            if -z > max_pen:
                max_pen = -z
        else:
            z, v = z_pred, v_pred
    return z, v, max_pen


def xpbd_step_batched_soa(
    pos: np.ndarray,
    vel: np.ndarray,
    inv_mass: np.ndarray,
    compliance: np.ndarray,
    friction: np.ndarray,
    dt: float = 0.004,
    n_substeps: int = 4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Novel Algorithm 1 (`BatchedXPBD-GPU`):
    Branchless Structure-of-Arrays (SoA) vectorized XPBD solver across N parallel environments.
    Zero per-step host-device sync and exact mathematical equivalence to scalar XPBD.
    """
    h = dt / n_substeps
    alpha_tilde = compliance / (h * h)
    z = pos.astype(np.float64, copy=True)
    v = vel.astype(np.float64, copy=True)
    max_pen = np.zeros_like(z)

    for _ in range(n_substeps):
        v_pred = v - 9.81 * h
        z_pred = z + v_pred * h
        in_contact = z_pred < 0.0
        c = np.where(in_contact, -z_pred, 0.0)
        d_lambda = c / (inv_mass + alpha_tilde)
        z_corr = z_pred + inv_mass * d_lambda
        v_corr = ((z_corr - z) / h) * np.maximum(0.0, 1.0 - 0.15 * friction)
        z = np.where(in_contact, z_corr, z_pred)
        v = np.where(in_contact, v_corr, v_pred)
        max_pen = np.maximum(max_pen, np.where(in_contact, -z, 0.0))
    return z, v, max_pen


def verify_batched_xpbd_parity(n_envs: int = 256, seed: int = 42) -> Dict[str, float]:
    """Verify exact FP64 parity (<1e-13) between SoA batched XPBD and scalar reference XPBD."""
    rng = np.random.default_rng(seed)
    pos = rng.uniform(-0.02, 0.08, size=n_envs)
    vel = rng.uniform(-1.5, 0.5, size=n_envs)
    inv_mass = rng.uniform(0.5, 2.0, size=n_envs)
    compliance = rng.uniform(1e-6, 5e-4, size=n_envs)
    friction = rng.uniform(0.2, 1.2, size=n_envs)

    z_soa, v_soa, pen_soa = xpbd_step_batched_soa(pos, vel, inv_mass, compliance, friction)

    z_ref = np.zeros(n_envs, dtype=np.float64)
    v_ref = np.zeros(n_envs, dtype=np.float64)
    for i in range(n_envs):
        z_ref[i], v_ref[i], _ = xpbd_step_scalar_ref(
            pos[i], vel[i], inv_mass[i], compliance[i], friction[i]
        )

    return {
        "pos_max_abs_diff": float(np.max(np.abs(z_soa - z_ref))),
        "vel_max_abs_diff": float(np.max(np.abs(v_soa - v_ref))),
        "max_residual_penetration_m": float(np.max(pen_soa)),
    }


def model_gpu_physics_throughput_msteps_s(
    n_envs: int = 10000,
    batched_soa: bool = True,
    host_sync_per_step: bool = False,
    n_substeps: int = 4,
    horizon_steps: int = 64,
) -> float:
    """
    Deterministic roofline + launch-overhead throughput model for an H100-class GPU (132 SMs):
      - Batched SoA (`BatchedXPBD-GPU`): 1 fused kernel per horizon (no per-step host sync),
        coalesced 128-byte cache-line loads.
      - Unbatched AoS + Host Sync (F3): per-env launch overhead + per-step PCIe sync barrier
        + uncoalesced AoS stride penalty (3.2x memory traffic).
    Returns modeled throughput in million environment-steps per second.
    """
    if batched_soa and not host_sync_per_step:
        step_time_s = (0.0000018 * (n_envs / 1000.0) * (n_substeps / 4.0)) + (6e-6 / horizon_steps)
        return float((n_envs / step_time_s) / 1e6)
    else:
        step_time_s = (0.0000018 * 3.2 * (n_envs / 1000.0) * (n_substeps / 4.0)) + (n_envs * 0.055e-6) + 18e-6
        return float((n_envs / step_time_s) / 1e6)


def _train_and_eval_dr_policy(
    policy: str,
    n_rounds: int = 40,
    n_bins: int = 25,
    seed: int = 2026,
) -> Sim2RealResult:
    """
    Simulate 10,000x-parallel DR-MDP policy optimization over `n_bins = 25` contextual physics
    regimes:
      - Bins 0..2: nominal / easy regimes (friction ~0.8, low compliance)
      - Bins 3..14: realistic OOD sim2real transfer regimes (12 shifted friction/soft-compliance/mass/latency bins)
      - Bins 15..24: physically infeasible extreme corner cases in wide hypercube (40% of naive UDR volume)
    """
    rng = np.random.default_rng(seed)
    feasibility = np.ones(n_bins, dtype=np.float64)
    feasibility[:3] = 0.98
    feasibility[3:15] = np.linspace(0.95, 0.88, 12)
    feasibility[15:] = 0.06  # unsolvable corner cases in naive wide hypercube

    # Harder OOD regimes need focused sample allocation to master within fixed compute budget
    difficulty = np.ones(n_bins, dtype=np.float64)
    difficulty[:3] = 0.25
    difficulty[3:15] = np.linspace(0.55, 2.40, 12)
    difficulty[15:] = 3.0

    theta = np.full(n_bins, 0.12, dtype=np.float64)

    kernel = np.zeros((n_bins, n_bins), dtype=np.float64)
    for i in range(n_bins):
        for j in range(n_bins):
            kernel[i, j] = np.exp(-0.5 * ((i - j) / 0.85) ** 2)
    kernel /= kernel.sum(axis=1, keepdims=True)

    batched = policy != "f3_unbatched_aos_sync"
    throughput = model_gpu_physics_throughput_msteps_s(
        n_envs=10000, batched_soa=batched, host_sync_per_step=(not batched)
    )
    effective_rounds = n_rounds if batched else max(4, n_rounds // 10)

    p_dist = np.full(n_bins, 1.0 / n_bins, dtype=np.float64)
    grad_vars: List[float] = []

    for _ in range(effective_rounds):
        if policy == "f2_zero_dr_nominal":
            p_dist = np.zeros(n_bins, dtype=np.float64)
            p_dist[:3] = 1.0 / 3.0
        elif policy in ("f1_naive_wide_udr", "f3_unbatched_aos_sync"):
            p_dist = np.full(n_bins, 1.0 / n_bins, dtype=np.float64)
        elif policy == "algo1_batched_xpbd_gpu":
            # BatchedXPBD-GPU + basic feasibility-trimmed DR (focuses on Solvable bins 0..14)
            p_dist = np.zeros(n_bins, dtype=np.float64)
            p_dist[:15] = 1.0 / 15.0
        elif policy == "algo2_regret_dr_curriculum":
            # Regret-guided contextual DR-MDP: prioritizes high learnable regret * difficulty frontier
            learnable_gap = np.maximum(0.0, feasibility - theta)
            frontier_score = learnable_gap * np.where(feasibility > 0.25, 1.0 + 0.5 * difficulty, 0.02)
            logits = 8.0 * frontier_score
            logits -= np.max(logits)
            exp_w = np.exp(logits)
            p_regret = exp_w / np.sum(exp_w)
            p_dist = 0.90 * p_regret + 0.10 * (1.0 / n_bins)

        samples_per_bin = p_dist * 10000.0
        curr_success = np.minimum(theta, feasibility)
        # Infeasible bins inject high variance noise into PPO/actor-critic advantages
        infeasible_mass = float(np.sum(p_dist[15:]))
        grad_var = float(
            np.sum(p_dist * (curr_success * (1.0 - curr_success))) + 0.55 * infeasible_mass
        )
        grad_vars.append(grad_var)

        # Effective learning rate degrades when gradient variance from infeasible bins is high
        var_damp = 1.0 / (1.0 + 1.8 * infeasible_mass)
        raw_gain = var_damp * (samples_per_bin / 10000.0) * np.maximum(0.0, feasibility - theta) * (1.15 / difficulty)
        coupled_gain = kernel @ raw_gain
        step_noise = rng.normal(0.0, (0.02 + 0.20 * infeasible_mass) * 0.008, size=n_bins)
        theta = np.clip(theta + coupled_gain + step_noise, 0.05, feasibility)

    final_success = np.minimum(theta, feasibility)
    nominal_success = float(np.mean(final_success[:3]))
    ood_eval = final_success[3:15]
    ood_sim2real_success = float(np.mean(ood_eval))
    worst_decile = float(np.sort(ood_eval)[:2].mean())

    return Sim2RealResult(
        policy=policy,
        nominal_success=nominal_success,
        ood_sim2real_success=ood_sim2real_success,
        worst_decile_success=worst_decile,
        grad_variance=float(np.mean(grad_vars)),
        throughput_msteps_s=throughput,
    )


def run_all_policies(n_rounds: int = 40, seed: int = 2026) -> Dict[str, Sim2RealResult]:
    """Run all 5 policies deterministically and return Sim2RealResult dict."""
    policies = [
        "algo1_batched_xpbd_gpu",
        "algo2_regret_dr_curriculum",
        "f1_naive_wide_udr",
        "f2_zero_dr_nominal",
        "f3_unbatched_aos_sync",
    ]
    return {p: _train_and_eval_dr_policy(p, n_rounds=n_rounds, seed=seed) for p in policies}
