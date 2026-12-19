"""Deterministic NumPy Actor-Learner RL Simulator (`StaleGuard-AsyncRL`).

Compares four RL post-training architectures across G in {64, 128, 256, 512} GPUs:
  1. `sync_ppo_grpo`: Synchronous PPO/GRPO (tau=0, severe actor/learner idle bubbles + straggler wait).
  2. `unbounded_async`: Unbounded Async RL (no staleness cap -> KL explosion & reward collapse).
  3. `naive_unclipped_is`: Async RL with staleness cap but unclipped IS -> variance explosion.
  4. `staleguard_async`: `StaleGuard-AsyncRL` (hard staleness cap tau <= tau_max + V-trace
     truncated IS rho_bar = min(rho, c_bar) + closed-form optimal weight-sync cadence K*).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Literal, Tuple

import numpy as np


@dataclass(frozen=True)
class RLClusterConfig:
    total_gpus: int
    actor_fraction: float = 0.625  # 62.5% actor GPUs (rollout), 37.5% learner GPUs (train)
    avg_rollout_ms: float = 420.0  # Mean rollout generation latency per batch
    learner_step_ms: float = 340.0  # Learner forward/backward/optimizer step time
    base_sync_ms: float = 28.0  # Base weight broadcast latency at G=64 (scales with log2(G/64))
    step_kl_eps: float = 0.0022  # Per-step KL drift coefficient (KL ~ tau^2 * eps)
    kl_safe_budget: float = 0.05  # Max safe KL before policy entropy collapse
    c_bar: float = 1.5  # V-trace IS truncation ceiling (variance <= c_bar^2 = 2.25)
    tau_max: int = 4  # Hard staleness cap (4^2 * 0.0022 = 0.0352 <= 0.05)
    pipeline_lag: int = 1  # Minimum in-flight async queue lag
    stale_cost_lambda_ms: float = 14.0  # Equivalent ms/step penalty per unit sync cadence K

    @property
    def sync_ms(self) -> float:
        """NCCL weight broadcast latency from learner to all actor GPUs (scales with log2(G))."""
        scale = 1.0 + 0.55 * math.log2(max(1.0, self.total_gpus / 64.0))
        return self.base_sync_ms * scale

    @property
    def straggler_factor(self) -> float:
        """p99 rollout straggler multiplier for CoT/reasoning length tail (grows with G)."""
        return 2.35 + 0.25 * math.log2(max(1.0, self.total_gpus / 64.0))


@dataclass(frozen=True)
class SimMetrics:
    strategy: str
    total_gpus: int
    cadence_k: int
    mean_staleness_tau: float
    max_staleness_tau: float
    mean_kl_drift: float
    max_kl_drift: float
    is_variance: float
    gpu_utilization: float
    step_time_ms: float
    effective_throughput_sps: float  # Steps per second weighted by sample efficiency
    final_reward: float
    converged: bool


StrategyName = Literal[
    "sync_ppo_grpo",
    "unbounded_async",
    "naive_unclipped_is",
    "staleguard_async",
]


def compute_optimal_cadence_k(cfg: RLClusterConfig) -> int:
    """Closed-form AM-GM optimal weight-sync cadence K* = round(sqrt(T_sync / lambda)),
    clamped to [1, tau_max - pipeline_lag + 1] so staleness never breaches tau_max."""
    k_cont = math.sqrt(cfg.sync_ms / cfg.stale_cost_lambda_ms)
    k_max_safe = max(1, cfg.tau_max - cfg.pipeline_lag + 1)
    return max(1, min(k_max_safe, int(round(k_cont))))


def simulate_rl_run(
    cfg: RLClusterConfig,
    strategy: StrategyName,
    num_steps: int = 120,
    cadence_override: int | None = None,
    seed: int = 2026,
) -> SimMetrics:
    """Deterministic NumPy simulation of actor-learner RL training dynamics & hardware timing."""
    rng = np.random.default_rng(seed + cfg.total_gpus)

    if strategy == "sync_ppo_grpo":
        k_sync = 1
        t_roll_max = cfg.avg_rollout_ms * cfg.straggler_factor
        step_time_ms = t_roll_max + cfg.learner_step_ms + cfg.sync_ms
        # Actors busy only for avg_rollout_ms / step_time_ms; learners busy only for learner_step_ms / step_time_ms
        actor_util = cfg.avg_rollout_ms / step_time_ms
        learner_util = cfg.learner_step_ms / step_time_ms
        gpu_util = cfg.actor_fraction * actor_util + (1.0 - cfg.actor_fraction) * learner_util
        tau_samples = np.zeros(num_steps, dtype=np.float64)
    else:
        if strategy == "staleguard_async":
            k_sync = cadence_override if cadence_override is not None else compute_optimal_cadence_k(cfg)
            tau_cap = cfg.tau_max
        elif strategy == "naive_unclipped_is":
            k_sync = cadence_override if cadence_override is not None else compute_optimal_cadence_k(cfg)
            tau_cap = cfg.tau_max
        elif strategy == "unbounded_async":
            # Unbounded async uses large sync interval / no staleness rejection -> lag accumulates
            k_sync = cadence_override if cadence_override is not None else 8
            tau_cap = 1000
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        # Asynchronous overlap: actors & learners run concurrently; sync amortized over K steps
        body_ms = max(cfg.avg_rollout_ms, cfg.learner_step_ms)
        amort_sync_ms = cfg.sync_ms / k_sync
        # Small rejection/re-queue overhead (~3.5%) when hard staleness cap filters rare extreme stragglers
        gate_oh_ms = 0.035 * body_ms if tau_cap <= cfg.tau_max else 0.0
        step_time_ms = body_ms + amort_sync_ms + gate_oh_ms

        actor_util = min(0.98, cfg.avg_rollout_ms / step_time_ms)
        learner_util = min(0.98, cfg.learner_step_ms / step_time_ms)
        gpu_util = cfg.actor_fraction * actor_util + (1.0 - cfg.actor_fraction) * learner_util

        # Generate deterministic rollout staleness lags tau_t:
        # Base lag = pipeline_lag + (step % k_sync) + random straggler jitter
        step_idx = np.arange(num_steps)
        sync_phase = step_idx % k_sync
        if strategy == "unbounded_async":
            # Heavy-tail straggler queue buildup without staleness cap
            jitter = rng.exponential(scale=4.5, size=num_steps)
            tau_samples = cfg.pipeline_lag + sync_phase + jitter
        else:
            jitter = rng.exponential(scale=0.6, size=num_steps)
            tau_samples = np.minimum(tau_cap, cfg.pipeline_lag + sync_phase + jitter)

    # Compute per-step KL drift and importance-sampling variance across 256 rollout samples/step
    kl_per_step = (tau_samples ** 2) * cfg.step_kl_eps
    mean_kl = float(np.mean(kl_per_step))
    max_kl = float(np.max(kl_per_step))

    # Simulate importance ratios rho = exp(log_rho) where log_rho ~ N(-KL, 2*KL)
    # Note: E[rho] = 1, E[rho^2] = exp(2*KL) for exact log-normal off-policy ratios
    n_mc = 256
    z = rng.standard_normal((num_steps, n_mc))
    sigma = np.sqrt(2.0 * kl_per_step)[:, None]
    mu_log = -kl_per_step[:, None]
    log_rho = np.clip(mu_log + sigma * z, -20.0, 20.0)
    rho = np.exp(log_rho)

    if strategy == "staleguard_async":
        rho_eff = np.minimum(rho, cfg.c_bar)
        is_var = float(np.mean(np.var(rho_eff, axis=1)))
        # Exact theoretical ceiling: Var(min(rho, c_bar)) <= E[min(rho, c_bar)^2] <= c_bar^2
    elif strategy == "sync_ppo_grpo":
        rho_eff = np.ones_like(rho)
        is_var = 0.0
    elif strategy == "naive_unclipped_is":
        # Unclipped sequence-level IS over T=128 reasoning tokens:
        # Var(prod_{t=1}^T rho_t) = exp(2 * T * KL_tok) - 1 -> exponential variance explosion!
        t_seq = 128.0
        kl_seq = kl_per_step[:, None] * t_seq
        log_rho_seq = np.clip(-kl_seq + np.sqrt(2.0 * kl_seq) * z, -20.0, 12.0)
        rho_seq = np.exp(log_rho_seq)
        is_var = float(np.mean(np.var(rho_seq, axis=1)))
    else:  # unbounded_async
        rho_eff = np.minimum(rho, cfg.c_bar)
        is_var = float(np.mean(np.var(rho_eff, axis=1)))

    # Policy learning trajectory (0.0 -> 1.0 normalized task reward over `num_steps`):
    # Progress per step is penalized by (a) off-policy KL bias past kl_safe_budget, and
    # (b) gradient variance inflation 1 / (1 + 0.08 * is_var).
    reward = 0.0
    for t in range(num_steps):
        kl_t = float(kl_per_step[t])
        if strategy == "naive_unclipped_is":
            # Severe unclipped IS variance destabilizes updates
            grad_noise = float(rng.normal(0.0, 0.045 * math.sqrt(min(500.0, is_var))))
            eff_lr = 0.032 / (1.0 + 0.06 * min(1000.0, is_var))
            reward = max(-0.5, min(1.0, reward + eff_lr * (1.0 - reward) + grad_noise))
        elif strategy == "unbounded_async":
            # Beyond kl_safe_budget, off-policy drift actively degrades policy (KL collapse)
            if kl_t > cfg.kl_safe_budget:
                collapse_pen = 0.14 * (kl_t - cfg.kl_safe_budget)
                reward = max(0.0, reward - collapse_pen + 0.008 * (1.0 - reward))
            else:
                reward = min(1.0, reward + 0.030 * (1.0 - reward))
        elif strategy == "sync_ppo_grpo":
            reward = min(1.0, reward + 0.033 * (1.0 - reward))
        else:  # staleguard_async
            # Bounded staleness + V-trace truncation preserves ~96-98% per-step sample efficiency
            bias_pen = 0.12 * kl_t
            var_factor = 1.0 / (1.0 + 0.02 * is_var)
            eff_lr = max(0.015, (0.033 * var_factor) - bias_pen)
            reward = min(1.0, reward + eff_lr * (1.0 - reward))

    converged = (reward >= 0.90) and (max_kl <= cfg.kl_safe_budget * 1.15) and (is_var <= cfg.c_bar ** 2)
    # Effective throughput = steps/sec * (final_reward / 0.98) if converged else 0
    raw_sps = 1000.0 / step_time_ms
    eff_sps = raw_sps * max(0.0, reward) if converged else raw_sps * max(0.0, reward) * 0.15

    return SimMetrics(
        strategy=strategy,
        total_gpus=cfg.total_gpus,
        cadence_k=k_sync,
        mean_staleness_tau=float(np.mean(tau_samples)),
        max_staleness_tau=float(np.max(tau_samples)),
        mean_kl_drift=mean_kl,
        max_kl_drift=max_kl,
        is_variance=is_var,
        gpu_utilization=gpu_util,
        step_time_ms=step_time_ms,
        effective_throughput_sps=eff_sps,
        final_reward=reward,
        converged=converged,
    )


def run_gpu_scale_sweep() -> List[Dict[str, object]]:
    """Sweep 64, 128, 256, 512 GPUs comparing all 4 strategies."""
    rows: List[Dict[str, object]] = []
    for g in (64, 128, 256, 512):
        cfg = RLClusterConfig(total_gpus=g)
        sync_m = simulate_rl_run(cfg, "sync_ppo_grpo")
        sg_m = simulate_rl_run(cfg, "staleguard_async")
        unb_m = simulate_rl_run(cfg, "unbounded_async")
        unclip_m = simulate_rl_run(cfg, "naive_unclipped_is")

        rows.append(
            {
                "gpus": g,
                "k_star": sg_m.cadence_k,
                "sync_ms": sync_m.step_time_ms,
                "sg_ms": sg_m.step_time_ms,
                "speedup_vs_sync": sync_m.step_time_ms / sg_m.step_time_ms,
                "sync_util_pct": sync_m.gpu_utilization * 100.0,
                "sg_util_pct": sg_m.gpu_utilization * 100.0,
                "sg_max_kl": sg_m.max_kl_drift,
                "sg_is_var": sg_m.is_variance,
                "sg_reward": sg_m.final_reward,
                "sync_reward": sync_m.final_reward,
                "unb_max_kl": unb_m.max_kl_drift,
                "unb_reward": unb_m.final_reward,
                "unclip_is_var": unclip_m.is_variance,
                "unclip_reward": unclip_m.final_reward,
            }
        )
    return rows


def format_sweep(rows: List[Dict[str, object]]) -> str:
    lines = [
        "=== StaleGuard-AsyncRL Scale Sweep (64..512 GPUs) ===",
        f"{'GPUs':>4} | {'K*':>2} | {'Sync ms':>8} | {'SG ms':>7} | {'Speedup':>7} | "
        f"{'SyncUt':>6} | {'SG Ut':>6} | {'SG KL':>7} | {'SG Var':>6} | {'SG Rew':>6} | "
        f"{'Unb KL':>7} | {'UnbRew':>6} | {'UnclVar':>8} | {'UncRew':>6}",
    ]
    for r in rows:
        lines.append(
            f"{r['gpus']:>4} | {r['k_star']:>2} | {r['sync_ms']:>7.1f} | {r['sg_ms']:>6.1f} | "
            f"{r['speedup_vs_sync']:>6.2f}x | {r['sync_util_pct']:>5.1f}% | {r['sg_util_pct']:>5.1f}% | "
            f"{r['sg_max_kl']:>7.4f} | {r['sg_is_var']:>6.3f} | {r['sg_reward']:>6.3f} | "
            f"{r['unb_max_kl']:>7.3f} | {r['unb_reward']:>6.3f} | {r['unclip_is_var']:>8.1f} | {r['unclip_reward']:>6.3f}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print(format_sweep(run_gpu_scale_sweep()))
