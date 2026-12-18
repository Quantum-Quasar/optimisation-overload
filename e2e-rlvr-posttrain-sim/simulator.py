"""End-to-End RLVR Post-Training Discrete-Event + Policy-Gradient Simulator.

Composes:
1. StreamRL Async Disaggregated Rollouts vs Colocated Sync GRPO
2. Novel Algorithm 1: `StaleGuard-StreamRL` (Staleness-Bounded Elastic Ratio
   Controller + Bounded Queue + Partial-Rollout Straggler Preemption)
3. Novel Algorithm 2: `VarOpt-AdaptiveG` (Cauchy-Schwarz Information-Optimal
   Difficulty-Aware Rollout Allocator + Dr. GRPO Length Normalization)
4. Batch-Adaptive Lossless EAGLE-3 Tree SpecDec (TVD=0 vs Lossy TVD>0)
5. Muon-PE3 / AdaFreq-SOAP / AdamW Trainer Dynamics
6. Elastic Async P2P vs Sync PFS Checkpointing under Node Faults
7. Async XGrammar vs Sync Grammar Verification
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from hardware_models import (
    B200_64,
    H100_64,
    MODEL_32B,
    MODEL_70B,
    OPT_ADAFREQ_SOAP,
    OPT_ADAMW,
    OPT_MUON_PE3,
    ClusterSpec,
    ModelSpec,
    OptimizerProfile,
    analytical_equilibrium_rollout_fraction,
    exact_renewal_ettr,
    rollout_replica_decode_tok_s,
    trainer_tokens_per_sec,
)


@dataclass
class RLVRStackConfig:
    name: str
    cluster: ClusterSpec = H100_64
    model: ModelSpec = MODEL_70B
    # Scheduling & Disaggregation
    disaggregated: bool = True
    elastic_ratio: bool = False  # StaleGuard-StreamRL dynamic r*_RT(L_bar)
    static_rollout_frac: float = 0.50  # Used when disaggregated=True, elastic_ratio=False
    straggler_preemption: bool = False  # Partial-rollout preemption/resume
    tau_max: int = 2  # Bounded off-policy staleness cap (0 = sync on-policy)
    queue_bounded: bool = True  # Enforce Q_max <= tau_max * B_train
    # Rollout acceleration & verification
    eagle_enabled: bool = False
    eagle_exact: bool = True  # False => lossy unverified drafting (TVD > 0)
    eagle_alpha: float = 0.78
    grammar_mode: str = "none"  # "none", "sync_barrier", "async_xgrammar"
    # GRPO sampling & variance reduction
    adaptive_g_mode: str = "uniform"  # "uniform" (G=16) or "varopt" (VarOpt-AdaptiveG)
    uniform_g: int = 16
    dr_grpo: bool = False  # Length-unbiased normalization
    dapo_clip_higher: bool = False  # Asymmetric epsilon_hi=0.28 + Truncated-IS
    # Trainer & Checkpointing
    optimizer: OptimizerProfile = OPT_ADAMW
    ckpt_mode: str = "sync_pfs"  # "sync_pfs" or "async_p2p"
    fault_rate_multiplier: float = 10.0  # Stress-test fault rate (10x base for 64-GPU runs)
    # Workload parameters (B=128 prompts/step satisfies Muon-PE3 C4 batch guardrail)
    prompts_per_step: int = 128
    pareto_alpha: float = 1.65
    l_min: int = 256
    l_max: int = 32768
    cot_growth_factor: float = 3.0  # 3x mean CoT length growth over training
    target_pass1: float = 0.80
    max_steps: int = 120
    seed: int = 42


@dataclass
class StepMetrics:
    step: int
    mean_cot_len: float
    rollout_gpus: int
    trainer_gpus: int
    rollout_util: float
    trainer_util: float
    cluster_util: float
    effective_tau: float
    is_variance: float
    kl_drift: float
    zero_adv_frac: float
    step_wall_s: float
    pass1: float
    reward_per_gpu_hr: float


@dataclass
class SimulationResult:
    config_name: str
    cluster_name: str
    model_name: str
    reached_target: bool
    steps_to_target: int
    total_wall_s: float
    total_gpu_hours: float
    time_to_target_h: float
    mean_rollout_util: float
    mean_trainer_util: float
    mean_cluster_util: float
    mean_effective_tau: float
    max_effective_tau: float
    mean_is_variance: float
    max_is_variance: float
    final_kl_drift: float
    final_pass1: float
    mean_zero_adv_frac: float
    mean_reward_per_gpu_hr: float
    ettr: float
    collapsed: bool
    collapse_reason: str
    history: List[StepMetrics] = field(default_factory=list)


def sample_pareto_lengths(
    rng: np.random.Generator,
    n: int,
    target_mean: float,
    alpha: float = 1.65,
    l_min: int = 256,
    l_max: int = 32768,
) -> np.ndarray:
    """Sample heavy-tailed truncated Pareto rollout lengths in [l_min, l_max].

    Calibrates the Pareto scale x_m so the clipped distribution matches `target_mean`.
    """
    u = rng.uniform(1e-6, 1.0, size=n)
    raw = u ** (-1.0 / alpha)
    scale = target_mean / (alpha / (alpha - 1.0))
    lengths = np.clip(raw * scale, l_min, l_max)
    curr_mean = float(np.mean(lengths))
    if curr_mean > 0:
        lengths = np.clip(lengths * (target_mean / curr_mean), l_min, l_max)
    return lengths


def compute_varopt_g_allocation(
    tier_probs: Tuple[float, float, float],
    tier_lengths: Tuple[float, float, float],
    tier_weights: Tuple[float, float, float],
    total_token_budget_per_prompt: float,
    g_min: int = 4,
    g_max: int = 24,
) -> Tuple[int, int, int]:
    """Novel Algorithm 2 (`VarOpt-AdaptiveG`): Cauchy-Schwarz optimal G_d allocation.

    Maximizes expected GRPO gradient signal per rollout token subject to
    sum_d w_d * G_d * L_d <= B_tok:
        G*_d proportional to sqrt(p_d * (1 - p_d) / L_d).

    Minimizes rollout budget on saturated Easy prompts (p_d > 0.92) to eliminate
    zero-advantage waste while concentrating budget on Medium/Hard tiers.
    """
    scores = []
    for p, l_bar in zip(tier_probs, tier_lengths):
        var_p = max(1e-4, p * (1.0 - p))
        if p > 0.92 or p < 0.02:
            scores.append(0.15 * math.sqrt(var_p / max(256.0, l_bar)))
        else:
            scores.append(math.sqrt(var_p / max(256.0, l_bar)))

    denom = sum(w * s * l_bar for w, s, l_bar in zip(tier_weights, scores, tier_lengths))
    if denom <= 0:
        return (g_min, g_min, g_min)

    scale = total_token_budget_per_prompt / denom
    gs = []
    for p, s in zip(tier_probs, scores):
        g_raw = int(round(scale * s))
        if p > 0.94:
            g_raw = min(g_raw, g_min)
        gs.append(max(g_min, min(g_max, g_raw)))
    return (gs[0], gs[1], gs[2])


def grpo_group_zero_adv_prob(p: float, g: int) -> float:
    """Exact probability that a GRPO group of size G has zero advantage (all 0 or all 1)."""
    return (p ** g) + ((1.0 - p) ** g)


def importance_sampling_variance(tau: float, kl_per_step: float) -> float:
    """Exact log-normal / chi-square lower bound on IS weight variance:
        Var(rho_tau) = exp(2 * tau * D_KL) - 1
    for Gaussian log-ratio with per-step KL = D_KL (Theorem 3 in PROOFS.md).
    """
    exponent = min(40.0, 2.0 * max(0.0, tau) * max(0.0, kl_per_step))
    return math.expm1(exponent)


def solve_optimal_partition_gpus(
    cluster: ClusterSpec,
    model: ModelSpec,
    mean_seq_len: float,
    num_sequences: int,
    optimizer: OptimizerProfile,
    eagle_enabled: bool,
    eagle_exact: bool,
    eagle_alpha: float,
    grammar_mode: str,
    preemption_overhead: float = 1.035,
) -> int:
    """Exact discrete Rollout:Trainer GPU partition solver for `StaleGuard-StreamRL`.

    Finds TP-aligned n_R in {tp, 2*tp, ..., N - tp} minimizing step makespan
    max(t_rollout_eff(n_R), t_train_eff(N - n_R)), equivalently maximizing
    effective cluster throughput min(n_R * mu_R(n_R), (N - n_R) * mu_T).
    """
    tp = model.tp_size(cluster)
    total_gpus = cluster.num_gpus
    best_nr = tp
    best_makespan = float("inf")

    for n_r in range(tp, total_gpus, tp):
        n_t = total_gpus - n_r
        num_rep = n_r // tp
        active_b = min(48.0, max(1.0, num_sequences / num_rep))
        agg_tok_s_rep, _, _ = rollout_replica_decode_tok_s(
            cluster=cluster,
            model=model,
            active_batch=active_b,
            mean_seq_len=mean_seq_len,
            eagle_enabled=eagle_enabled,
            eagle_exact=eagle_exact,
            eagle_alpha=eagle_alpha,
            grammar_mode=grammar_mode,
        )
        t_r = preemption_overhead / max(1e-9, num_rep * agg_tok_s_rep)
        t_t = 1.0 / max(1e-9, trainer_tokens_per_sec(cluster, model, n_t, mean_seq_len, optimizer))
        mk = max(t_r, t_t)
        if mk < best_makespan:
            best_makespan = mk
            best_nr = n_r

    return best_nr


def run_rlvr_simulation(cfg: RLVRStackConfig) -> SimulationResult:
    """Execute deterministic discrete-event + RLVR training simulation."""
    rng = np.random.default_rng(cfg.seed)
    tp = cfg.model.tp_size(cfg.cluster)
    total_gpus = cfg.cluster.num_gpus

    # Compute checkpoint ETTR from Renewal-Reward model
    ettr_info = exact_renewal_ettr(
        cluster=cfg.cluster,
        model=cfg.model,
        optimizer=cfg.optimizer,
        ckpt_mode=cfg.ckpt_mode,
        fault_rate_multiplier=cfg.fault_rate_multiplier,
    )
    ettr = ettr_info["ettr"]

    # Difficulty tiers: Easy (50%), Medium (30%), Hard (20%) (from ttc-budget-forcing-lab)
    tier_weights = (0.50, 0.30, 0.20)
    tier_p = np.array([0.85, 0.40, 0.08], dtype=np.float64)
    tier_len_mult = np.array([0.45, 1.05, 2.30], dtype=np.float64)

    # Initial GPU partition (TP-aligned)
    if cfg.disaggregated:
        if cfg.elastic_ratio:
            n_r = solve_optimal_partition_gpus(
                cluster=cfg.cluster,
                model=cfg.model,
                mean_seq_len=2048.0,
                num_sequences=cfg.prompts_per_step * 12,
                optimizer=cfg.optimizer,
                eagle_enabled=cfg.eagle_enabled,
                eagle_exact=cfg.eagle_exact,
                eagle_alpha=cfg.eagle_alpha,
                grammar_mode=cfg.grammar_mode,
            )
        else:
            n_r = max(tp, min(total_gpus - tp, int(round((cfg.static_rollout_frac * total_gpus) / tp)) * tp))
        n_t = total_gpus - n_r
    else:
        n_r = total_gpus
        n_t = total_gpus

    cumulative_kl = 0.0
    collapsed = False
    collapse_reason = ""
    reached_target = False
    steps_to_target = cfg.max_steps
    total_wall_s = 0.0
    time_to_target_s = 0.0
    history: List[StepMetrics] = []

    base_kl_per_step = 0.26 * cfg.optimizer.kl_stability_factor
    last_rebalance_step = -10

    for step in range(1, cfg.max_steps + 1):
        # Mean CoT length grows 3x over training: 2048 -> 2048 * cot_growth_factor
        progress = min(1.0, (step - 1) / max(1.0, 0.75 * cfg.max_steps))
        mean_cot_len = 2048.0 * (1.0 + (cfg.cot_growth_factor - 1.0) * progress)
        tier_lengths = tuple(float(mean_cot_len * m) for m in tier_len_mult)

        if cfg.adaptive_g_mode == "varopt":
            budget_tok = 0.75 * cfg.uniform_g * mean_cot_len
            g_tiers = compute_varopt_g_allocation(
                tier_probs=(float(tier_p[0]), float(tier_p[1]), float(tier_p[2])),
                tier_lengths=tier_lengths,
                tier_weights=tier_weights,
                total_token_budget_per_prompt=budget_tok,
                g_min=4,
                g_max=24,
            )
        else:
            g_tiers = (cfg.uniform_g, cfg.uniform_g, cfg.uniform_g)

        n_prompts = cfg.prompts_per_step
        tier_counts = [
            int(round(n_prompts * tier_weights[0])),
            int(round(n_prompts * tier_weights[1])),
            0,
        ]
        tier_counts[2] = max(1, n_prompts - tier_counts[0] - tier_counts[1])

        all_lengths: List[np.ndarray] = []
        zero_adv_prompts = 0
        effective_signal_prompts = 0.0
        total_prompts_step = sum(tier_counts)

        for t_idx in range(3):
            cnt = tier_counts[t_idx]
            g_t = g_tiers[t_idx]
            p_t = float(tier_p[t_idx])
            l_bar_t = tier_lengths[t_idx]

            lens = sample_pareto_lengths(
                rng=rng,
                n=cnt * g_t,
                target_mean=l_bar_t,
                alpha=cfg.pareto_alpha,
                l_min=cfg.l_min,
                l_max=cfg.l_max,
            )
            all_lengths.append(lens)

            rewards = rng.random((cnt, g_t)) < p_t
            group_sums = rewards.sum(axis=1)
            zero_mask = (group_sums == 0) | (group_sums == g_t)
            zero_adv_prompts += int(zero_mask.sum())

            active_groups = cnt - int(zero_mask.sum())
            len_bias_eff = 1.0 if cfg.dr_grpo else (0.78 if t_idx == 2 else 0.94)
            effective_signal_prompts += active_groups * math.sqrt(g_t / 8.0) * len_bias_eff

        lengths_arr = np.concatenate(all_lengths)
        total_rollout_tokens = float(np.sum(lengths_arr))
        max_straggler_len = float(np.max(lengths_arr))
        mean_realized_len = float(np.mean(lengths_arr))
        zero_adv_frac = zero_adv_prompts / max(1, total_prompts_step)

        # Elastic Ratio Controller (`StaleGuard-StreamRL`)
        rebalance_overhead_s = 0.0
        if cfg.disaggregated and cfg.elastic_ratio:
            n_r_target = solve_optimal_partition_gpus(
                cluster=cfg.cluster,
                model=cfg.model,
                mean_seq_len=mean_realized_len,
                num_sequences=len(lengths_arr),
                optimizer=cfg.optimizer,
                eagle_enabled=cfg.eagle_enabled,
                eagle_exact=cfg.eagle_exact,
                eagle_alpha=cfg.eagle_alpha,
                grammar_mode=cfg.grammar_mode,
            )
            if abs(n_r_target - n_r) >= tp and (step - last_rebalance_step) >= 6:
                n_r = n_r_target
                n_t = total_gpus - n_r
                last_rebalance_step = step
                rebalance_overhead_s = 1.8

        num_replicas = max(1, n_r // tp)
        seqs_per_replica = max(1.0, len(lengths_arr) / num_replicas)
        active_batch = min(48.0, seqs_per_replica)

        agg_tok_s_rep, _, spec_tvd = rollout_replica_decode_tok_s(
            cluster=cfg.cluster,
            model=cfg.model,
            active_batch=active_batch,
            mean_seq_len=mean_realized_len,
            eagle_enabled=cfg.eagle_enabled,
            eagle_exact=cfg.eagle_exact,
            eagle_alpha=cfg.eagle_alpha,
            grammar_mode=cfg.grammar_mode,
        )
        _, tail_per_seq_tok_s, _ = rollout_replica_decode_tok_s(
            cluster=cfg.cluster,
            model=cfg.model,
            active_batch=2.0,
            mean_seq_len=max_straggler_len,
            eagle_enabled=cfg.eagle_enabled,
            eagle_exact=cfg.eagle_exact,
            eagle_alpha=cfg.eagle_alpha,
            grammar_mode=cfg.grammar_mode,
        )

        t_rollout_work = total_rollout_tokens / (num_replicas * agg_tok_s_rep)
        t_straggler_serial = max_straggler_len / tail_per_seq_tok_s

        if not cfg.disaggregated:
            t_rollout_phase = max(t_rollout_work, t_straggler_serial)
            train_tok_s = trainer_tokens_per_sec(
                cfg.cluster, cfg.model, total_gpus, mean_realized_len, cfg.optimizer
            )
            t_train_phase = total_rollout_tokens / train_tok_s
            t_sync_overhead = 2.5
            t_step_ideal = t_rollout_phase + t_train_phase + t_sync_overhead
            rollout_util = min(1.0, t_rollout_work / t_step_ideal)
            trainer_util = min(1.0, t_train_phase / t_step_ideal)
            cluster_util = min(1.0, (t_rollout_work + t_train_phase) / t_step_ideal)
            eff_tau = 0.0
        else:
            if cfg.straggler_preemption:
                t_rollout_eff = t_rollout_work * 1.035
            else:
                t_rollout_eff = max(t_rollout_work, 0.72 * t_straggler_serial)

            train_tok_s = trainer_tokens_per_sec(
                cfg.cluster, cfg.model, n_t, mean_realized_len, cfg.optimizer
            )
            t_train_eff = total_rollout_tokens / train_tok_s
            t_step_ideal = max(t_rollout_eff, t_train_eff) + 0.6 + rebalance_overhead_s

            rollout_util = min(1.0, t_rollout_work / t_step_ideal)
            trainer_util = min(1.0, t_train_eff / t_step_ideal)
            cluster_util = (n_r * rollout_util + n_t * trainer_util) / total_gpus

            if cfg.queue_bounded:
                base_tau = float(cfg.tau_max)
                eff_tau = (0.55 * base_tau) if cfg.straggler_preemption else (0.88 * base_tau)
            else:
                imbalance = max(1.0, t_train_eff / max(1e-6, t_rollout_eff))
                eff_tau = min(float(cfg.tau_max) * 1.25, float(cfg.tau_max) * (0.85 + 0.15 * imbalance))

        t_step_wall = t_step_ideal / max(0.05, ettr)
        total_wall_s += t_step_wall

        is_var = importance_sampling_variance(eff_tau, base_kl_per_step)
        ess_frac = 1.0 / (1.0 + is_var)

        if cfg.dapo_clip_higher and eff_tau <= 2.0:
            eff_sample_efficiency = min(1.0, ess_frac * 1.45)
        else:
            eff_sample_efficiency = ess_frac

        spec_bias_penalty = 0.0
        if spec_tvd > 0.0:
            spec_bias_penalty = spec_tvd * math.sqrt(mean_realized_len / 512.0) * 1.85

        step_kl = base_kl_per_step * (1.0 + 0.35 * eff_tau + 0.12 * min(20.0, is_var) + 3.5 * spec_bias_penalty)
        if cfg.dapo_clip_higher and eff_tau <= 2.0 and spec_tvd == 0.0:
            step_kl *= 0.45
        cumulative_kl = 0.88 * cumulative_kl + 0.12 * step_kl

        if not cfg.queue_bounded and eff_tau >= 4.0 and is_var > 6.5:
            collapsed = True
            collapse_reason = f"IS variance explosion (tau={eff_tau:.2f}, Var={is_var:.2f})"
        elif spec_tvd > 0.05 and cumulative_kl > 0.60:
            collapsed = True
            collapse_reason = f"Lossy SpecDec log-prob bias (TVD={spec_tvd:.3f}, KL={cumulative_kl:.2f})"

        signal_ratio = effective_signal_prompts / max(1.0, total_prompts_step)
        lr_gain = 0.042 * cfg.optimizer.convergence_speedup * eff_sample_efficiency * signal_ratio
        if cfg.grammar_mode == "async_xgrammar":
            lr_gain *= 1.04

        if collapsed:
            tier_p = np.clip(tier_p - np.array([0.015, 0.025, 0.015]), 0.04, 0.99)
        else:
            net_gain = lr_gain - 0.055 * spec_bias_penalty
            tier_sens = np.array([0.55, 1.05, 1.35])
            if cfg.adaptive_g_mode == "varopt":
                tier_sens = np.array([0.45, 1.15, 1.65])
            delta_p = net_gain * tier_sens * (1.0 - tier_p) * np.maximum(0.15, tier_p + 0.12)
            tier_p = np.clip(tier_p + delta_p, 0.02, 0.992)

        pass1 = float(np.dot(tier_weights, tier_p))

        step_gpu_hrs = (total_gpus * t_step_wall) / 3600.0
        reward_per_gpu_hr = (pass1 * total_prompts_step) / max(1e-9, step_gpu_hrs)

        history.append(
            StepMetrics(
                step=step,
                mean_cot_len=mean_realized_len,
                rollout_gpus=n_r,
                trainer_gpus=n_t,
                rollout_util=rollout_util,
                trainer_util=trainer_util,
                cluster_util=cluster_util,
                effective_tau=eff_tau,
                is_variance=is_var,
                kl_drift=cumulative_kl,
                zero_adv_frac=zero_adv_frac,
                step_wall_s=t_step_wall,
                pass1=pass1,
                reward_per_gpu_hr=reward_per_gpu_hr,
            )
        )

        if not reached_target and pass1 >= cfg.target_pass1:
            reached_target = True
            steps_to_target = step
            time_to_target_s = total_wall_s

    if not reached_target:
        time_to_target_s = float("inf")

    total_gpu_hours = (total_gpus * total_wall_s) / 3600.0
    time_to_target_h = time_to_target_s / 3600.0 if reached_target else float("inf")

    return SimulationResult(
        config_name=cfg.name,
        cluster_name=cfg.cluster.name,
        model_name=cfg.model.name,
        reached_target=reached_target,
        steps_to_target=steps_to_target,
        total_wall_s=total_wall_s,
        total_gpu_hours=total_gpu_hours,
        time_to_target_h=time_to_target_h,
        mean_rollout_util=float(np.mean([h.rollout_util for h in history])),
        mean_trainer_util=float(np.mean([h.trainer_util for h in history])),
        mean_cluster_util=float(np.mean([h.cluster_util for h in history])),
        mean_effective_tau=float(np.mean([h.effective_tau for h in history])),
        max_effective_tau=float(np.max([h.effective_tau for h in history])),
        mean_is_variance=float(np.mean([h.is_variance for h in history])),
        max_is_variance=float(np.max([h.is_variance for h in history])),
        final_kl_drift=history[-1].kl_drift,
        final_pass1=history[-1].pass1,
        mean_zero_adv_frac=float(np.mean([h.zero_adv_frac for h in history])),
        mean_reward_per_gpu_hr=float(np.mean([h.reward_per_gpu_hr for h in history])),
        ettr=ettr,
        collapsed=collapsed,
        collapse_reason=collapse_reason,
        history=history,
    )
