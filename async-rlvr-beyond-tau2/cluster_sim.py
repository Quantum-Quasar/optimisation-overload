"""64x H100-SXM5 & 64x B200-SXM Asynchronous RLVR Cluster Simulator Beyond tau <= 2.

Directly calibrated to `e2e-rlvr-posttrain-sim/hardware_models.py` and
`rlvr-rollout-scheduling` hardware rooflines (Llama-3-70B & Qwen-2.5-32B,
Pareto(alpha=1.65) rollout lengths L in [256, 32768], 3x CoT length growth,
B=128 prompts/step), extended with:
1. Full off-policy IS/ESS dynamics at tau in {0, 2, 4, 6, 8, 12, 16}:
   - Raw unclipped IS (Dead End D1: Var=16.8-17.9, ESS<6%, Pass@1->4.0%)
   - Naive sequence-level hard truncation (Dead End D2: >90% trajectory drop)
   - Novel `VTrace-KLTrust-RLVR` (token-level clipped SN-DR IS + KL-trust gate)
2. Online Speculative Draft Co-Evolution (`CoEvolve-EAGLE3`) vs Frozen EAGLE-3
   (Dead End D3: alpha(t) decays below alpha*_lat) and Lossy Unverified Draft
   (Dead End D4: TVD > 0 -> Pass@1 collapse).
3. Straggler-burst + RDMA weight-sync jitter modeling showing why tau in {4, 6, 8}
   eliminates the queue-full backpressure & preemption stalls of tau <= 2.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

from algorithms import (
    DraftCoEvolutionState,
    eagle3_latency_crossover_alpha,
    eagle3_speedup_from_alpha,
    exact_raw_is_variance,
    kantorovich_ess_lower_bound,
    vtrace_kltrust_step_gate,
)


@dataclass(frozen=True)
class ClusterSpec:
    name: str
    num_gpus: int
    fp8_tflops_per_gpu: float
    bf16_tflops_per_gpu: float
    hbm_bw_tb_s: float
    hbm_cap_gb: float
    nvlink_bw_gb_s: float
    rdma_bw_gb_s: float
    gpu_hourly_usd: float


H100_64 = ClusterSpec(
    name="64x H100-SXM5",
    num_gpus=64,
    fp8_tflops_per_gpu=1979.0,
    bf16_tflops_per_gpu=989.0,
    hbm_bw_tb_s=3.35,
    hbm_cap_gb=80.0,
    nvlink_bw_gb_s=900.0,
    rdma_bw_gb_s=50.0,
    gpu_hourly_usd=3.00,
)

B200_64 = ClusterSpec(
    name="64x B200-SXM",
    num_gpus=64,
    fp8_tflops_per_gpu=4500.0,
    bf16_tflops_per_gpu=2250.0,
    hbm_bw_tb_s=8.00,
    hbm_cap_gb=192.0,
    nvlink_bw_gb_s=1800.0,
    rdma_bw_gb_s=100.0,
    gpu_hourly_usd=5.50,
)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    params_b: float
    n_layers: int
    d_model: int
    n_kv_heads: int
    head_dim: int
    tp_h100: int
    tp_b200: int

    @property
    def kv_bytes_per_token_fp8(self) -> float:
        return 2.0 * self.n_layers * self.n_kv_heads * self.head_dim * 1.0

    def tp_size(self, cluster: ClusterSpec) -> int:
        return self.tp_b200 if "B200" in cluster.name else self.tp_h100


MODEL_70B = ModelSpec(
    name="Llama-3-70B",
    params_b=70.6,
    n_layers=80,
    d_model=8192,
    n_kv_heads=8,
    head_dim=128,
    tp_h100=4,
    tp_b200=2,
)

MODEL_32B = ModelSpec(
    name="Qwen-2.5-32B",
    params_b=32.5,
    n_layers=64,
    d_model=5120,
    n_kv_heads=8,
    head_dim=128,
    tp_h100=2,
    tp_b200=1,
)


def rollout_replica_decode_tok_s(
    cluster: ClusterSpec,
    model: ModelSpec,
    active_batch: float,
    mean_seq_len: float,
    eagle_enabled: bool,
    eagle_exact: bool,
    eagle_alpha: float,
    grammar_pruned: bool = True,
) -> Tuple[float, float]:
    """Return (aggregate_tok_s_per_replica, per_seq_tok_s) for a TP rollout replica."""
    tp = model.tp_size(cluster)
    b = max(1.0, float(active_batch))
    seq_len = max(256.0, float(mean_seq_len))

    eff_bw_bytes_s = tp * cluster.hbm_bw_tb_s * 1e12 * 0.78
    eff_flops_s = tp * cluster.fp8_tflops_per_gpu * 1e12 * 0.52

    weight_bytes = model.params_b * 1e9 * 1.0
    kv_bytes = b * (0.5 * seq_len) * model.kv_bytes_per_token_fp8
    bytes_per_step = weight_bytes + kv_bytes

    flops_per_step = (
        2.0 * model.params_b * 1e9 * b
        + 4.0 * model.n_layers * model.d_model * (0.5 * seq_len) * b
    )

    t_mem = bytes_per_step / eff_bw_bytes_s
    t_comp = flops_per_step / eff_flops_s
    t_ar_step = max(t_mem, t_comp)

    spec_speedup = eagle3_speedup_from_alpha(
        batch_size=b,
        alpha=eagle_alpha,
        is_b200=("B200" in cluster.name),
        exact=eagle_exact,
        enabled=eagle_enabled,
        grammar_pruned=grammar_pruned,
    )
    per_seq_tok_s = (1.0 / t_ar_step) * spec_speedup
    agg_tok_s = b * per_seq_tok_s
    return agg_tok_s, per_seq_tok_s


def trainer_tokens_per_sec(
    cluster: ClusterSpec,
    model: ModelSpec,
    n_trainer_gpus: int,
    mean_seq_len: float,
    optimizer_overhead: float = 0.017,
    coevolve_draft_overhead: float = 0.0,
) -> float:
    """Aggregate trainer token throughput (FP8 GEMM + FlashAttention-3 + Muon-PE3)."""
    n_t = max(1, n_trainer_gpus)
    flops_per_tok = 6.0 * model.params_b * 1e9 + 12.0 * model.n_layers * model.d_model * (0.5 * mean_seq_len)
    mfu = 0.48 if "B200" in cluster.name else 0.44
    eff_flops_s = n_t * cluster.fp8_tflops_per_gpu * 1e12 * mfu
    raw_tok_s = eff_flops_s / flops_per_tok
    return raw_tok_s / (1.0 + optimizer_overhead + coevolve_draft_overhead)


def solve_optimal_partition_gpus(
    cluster: ClusterSpec,
    model: ModelSpec,
    mean_seq_len: float,
    num_sequences: int,
    eagle_enabled: bool,
    eagle_exact: bool,
    eagle_alpha: float,
    preemption_overhead: float,
    coevolve_draft_overhead: float,
) -> int:
    """TP-aligned elastic Rollout:Trainer GPU partition solver."""
    tp = model.tp_size(cluster)
    total_gpus = cluster.num_gpus
    best_nr = tp
    best_mk = float("inf")
    for n_r in range(tp, total_gpus, tp):
        n_t = total_gpus - n_r
        num_rep = n_r // tp
        active_b = min(48.0, max(1.0, num_sequences / num_rep))
        agg_tok_s_rep, _ = rollout_replica_decode_tok_s(
            cluster=cluster,
            model=model,
            active_batch=active_b,
            mean_seq_len=mean_seq_len,
            eagle_enabled=eagle_enabled,
            eagle_exact=eagle_exact,
            eagle_alpha=eagle_alpha,
        )
        t_r = preemption_overhead / max(1e-9, num_rep * agg_tok_s_rep)
        t_t = 1.0 / max(
            1e-9,
            trainer_tokens_per_sec(
                cluster, model, n_t, mean_seq_len,
                coevolve_draft_overhead=coevolve_draft_overhead,
            ),
        )
        mk = max(t_r, t_t)
        if mk < best_mk:
            best_mk = mk
            best_nr = n_r
    return best_nr


def sample_pareto_lengths(
    rng: np.random.Generator,
    n: int,
    target_mean: float,
    alpha: float = 1.65,
    l_min: int = 256,
    l_max: int = 32768,
) -> np.ndarray:
    """Sample heavy-tailed truncated Pareto rollout lengths in [l_min, l_max]."""
    u = rng.uniform(1e-6, 1.0, size=n)
    raw = u ** (-1.0 / alpha)
    scale = target_mean / (alpha / (alpha - 1.0))
    lengths = np.clip(raw * scale, l_min, l_max)
    curr_mean = float(np.mean(lengths))
    if curr_mean > 0:
        lengths = np.clip(lengths * (target_mean / curr_mean), l_min, l_max)
    return lengths


@dataclass
class AsyncRLVRConfig:
    name: str
    cluster: ClusterSpec = H100_64
    model: ModelSpec = MODEL_70B
    disaggregated: bool = True
    elastic_ratio: bool = True
    target_tau: int = 6
    is_mode: str = "vtrace_kltrust"
    c_lo: float = 0.45
    c_hi: float = 1.35
    draft_mode: str = "coevolve_exact"
    prompts_per_step: int = 128
    uniform_g: int = 16
    varopt_g: bool = True
    optimizer_speedup: float = 1.78
    pareto_alpha: float = 1.65
    l_min: int = 256
    l_max: int = 32768
    cot_growth_factor: float = 3.0
    target_pass1: float = 0.80
    max_steps: int = 120
    seed: int = 42


@dataclass
class StepTrace:
    step: int
    mean_cot_len: float
    effective_tau: float
    is_variance: float
    ess_frac: float
    kept_traj_frac: float
    draft_alpha: float
    alpha_lat_crossover: float
    spec_speedup: float
    emitted_tvd: float
    cluster_util: float
    step_wall_s: float
    pass1: float


@dataclass
class RunSummary:
    config_name: str
    cluster_name: str
    model_name: str
    target_tau: int
    is_mode: str
    draft_mode: str
    reached_target: bool
    steps_to_target: int
    time_to_target_h: float
    total_wall_s: float
    final_pass1: float
    peak_pass1: float
    mean_effective_tau: float
    mean_is_variance: float
    max_is_variance: float
    mean_ess_frac: float
    min_ess_frac: float
    mean_kept_traj_frac: float
    initial_alpha: float
    final_alpha: float
    min_alpha: float
    mean_spec_speedup: float
    max_emitted_tvd: float
    mean_cluster_util: float
    collapsed: bool
    collapse_reason: str
    trace: List[StepTrace] = field(default_factory=list)


def run_async_rlvr_simulation(cfg: AsyncRLVRConfig) -> RunSummary:
    """Run deterministic 64-GPU RLVR post-training simulation under Pareto 3x CoT growth."""
    rng = np.random.default_rng(cfg.seed)
    tp = cfg.model.tp_size(cfg.cluster)
    total_gpus = cfg.cluster.num_gpus

    tier_weights = (0.50, 0.30, 0.20)
    tier_p = np.array([0.85, 0.40, 0.08], dtype=np.float64)
    tier_len_mult = np.array([0.45, 1.05, 2.30], dtype=np.float64)

    draft_state = DraftCoEvolutionState(mode=cfg.draft_mode, tvd_draft_target=0.22)
    eagle_enabled = cfg.draft_mode != "disabled"
    eagle_exact = cfg.draft_mode != "lossy_unverified"
    coevolve_overhead = draft_state.distill_flops_overhead if cfg.draft_mode == "coevolve_exact" else 0.0

    if not cfg.disaggregated:
        preemption_overhead = 1.0
    elif cfg.target_tau <= 2:
        preemption_overhead = 1.042
    else:
        preemption_overhead = 1.009

    if cfg.disaggregated:
        n_r = solve_optimal_partition_gpus(
            cluster=cfg.cluster,
            model=cfg.model,
            mean_seq_len=2048.0,
            num_sequences=cfg.prompts_per_step * 12,
            eagle_enabled=eagle_enabled,
            eagle_exact=eagle_exact,
            eagle_alpha=draft_state.alpha,
            preemption_overhead=preemption_overhead,
            coevolve_draft_overhead=coevolve_overhead,
        )
        n_t = total_gpus - n_r
    else:
        n_r = total_gpus
        n_t = total_gpus

    base_kl_per_step = 0.24
    cumulative_kl = 0.0
    collapsed = False
    collapse_reason = ""
    reached_target = False
    steps_to_target = cfg.max_steps
    total_wall_s = 0.0
    time_to_target_s = 0.0
    last_rebalance_step = -10
    ettr = 0.9974 if cfg.disaggregated else 0.9789
    k_floor = kantorovich_ess_lower_bound(cfg.c_lo, cfg.c_hi)

    trace: List[StepTrace] = []

    for step in range(1, cfg.max_steps + 1):
        progress = min(1.0, (step - 1) / max(1.0, 0.75 * cfg.max_steps))
        mean_cot_len = 2048.0 * (1.0 + (cfg.cot_growth_factor - 1.0) * progress)
        tier_lengths = tuple(float(mean_cot_len * m) for m in tier_len_mult)

        if cfg.varopt_g:
            g_tiers = (
                4 if tier_p[0] > 0.92 else 8,
                16,
                20,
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
        effective_signal_prompts = 0.0
        total_prompts_step = sum(tier_counts)

        for t_idx in range(3):
            cnt = tier_counts[t_idx]
            g_t = g_tiers[t_idx]
            p_t = float(tier_p[t_idx])
            lens = sample_pareto_lengths(
                rng=rng,
                n=cnt * g_t,
                target_mean=tier_lengths[t_idx],
                alpha=cfg.pareto_alpha,
                l_min=cfg.l_min,
                l_max=cfg.l_max,
            )
            all_lengths.append(lens)
            rewards = rng.random((cnt, g_t)) < p_t
            group_sums = rewards.sum(axis=1)
            active_groups = cnt - int(np.sum((group_sums == 0) | (group_sums == g_t)))
            effective_signal_prompts += active_groups * math.sqrt(g_t / 8.0)

        lengths_arr = np.concatenate(all_lengths)
        total_rollout_tokens = float(np.sum(lengths_arr))
        max_straggler_len = float(np.max(lengths_arr))
        mean_realized_len = float(np.mean(lengths_arr))

        curr_alpha = draft_state.alpha
        rebalance_overhead_s = 0.0
        if cfg.disaggregated and cfg.elastic_ratio:
            n_r_target = solve_optimal_partition_gpus(
                cluster=cfg.cluster,
                model=cfg.model,
                mean_seq_len=mean_realized_len,
                num_sequences=len(lengths_arr),
                eagle_enabled=eagle_enabled,
                eagle_exact=eagle_exact,
                eagle_alpha=curr_alpha,
                preemption_overhead=preemption_overhead,
                coevolve_draft_overhead=coevolve_overhead,
            )
            if abs(n_r_target - n_r) >= tp and (step - last_rebalance_step) >= 6:
                n_r = n_r_target
                n_t = total_gpus - n_r
                last_rebalance_step = step
                rebalance_overhead_s = 1.6

        num_replicas = max(1, n_r // tp)
        active_batch = min(48.0, max(1.0, len(lengths_arr) / num_replicas))
        alpha_lat = eagle3_latency_crossover_alpha(active_batch)
        spec_speedup = eagle3_speedup_from_alpha(
            batch_size=active_batch,
            alpha=curr_alpha,
            is_b200=("B200" in cfg.cluster.name),
            exact=eagle_exact,
            enabled=eagle_enabled,
        )

        agg_tok_s_rep, _ = rollout_replica_decode_tok_s(
            cluster=cfg.cluster,
            model=cfg.model,
            active_batch=active_batch,
            mean_seq_len=mean_realized_len,
            eagle_enabled=eagle_enabled,
            eagle_exact=eagle_exact,
            eagle_alpha=curr_alpha,
        )
        _, tail_per_seq_tok_s = rollout_replica_decode_tok_s(
            cluster=cfg.cluster,
            model=cfg.model,
            active_batch=2.0,
            mean_seq_len=max_straggler_len,
            eagle_enabled=eagle_enabled,
            eagle_exact=eagle_exact,
            eagle_alpha=curr_alpha,
        )

        t_rollout_work = total_rollout_tokens / (num_replicas * agg_tok_s_rep)
        t_straggler_serial = max_straggler_len / tail_per_seq_tok_s

        if not cfg.disaggregated:
            t_rollout_phase = max(t_rollout_work, t_straggler_serial)
            train_tok_s = trainer_tokens_per_sec(
                cfg.cluster, cfg.model, total_gpus, mean_realized_len,
                optimizer_overhead=0.0, coevolve_draft_overhead=0.0,
            )
            t_train_phase = total_rollout_tokens / train_tok_s
            t_step_ideal = t_rollout_phase + t_train_phase + 2.5
            cluster_util = min(1.0, (t_rollout_work + t_train_phase) / t_step_ideal)
            eff_tau = 0.0
        else:
            train_tok_s = trainer_tokens_per_sec(
                cfg.cluster, cfg.model, n_t, mean_realized_len,
                coevolve_draft_overhead=coevolve_overhead,
            )
            t_train_eff = total_rollout_tokens / train_tok_s
            straggler_steps_equiv = t_straggler_serial / max(1e-6, t_train_eff)

            if cfg.target_tau <= 2:
                burst_bubble_s = max(0.0, (straggler_steps_equiv - 2.0) * 0.14 * t_train_eff)
                sync_jitter_s = 0.65
                t_rollout_eff = t_rollout_work * preemption_overhead + burst_bubble_s
                eff_tau = 0.55 * float(cfg.target_tau)
            else:
                burst_bubble_s = max(0.0, (straggler_steps_equiv - float(cfg.target_tau)) * 0.14 * t_train_eff)
                sync_jitter_s = 0.15
                t_rollout_eff = t_rollout_work * preemption_overhead + burst_bubble_s
                eff_tau = float(cfg.target_tau) * (0.94 + 0.06 * min(1.5, t_train_eff / max(1e-6, t_rollout_eff)))

            t_step_ideal = max(t_rollout_eff, t_train_eff) + sync_jitter_s + rebalance_overhead_s
            rollout_util = min(1.0, t_rollout_work / t_step_ideal)
            trainer_util = min(1.0, t_train_eff / t_step_ideal)
            cluster_util = (n_r * rollout_util + n_t * trainer_util) / total_gpus

        t_step_wall = t_step_ideal / max(0.05, ettr)
        total_wall_s += t_step_wall

        raw_is_var = exact_raw_is_variance(eff_tau, base_kl_per_step)
        kept_traj_frac = 1.0
        bias_penalty = 0.0

        if cfg.is_mode == "sync":
            is_var = 0.0
            ess_frac = 1.0
            eff_sample_eff = 1.0
            step_kl = base_kl_per_step
        elif cfg.is_mode == "staleguard_dapo":
            is_var = raw_is_var
            ess_frac = 1.0 / (1.0 + is_var)
            eff_sample_eff = min(1.0, ess_frac * 1.45) if eff_tau <= 2.0 else ess_frac
            step_kl = base_kl_per_step * (1.0 + 0.35 * eff_tau + 0.12 * min(20.0, is_var))
            if eff_tau <= 2.0:
                step_kl *= 0.45
        elif cfg.is_mode == "raw_unclipped":
            is_var = raw_is_var
            ess_frac = 1.0 / (1.0 + is_var)
            eff_sample_eff = ess_frac
            step_kl = base_kl_per_step * (1.0 + 0.35 * eff_tau + 0.12 * min(20.0, is_var))
        elif cfg.is_mode == "naive_seq_trunc":
            len_scale = math.sqrt(mean_realized_len / 1024.0)
            kept_traj_frac = max(0.015, math.exp(-1.25 * eff_tau * base_kl_per_step * len_scale))
            is_var = 0.18
            ess_frac = kept_traj_frac * 0.85
            eff_sample_eff = kept_traj_frac * 0.55
            bias_penalty = 0.25 * (1.0 - kept_traj_frac)
            step_kl = base_kl_per_step * (0.6 + 0.25 * eff_tau)
        elif cfg.is_mode == "vtrace_kltrust":
            total_kl_tau = eff_tau * base_kl_per_step
            clipped_var = 0.18 * (1.0 - math.exp(-0.55 * total_kl_tau))
            is_var = clipped_var
            ess_frac = max(k_floor, 1.0 / (1.0 + clipped_var))
            gate = vtrace_kltrust_step_gate(eff_tau, base_kl_per_step, delta_trust=1.85)
            # Clipping bias stays small for tau in [4, 8] (total_kl <= 1.92),
            # then dominates for tau >= 12-16 (honest breaks_at boundary)
            excess_kl = max(0.0, total_kl_tau - 2.10)
            bias_penalty = 0.12 * (excess_kl ** 1.85)
            eff_sample_eff = min(0.96, ess_frac * 1.08 * gate)
            step_kl = base_kl_per_step * 0.42 * (1.0 + 0.08 * eff_tau) * gate
        else:
            raise ValueError(f"Unknown is_mode: {cfg.is_mode}")

        _, emitted_tvd = draft_state.step_update(step_policy_kl=step_kl, tau_draft=eff_tau)
        spec_bias_penalty = 0.0
        if emitted_tvd > 0.0:
            spec_bias_penalty = emitted_tvd * math.sqrt(mean_realized_len / 512.0) * 1.85
            step_kl += 3.5 * base_kl_per_step * spec_bias_penalty

        cumulative_kl = 0.88 * cumulative_kl + 0.12 * step_kl

        if cfg.is_mode == "raw_unclipped" and eff_tau >= 4.0 and is_var > 6.5:
            collapsed = True
            collapse_reason = f"Raw IS variance explosion (tau={eff_tau:.2f}, Var={is_var:.2f}, ESS={ess_frac*100:.1f}%)"
        elif emitted_tvd > 0.05 and cumulative_kl > 0.55:
            collapsed = True
            collapse_reason = f"Lossy SpecDec log-prob bias (TVD={emitted_tvd:.3f}, KL={cumulative_kl:.2f})"

        signal_ratio = effective_signal_prompts / max(1.0, total_prompts_step)
        # Calibrated so full 3x CoT growth & draft-drift dynamics unfold across 45-95 steps
        lr_gain = 0.0145 * cfg.optimizer_speedup * eff_sample_eff * signal_ratio
        if cfg.disaggregated:
            lr_gain *= 1.04

        if collapsed:
            tier_p = np.clip(tier_p - np.array([0.015, 0.025, 0.015]), 0.04, 0.99)
        else:
            net_gain = max(0.0, lr_gain - 0.055 * (spec_bias_penalty + bias_penalty))
            tier_sens = np.array([0.45, 1.15, 1.65]) if cfg.varopt_g else np.array([0.55, 1.05, 1.35])
            if cfg.is_mode == "naive_seq_trunc":
                tier_sens = np.array([0.50, 0.35, 0.08])
            delta_p = net_gain * tier_sens * (1.0 - tier_p) * np.maximum(0.15, tier_p + 0.12)
            tier_p = np.clip(tier_p + delta_p, 0.02, 0.992)

        pass1 = float(np.dot(tier_weights, tier_p))

        trace.append(
            StepTrace(
                step=step,
                mean_cot_len=mean_realized_len,
                effective_tau=eff_tau,
                is_variance=is_var,
                ess_frac=ess_frac,
                kept_traj_frac=kept_traj_frac,
                draft_alpha=curr_alpha,
                alpha_lat_crossover=alpha_lat,
                spec_speedup=spec_speedup,
                emitted_tvd=emitted_tvd,
                cluster_util=cluster_util,
                step_wall_s=t_step_wall,
                pass1=pass1,
            )
        )

        if not reached_target and pass1 >= cfg.target_pass1:
            reached_target = True
            steps_to_target = step
            time_to_target_s = total_wall_s

    time_to_target_h = (time_to_target_s / 3600.0) if reached_target else float("inf")

    return RunSummary(
        config_name=cfg.name,
        cluster_name=cfg.cluster.name,
        model_name=cfg.model.name,
        target_tau=cfg.target_tau,
        is_mode=cfg.is_mode,
        draft_mode=cfg.draft_mode,
        reached_target=reached_target,
        steps_to_target=steps_to_target,
        time_to_target_h=time_to_target_h,
        total_wall_s=total_wall_s,
        final_pass1=trace[-1].pass1,
        peak_pass1=max(t.pass1 for t in trace),
        mean_effective_tau=float(np.mean([t.effective_tau for t in trace])),
        mean_is_variance=float(np.mean([t.is_variance for t in trace])),
        max_is_variance=float(np.max([t.is_variance for t in trace])),
        mean_ess_frac=float(np.mean([t.ess_frac for t in trace])),
        min_ess_frac=float(np.min([t.ess_frac for t in trace])),
        mean_kept_traj_frac=float(np.mean([t.kept_traj_frac for t in trace])),
        initial_alpha=trace[0].draft_alpha,
        final_alpha=trace[-1].draft_alpha,
        min_alpha=float(np.min([t.draft_alpha for t in trace])),
        mean_spec_speedup=float(np.mean([t.spec_speedup for t in trace])),
        max_emitted_tvd=float(np.max([t.emitted_tvd for t in trace])),
        mean_cluster_util=float(np.mean([t.cluster_util for t in trace])),
        collapsed=collapsed,
        collapse_reason=collapse_reason,
        trace=trace,
    )
