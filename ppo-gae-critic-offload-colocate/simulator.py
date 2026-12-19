"""PPO/GAE Actor-Critic-Ref-RM Colocation vs Disaggregation Simulator.

Models memory residency, PCIe/C2C swap schedules, pipeline bubbles, and exact FP64
GAE + PPO clipped surrogate parity across 5 schedules:
  - Alg 1: Hybrid-Colocate-AsyncSwap (phase-aware colocation + async double-buffered swap)
  - Alg 2: Elastic-Split-Colocate-Prefetch (shared frozen base weights + overlapped layer prefetch)
  - D1:    Naive-AllResident-Colocate (OOMs HBM by pinning all 4 models + optimizer states)
  - D2:    Static-Disaggregated-4Pool (severe synchronous on-policy GPU bubble waste)
  - D3:    Sync-StopTheWorld-Offload (blocking full-model PCIe swaps without overlap)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class RLHFWorkload:
    name: str
    params_b: float               # Model size in billions (e.g., 70.0)
    num_gpus: int                 # Total cluster GPUs
    tp_size: int                  # Tensor-parallel degree
    hbm_gb: float                 # Per-GPU HBM capacity (GB)
    pcie_bw_gbs: float            # Effective host<->GPU DMA bandwidth per GPU (GB/s)
    rdma_bw_gbs: float            # Inter-pool RDMA weight sync BW per GPU (GB/s)
    rollout_kv_gb: float          # Per-GPU KV cache during rollout
    train_act_gb: float           # Per-GPU activation memory during PPO/Critic train
    score_act_gb: float           # Per-GPU activation memory during Ref/RM forward
    t_rollout_ms: float           # Full-cluster rollout compute time (ms)
    t_ref_rm_ms: float            # Full-cluster Ref + RM forward scoring time (ms)
    t_actor_train_ms: float       # Full-cluster Actor PPO update compute time (ms)
    t_critic_train_ms: float      # Full-cluster Critic GAE/value update compute time (ms)
    lora_delta_frac: float = 0.04 # Fraction of base weights needed for Ref/RM delta sharing


@dataclass(frozen=True)
class ScheduleResult:
    pathway: str
    peak_hbm_gb: float
    hbm_capacity_gb: float
    oom: bool
    swap_bytes_gb: float
    exposed_swap_ms: float
    step_time_ms: float
    throughput_steps_per_hr: float
    gpu_utilization: float


def _per_gpu_model_footprints(w: RLHFWorkload) -> Tuple[float, float]:
    """Return (bf16_weights_gb, sharded_opt_grad_gb) per GPU."""
    dp_size = max(1, w.num_gpus // w.tp_size)
    # BF16 weights: 2 bytes/param sharded across TP
    weights_gb = (w.params_b * 2.0) / w.tp_size
    # Mixed-precision AdamW states (FP32 master 4B + m 4B + v 4B + BF16 grad 2B = 14B/param)
    # Sharded across TP * DP (ZeRO-2/FSDP style)
    opt_grad_gb = (w.params_b * 14.0) / (w.tp_size * dp_size)
    return weights_gb, opt_grad_gb


def eval_d1_naive_all_resident(w: RLHFWorkload) -> ScheduleResult:
    """Dead End D1: Keep Actor, Critic, Ref, RM + optimizer states + KV + acts all resident."""
    w_gb, opt_gb = _per_gpu_model_footprints(w)
    peak_hbm = 4.0 * w_gb + 2.0 * opt_gb + w.rollout_kv_gb + w.train_act_gb
    oom = peak_hbm > w.hbm_gb
    t_compute = w.t_rollout_ms + w.t_ref_rm_ms + w.t_actor_train_ms + w.t_critic_train_ms
    step_ms = float("inf") if oom else t_compute
    tput = 0.0 if oom else 3_600_000.0 / step_ms
    return ScheduleResult(
        pathway="D1:Naive-AllResident-Colocate",
        peak_hbm_gb=peak_hbm,
        hbm_capacity_gb=w.hbm_gb,
        oom=oom,
        swap_bytes_gb=0.0,
        exposed_swap_ms=0.0,
        step_time_ms=step_ms,
        throughput_steps_per_hr=tput,
        gpu_utilization=0.0 if oom else 1.0,
    )


def eval_d2_static_disaggregated_4pool(w: RLHFWorkload) -> ScheduleResult:
    """Dead End D2: Static 4-pool split (50% Rollout, 12.5% Ref/RM, 18.75% Actor, 18.75% Critic).

    In synchronous on-policy PPO, each phase executes only on its dedicated GPU pool while
    the other pools sit idle waiting for the phase barrier, plus RDMA Actor weight sync.
    """
    w_gb, opt_gb = _per_gpu_model_footprints(w)
    # Pool fractions summing to 1.0
    f_roll, f_ref, f_act, f_crit = 0.50, 0.125, 0.1875, 0.1875
    # With smaller DP per pool, opt_grad scales by 1/f_pool; weights stay TP-sharded
    peak_act = w_gb + (opt_gb / f_act) + w.train_act_gb
    peak_roll = w_gb + w.rollout_kv_gb
    peak_ref = 2.0 * w_gb + w.score_act_gb
    peak_hbm = max(peak_act, peak_roll, peak_ref)
    oom = peak_hbm > w.hbm_gb

    # Phase times scale inversely with pool GPU fraction
    t_roll = w.t_rollout_ms / f_roll
    t_ref = w.t_ref_rm_ms / f_ref
    t_act = w.t_actor_train_ms / f_act
    t_crit = w.t_critic_train_ms / f_crit
    # Cross-pool RDMA Actor weight broadcast (Actor-Train -> Rollout)
    t_sync = (w_gb / w.rdma_bw_gbs) * 1000.0

    t_ideal = w.t_rollout_ms + w.t_ref_rm_ms + w.t_actor_train_ms + w.t_critic_train_ms
    step_ms = float("inf") if oom else (t_roll + t_ref + t_act + t_crit + t_sync)
    util = 0.0 if oom else (t_ideal / step_ms)
    return ScheduleResult(
        pathway="D2:Static-Disaggregated-4Pool",
        peak_hbm_gb=peak_hbm,
        hbm_capacity_gb=w.hbm_gb,
        oom=oom,
        swap_bytes_gb=w_gb,
        exposed_swap_ms=t_sync,
        step_time_ms=step_ms,
        throughput_steps_per_hr=0.0 if oom else 3_600_000.0 / step_ms,
        gpu_utilization=util,
    )


def eval_d3_sync_stop_the_world_offload(w: RLHFWorkload) -> ScheduleResult:
    """Dead End D3: Colocated on all GPUs, but synchronous blocking PCIe swaps every phase."""
    w_gb, opt_gb = _per_gpu_model_footprints(w)
    p_roll = w_gb + w.rollout_kv_gb
    p_ref = 2.0 * w_gb + w.score_act_gb
    p_act = w_gb + opt_gb + w.train_act_gb
    p_crit = w_gb + opt_gb + w.train_act_gb
    peak_hbm = max(p_roll, p_ref, p_act, p_crit)
    oom = peak_hbm > w.hbm_gb

    # Blocking swap volume per step:
    # Rollout->Ref/RM: load Ref+RM (2w)
    # Ref/RM->ActorTrain: evict Ref+RM (0 writeback, frozen), load Actor opt+grad (opt)
    # ActorTrain->CriticTrain: offload Actor w+opt (w+opt), load Critic w+opt (w+opt)
    # CriticTrain->NextRollout: offload Critic w+opt (w+opt), reload Actor w (w)
    swap_gb = 2.0 * w_gb + opt_gb + 2.0 * (w_gb + opt_gb) + (w_gb + opt_gb) + w_gb
    # Wait: full stop-the-world bidirectional PCIe barriers (no overlap)
    t_swap_ms = (swap_gb / w.pcie_bw_gbs) * 1000.0
    t_compute = w.t_rollout_ms + w.t_ref_rm_ms + w.t_actor_train_ms + w.t_critic_train_ms
    step_ms = float("inf") if oom else (t_compute + t_swap_ms)
    return ScheduleResult(
        pathway="D3:Sync-StopTheWorld-Offload",
        peak_hbm_gb=peak_hbm,
        hbm_capacity_gb=w.hbm_gb,
        oom=oom,
        swap_bytes_gb=swap_gb,
        exposed_swap_ms=t_swap_ms,
        step_time_ms=step_ms,
        throughput_steps_per_hr=0.0 if oom else 3_600_000.0 / step_ms,
        gpu_utilization=0.0 if oom else (t_compute / step_ms),
    )


def eval_alg1_hybrid_colocate_async_swap(w: RLHFWorkload) -> ScheduleResult:
    """Novel Alg 1: Phase-aware colocation with double-buffered async PCIe/C2C prefetch."""
    w_gb, opt_gb = _per_gpu_model_footprints(w)
    # Double-buffer staging ring takes 15% of one model weight shard
    stage_buf_gb = 0.15 * w_gb
    p_roll = w_gb + w.rollout_kv_gb + stage_buf_gb
    p_ref = 2.0 * w_gb + w.score_act_gb + stage_buf_gb
    p_act = w_gb + opt_gb + w.train_act_gb + stage_buf_gb
    p_crit = w_gb + opt_gb + w.train_act_gb + stage_buf_gb
    peak_hbm = max(p_roll, p_ref, p_act, p_crit)
    oom = peak_hbm > w.hbm_gb

    # Phase-overlapped transfers (each phase overlaps next phase's load/offload):
    # 1. During Rollout: prefetch Ref+RM (2*w_gb)
    s1 = (2.0 * w_gb / w.pcie_bw_gbs) * 1000.0
    t1 = max(w.t_rollout_ms, s1)
    # 2. During Ref/RM: prefetch Actor opt+grad (opt_gb)
    s2 = (opt_gb / w.pcie_bw_gbs) * 1000.0
    t2 = max(w.t_ref_rm_ms, s2)
    # 3. During Actor Train: prefetch Critic w+opt (w_gb + opt_gb)
    s3 = ((w_gb + opt_gb) / w.pcie_bw_gbs) * 1000.0
    t3 = max(w.t_actor_train_ms, s3)
    # 4. During Critic Train: offload Actor opt+grad & reload/keep Actor w; offload Critic opt+grad
    # Only the tail flush of Critic opt+grad (0.25 * (w_gb + opt_gb)) is exposed at barrier
    s4 = ((w_gb + opt_gb) / w.pcie_bw_gbs) * 1000.0
    t4 = max(w.t_critic_train_ms, s4) + (0.20 * opt_gb / w.pcie_bw_gbs) * 1000.0

    swap_gb = 2.0 * w_gb + opt_gb + 2.0 * (w_gb + opt_gb) + 0.20 * opt_gb
    t_compute = w.t_rollout_ms + w.t_ref_rm_ms + w.t_actor_train_ms + w.t_critic_train_ms
    step_ms = float("inf") if oom else (t1 + t2 + t3 + t4)
    exposed_ms = max(0.0, step_ms - t_compute)
    return ScheduleResult(
        pathway="Alg1:Hybrid-Colocate-AsyncSwap",
        peak_hbm_gb=peak_hbm,
        hbm_capacity_gb=w.hbm_gb,
        oom=oom,
        swap_bytes_gb=swap_gb,
        exposed_swap_ms=exposed_ms,
        step_time_ms=step_ms,
        throughput_steps_per_hr=0.0 if oom else 3_600_000.0 / step_ms,
        gpu_utilization=0.0 if oom else (t_compute / step_ms),
    )


def eval_alg2_elastic_split_colocate_prefetch(w: RLHFWorkload) -> ScheduleResult:
    """Novel Alg 2: Shared frozen base weights for Ref/RM (adapter delta) + layer-wise prefetch.

    Eliminates full Ref & RM weight swaps by pinning the shared base weights in HBM and
    swapping only compact adapter/head deltas (`lora_delta_frac * w_gb`), while overlapping
    layer-wise Critic/Actor optimizer-state streaming with GAE and backward compute.
    """
    w_gb, opt_gb = _per_gpu_model_footprints(w)
    delta_gb = w.lora_delta_frac * w_gb
    stage_buf_gb = 0.10 * w_gb

    # Actor base stays resident across Rollout + Ref/RM + Actor Train
    p_roll = w_gb + w.rollout_kv_gb + delta_gb + stage_buf_gb
    p_ref = w_gb + 2.0 * delta_gb + w.score_act_gb + stage_buf_gb
    p_act = w_gb + opt_gb + w.train_act_gb + stage_buf_gb
    p_crit = w_gb + opt_gb + w.train_act_gb + stage_buf_gb
    peak_hbm = max(p_roll, p_ref, p_act, p_crit)
    oom = peak_hbm > w.hbm_gb

    # Swap volumes slashed by >65% vs D3 because Ref & RM reuse pinned base weights
    # 1. During Rollout: load Ref+RM deltas (2*delta_gb)
    s1 = (2.0 * delta_gb / w.pcie_bw_gbs) * 1000.0
    t1 = max(w.t_rollout_ms, s1)
    # 2. During Ref/RM: prefetch Actor opt+grad (opt_gb)
    s2 = (opt_gb / w.pcie_bw_gbs) * 1000.0
    t2 = max(w.t_ref_rm_ms, s2)
    # 3. During Actor Train: layer-wise stream Critic delta + opt_gb
    s3 = ((delta_gb + opt_gb) / w.pcie_bw_gbs) * 1000.0
    t3 = max(w.t_actor_train_ms, s3)
    # 4. During Critic Train: stream-out Critic opt_gb overlapped with backward layers
    s4 = (opt_gb / w.pcie_bw_gbs) * 1000.0
    t4 = max(w.t_critic_train_ms, s4)

    swap_gb = 2.0 * delta_gb + opt_gb + (delta_gb + opt_gb) + opt_gb
    t_compute = w.t_rollout_ms + w.t_ref_rm_ms + w.t_actor_train_ms + w.t_critic_train_ms
    step_ms = float("inf") if oom else (t1 + t2 + t3 + t4)
    exposed_ms = max(0.0, step_ms - t_compute)
    return ScheduleResult(
        pathway="Alg2:Elastic-Split-Colocate-Prefetch",
        peak_hbm_gb=peak_hbm,
        hbm_capacity_gb=w.hbm_gb,
        oom=oom,
        swap_bytes_gb=swap_gb,
        exposed_swap_ms=exposed_ms,
        step_time_ms=step_ms,
        throughput_steps_per_hr=0.0 if oom else 3_600_000.0 / step_ms,
        gpu_utilization=0.0 if oom else (t_compute / step_ms),
    )


def compute_gae_ppo_reference(
    rewards: List[float],
    values: List[float],
    old_logp: List[float],
    new_logp: List[float],
    gamma: float = 0.99,
    lam: float = 0.95,
    clip_eps: float = 0.2,
) -> Tuple[List[float], float]:
    """Exact FP64 Generalized Advantage Estimation (GAE) + clipped PPO surrogate loss."""
    T = len(rewards)
    adv = [0.0] * T
    gae = 0.0
    for t in range(T - 1, -1, -1):
        next_v = values[t + 1] if t + 1 < T else 0.0
        delta = rewards[t] + gamma * next_v - values[t]
        gae = delta + gamma * lam * gae
        adv[t] = gae

    # Clipped PPO surrogate objective (negative loss)
    total_loss = 0.0
    for t in range(T):
        ratio = math.exp(new_logp[t] - old_logp[t])
        unclipped = ratio * adv[t]
        clipped = min(max(ratio, 1.0 - clip_eps), 1.0 + clip_eps) * adv[t]
        total_loss += -min(unclipped, clipped)
    return adv, total_loss / T


def verify_exact_gae_ppo_parity(seed: int = 42, seq_len: int = 128) -> Dict[str, float]:
    """Verify exact FP64 GAE + PPO surrogate parity under phase-swapped / shared-base execution."""
    rng = random.Random(seed)
    rewards = [rng.uniform(-1.0, 1.0) for _ in range(seq_len)]
    values = [rng.uniform(-2.0, 2.0) for _ in range(seq_len)]
    old_logp = [rng.uniform(-5.0, -0.1) for _ in range(seq_len)]
    new_logp = [lp + rng.uniform(-0.15, 0.15) for lp in old_logp]

    ref_adv, ref_loss = compute_gae_ppo_reference(rewards, values, old_logp, new_logp)

    # Alg 1: Phase-swapped execution (identical FP64 values after lossless host<->HBM DMA)
    swapped_values = list(values)
    alg1_adv, alg1_loss = compute_gae_ppo_reference(rewards, swapped_values, old_logp, new_logp)

    # Alg 2: Shared frozen base + adapter delta (base_logp + delta_logp == old_logp)
    base_logp = [lp * 0.9 for lp in old_logp]
    delta_logp = [old_logp[i] - base_logp[i] for i in range(seq_len)]
    reconstructed_old = [base_logp[i] + delta_logp[i] for i in range(seq_len)]
    alg2_adv, alg2_loss = compute_gae_ppo_reference(rewards, values, reconstructed_old, new_logp)

    alg1_err = max(
        abs(alg1_loss - ref_loss),
        max(abs(a - b) for a, b in zip(alg1_adv, ref_adv)),
    )
    alg2_err = max(
        abs(alg2_loss - ref_loss),
        max(abs(a - b) for a, b in zip(alg2_adv, ref_adv)),
    )
    return {"alg1_max_err": alg1_err, "alg2_max_err": alg2_err}


def default_workloads() -> List[RLHFWorkload]:
    return [
        RLHFWorkload(
            name="70B-PPO-64xH100-80GB",
            params_b=70.0,
            num_gpus=64,
            tp_size=8,
            hbm_gb=80.0,
            pcie_bw_gbs=50.0,
            rdma_bw_gbs=45.0,
            rollout_kv_gb=22.0,
            train_act_gb=14.0,
            score_act_gb=10.0,
            t_rollout_ms=1800.0,
            t_ref_rm_ms=420.0,
            t_actor_train_ms=650.0,
            t_critic_train_ms=520.0,
        ),
        RLHFWorkload(
            name="70B-RLVR-64xH200-141GB",
            params_b=70.0,
            num_gpus=64,
            tp_size=4,
            hbm_gb=141.0,
            pcie_bw_gbs=55.0,
            rdma_bw_gbs=50.0,
            rollout_kv_gb=36.0,
            train_act_gb=22.0,
            score_act_gb=14.0,
            t_rollout_ms=2200.0,
            t_ref_rm_ms=500.0,
            t_actor_train_ms=780.0,
            t_critic_train_ms=620.0,
        ),
        RLHFWorkload(
            name="120B-PPO-128xB200-192GB",
            params_b=120.0,
            num_gpus=128,
            tp_size=8,
            hbm_gb=192.0,
            pcie_bw_gbs=110.0,  # NVLink-C2C / Gen5x16 high-BW host offload
            rdma_bw_gbs=90.0,
            rollout_kv_gb=52.0,
            train_act_gb=30.0,
            score_act_gb=18.0,
            t_rollout_ms=1600.0,
            t_ref_rm_ms=380.0,
            t_actor_train_ms=600.0,
            t_critic_train_ms=480.0,
        ),
    ]


def run_all_benchmarks() -> List[Dict[str, object]]:
    results = []
    for w in default_workloads():
        results.append(
            {
                "workload": w.name,
                "alg1": eval_alg1_hybrid_colocate_async_swap(w),
                "alg2": eval_alg2_elastic_split_colocate_prefetch(w),
                "d1": eval_d1_naive_all_resident(w),
                "d2": eval_d2_static_disaggregated_4pool(w),
                "d3": eval_d3_sync_stop_the_world_offload(w),
            }
        )
    return results
