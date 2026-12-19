#!/usr/bin/env python3
"""End-to-End Trillion-Parameter MoE+Dense LLM Training Simulator (`Trillion5D-ParetoSim`).

Composes:
  - 5D Parallelism: DP/FSDP2 + TP + SP + PP (1F1B / Interleaved 1F1B) + EP (MoE All-to-All)
  - Precision Roofline: BF16, FP8 (2x), NVFP4 (4x) compute & communication compression
  - Checkpointing: Sync Storage vs Async RDMA Snapshot Staging with Young-Daly optimal interval
  - Straggler Tail Latency: SciPy log-normal extreme-value order statistics across 16K–100K GPUs

Outputs unified MFU, communication exposure, pipeline bubble, checkpoint stall,
effective goodput (TFLOPS/GPU and M tokens/s), and $/1M tokens across 16K–100K GPUs.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
from scipy.stats import lognorm


@dataclass(frozen=True)
class ModelSpec:
    """1.02T-parameter MoE+Dense LLM (128 layers, 256 experts, top-8 active, ~68B active)."""
    total_params_b: float = 1020.0
    active_params_b: float = 68.0
    num_layers: int = 128
    d_model: int = 8192
    num_experts: int = 256
    top_k: int = 8
    seq_len: int = 8192


@dataclass(frozen=True)
class ClusterSpec:
    """Blackwell-class GPU cluster spec (GB200 NVL72 domains + 800 Gb/s RDMA fabric)."""
    bf16_tflops: float = 2250.0
    fp8_tflops: float = 4500.0
    nvfp4_tflops: float = 9000.0
    nvlink_bw_gbs: float = 1800.0     # bidirectional per GPU inside NVL72 domain
    rdma_bw_gbs: float = 100.0        # 800 Gb/s InfiniBand per GPU across nodes
    nvl_domain_size: int = 72
    hbm_gb: float = 192.0
    gpu_hourly_usd: float = 3.50
    gpu_failure_rate_per_hr: float = 5.5e-6  # ~1 failure every ~1.8 hrs at 100K GPUs


@dataclass(frozen=True)
class TrainingConfig:
    name: str
    tp: int
    pp: int
    ep: int
    sp: bool
    precision: str          # "bf16" | "fp8" | "nvfp4"
    interleaved_v: int      # 1 for standard 1F1B, 4 for interleaved 1F1B
    async_rdma_ckpt: bool
    straggler_mitigation: bool
    microbatch_seqs: int = 1


def precision_params(prec: str, hw: ClusterSpec) -> tuple[float, float, float]:
    """Return `(peak_tflops, kernel_eff, comm_bytes_per_elem)` for precision mode."""
    if prec == "bf16":
        return hw.bf16_tflops, 0.78, 2.0
    if prec == "fp8":
        return hw.fp8_tflops, 0.72, 1.0
    if prec == "nvfp4":
        # NVFP4: 4x peak FLOPS, 0.63 tensor-core eff (dual-scale + Hadamard overhead), 4.5 bits/elem
        return hw.nvfp4_tflops, 0.63, 0.5625
    raise ValueError(f"Unknown precision: {prec}")


def straggler_tail_multiplier(num_gpus: int, mitigated: bool) -> float:
    """Compute synchronous barrier slowdown factor `1 + tail_frac` via SciPy log-normal max.

    Models per-GPU step-time jitter `LogNormal(0, sigma)` across `N` GPUs using the
    exact extreme-value quantile `F^{-1}(1 - 1/N)`.
    Proactive straggler mitigation (hedged / outlier-isolated scheduling + async overlap)
    reduces effective jitter `sigma` from `0.055` to `0.012`.
    """
    sigma = 0.012 if mitigated else 0.055
    q = 1.0 - 1.0 / float(max(num_gpus, 2))
    # Median of LogNormal(0, sigma) is 1.0; extreme quantile gives expected max/median ratio
    max_ratio = float(lognorm.ppf(q, s=sigma, scale=1.0))
    return max(1.0, max_ratio)


def simulate_config(
    num_gpus: int,
    cfg: TrainingConfig,
    model: ModelSpec = ModelSpec(),
    hw: ClusterSpec = ClusterSpec(),
) -> Dict[str, Any]:
    """Simulate end-to-end step time, MFU, bubble, comm exposure, goodput, and $/1M tokens."""
    assert num_gpus % (cfg.tp * cfg.pp) == 0, f"N={num_gpus} not divisible by TP*PP"
    dp = num_gpus // (cfg.tp * cfg.pp)
    assert cfg.ep <= dp * cfg.tp, "EP exceeds DP*TP"

    peak_tflops, kernel_eff, elem_bytes = precision_params(cfg.precision, hw)

    # Global batch size scales with cluster size (keep >= 8 microbatches/DP rank where possible)
    # 16K GPUs -> 4096 seqs (33.5M tokens), 100K GPUs -> 24576 seqs (201M tokens)
    global_batch_seqs = max(4096, (num_gpus // 4))
    global_batch_tokens = global_batch_seqs * model.seq_len

    # Number of microbatches M per DP rank
    m_microbatches = max(1, global_batch_seqs // max(1, dp * cfg.microbatch_seqs))

    # 1. Pure compute time per step (6 * P_active * tokens_per_gpu)
    # Using standard 6*N_active FLOPs/token (fwd + bwd + activation recompute ~ 7.2*N_active)
    flops_per_token = 6.0 * model.active_params_b * 1e9
    total_step_flops = flops_per_token * global_batch_tokens
    flops_per_gpu = total_step_flops / float(num_gpus)
    t_comp_ideal = flops_per_gpu / (peak_tflops * 1e12)
    t_comp = t_comp_ideal / kernel_eff

    # 2. 5D Communication times (per microbatch summed over step, in seconds)
    tokens_per_dp_step = global_batch_tokens / float(dp)
    layers_per_pp = model.num_layers / float(cfg.pp)

    # 2a. TP + SP AllGather/ReduceScatter (4 collectives per layer, fwd+bwd)
    # Stays inside NVLink if TP <= 8 (or NVL72); spills to slow RDMA if TP > nvl_domain_size/2 or TP >= 32
    if cfg.tp == 1:
        t_tp_comm = 0.0
    else:
        tp_bw = hw.nvlink_bw_gbs if cfg.tp <= 16 else hw.rdma_bw_gbs * 1.4
        # Volume per GPU per layer: 4 * (TP-1)/TP * tokens_per_dp * d_model * elem_bytes (fwd+bwd)
        sp_factor = 1.0 if cfg.sp else 1.25
        tp_bytes = (
            4.0
            * ((cfg.tp - 1) / float(cfg.tp))
            * tokens_per_dp_step
            * model.d_model
            * elem_bytes
            * layers_per_pp
            * sp_factor
        )
        t_tp_comm = (tp_bytes / 1e9) / tp_bw
        # TP is largely on the critical path (only ~35% overlap possible with GEMM)
        t_tp_exposed = 0.65 * t_tp_comm

    if cfg.tp == 1:
        t_tp_exposed = 0.0

    # 2b. EP All-to-All (MoE dispatch + combine in fwd and bwd = 4 All-to-Alls per MoE layer)
    # If TP * EP <= NVL72 (72), EP stays inside ultra-fast NVLink! Otherwise crosses RDMA!
    if cfg.ep == 1:
        t_ep_exposed = 0.0
    else:
        ep_intra_nvl = (cfg.tp * cfg.ep) <= hw.nvl_domain_size
        ep_bw = hw.nvlink_bw_gbs * 0.75 if ep_intra_nvl else hw.rdma_bw_gbs * 0.85
        # 4 * (EP-1)/EP * tokens_per_dp/TP * top_k * d_model * elem_bytes * layers_per_pp
        ep_bytes = (
            4.0
            * ((cfg.ep - 1) / float(cfg.ep))
            * (tokens_per_dp_step / float(cfg.tp))
            * model.top_k
            * model.d_model
            * elem_bytes
            * layers_per_pp
        )
        t_ep_comm = (ep_bytes / 1e9) / ep_bw
        # DualPipe / async EP overlaps up to 75% with dense/shared-expert compute
        t_ep_exposed = max(0.0, t_ep_comm - 0.55 * t_comp) + 0.15 * t_ep_comm

    # 2c. FSDP2 / DP Weight AllGather + Grad ReduceScatter across RDMA (overlapped with compute)
    params_per_pp = (model.total_params_b * 1e9) / float(cfg.pp)
    # Only non-expert + expert shard weights per GPU: FSDP2 gathers weights in elem_bytes, reduces grads in BF16 (2B)
    dp_bytes = (params_per_pp / float(cfg.tp * max(1, cfg.ep))) * (elem_bytes + 2.0) * 2.0
    t_dp_comm = (dp_bytes / 1e9) / (hw.rdma_bw_gbs * 0.85)
    # FSDP2 overlaps backward ReduceScatter & forward AllGather with compute
    t_dp_exposed = max(0.0, t_dp_comm - 0.70 * t_comp)

    # 2d. PP P2P activation send/recv + pipeline bubble
    if cfg.pp == 1:
        bubble_frac = 0.0
        t_pp_p2p = 0.0
    else:
        bubble_frac = (cfg.pp - 1) / float(cfg.interleaved_v * m_microbatches + (cfg.pp - 1))
        pp_bytes = 2.0 * (tokens_per_dp_step / float(cfg.tp)) * model.d_model * elem_bytes
        t_pp_p2p = (pp_bytes / 1e9) / hw.rdma_bw_gbs

    # 3. Combined step time before stragglers & checkpointing
    t_comm_exposed = t_tp_exposed + t_ep_exposed + t_dp_exposed + t_pp_p2p
    t_active_step = t_comp + t_comm_exposed
    t_bubble = t_active_step * (bubble_frac / max(1.0 - bubble_frac, 1e-6))
    t_step_pre_straggler = t_active_step + t_bubble

    # 4. Straggler tail latency (SciPy log-normal order statistic over N GPUs)
    tail_mult = straggler_tail_multiplier(num_gpus, mitigated=cfg.straggler_mitigation)
    t_step_with_tail = t_step_pre_straggler * tail_mult

    # 5. Checkpointing & Failure Recovery Goodput (Young-Daly optimal interval)
    # Cluster MTBF (seconds) = 3600 / (N * gpu_failure_rate_per_hr)
    mtbf_sec = 3600.0 / (float(num_gpus) * hw.gpu_failure_rate_per_hr)
    t_ckpt_stall = 1.8 if cfg.async_rdma_ckpt else 95.0  # Async RDMA snapshot vs Sync parallel FS
    t_restart_sec = 45.0 if cfg.async_rdma_ckpt else 180.0
    # Young-Daly optimal checkpoint interval I* = sqrt(2 * t_ckpt_stall * mtbf)
    opt_interval_sec = max(60.0, math.sqrt(2.0 * t_ckpt_stall * mtbf_sec))
    # Fraction of wall-clock lost to checkpoint stalls + expected rollback (I*/2) + restart
    ckpt_overhead_frac = t_ckpt_stall / (opt_interval_sec + t_ckpt_stall)
    fail_lost_frac = (0.5 * opt_interval_sec + t_restart_sec) / (mtbf_sec + 0.5 * opt_interval_sec + t_restart_sec)
    availability = max(0.10, (1.0 - ckpt_overhead_frac) * (1.0 - fail_lost_frac))

    # 6. Memory feasibility check (HBM3e 192 GB)
    # FSDP2 shards 16 bytes/param (FP32 master + Adam m,v + grad) across DP * TP * PP
    # Plus activations ~ 24 GB / TP (reduced by SP + selective recompute)
    model_state_gb = (model.total_params_b * 16.0) / float(num_gpus)
    act_mem_gb = (28.0 if cfg.sp else 52.0) / float(min(cfg.tp, 8))
    hbm_used_gb = model_state_gb + act_mem_gb
    hbm_feasible = hbm_used_gb <= hw.hbm_gb

    # 7. Headline Metrics: MFU (relative to native precision peak), Effective Goodput, $/1M tokens
    raw_mfu = t_comp_ideal / t_step_with_tail
    effective_mfu = raw_mfu * availability
    eff_tflops_per_gpu = effective_mfu * peak_tflops
    # BF16-equivalent MFU for apples-to-apples throughput comparison
    bf16_equiv_mfu = eff_tflops_per_gpu / hw.bf16_tflops

    eff_tokens_per_sec = (global_batch_tokens / t_step_with_tail) * availability
    cluster_usd_per_sec = (num_gpus * hw.gpu_hourly_usd) / 3600.0
    usd_per_1m_tokens = (cluster_usd_per_sec / max(eff_tokens_per_sec, 1e-9)) * 1e6

    return {
        "name": cfg.name,
        "num_gpus": num_gpus,
        "precision": cfg.precision,
        "dp": dp,
        "m_microbatches": m_microbatches,
        "hbm_used_gb": hbm_used_gb,
        "hbm_feasible": hbm_feasible,
        "t_step_sec": t_step_with_tail,
        "comm_exposed_pct": 100.0 * t_comm_exposed / t_step_with_tail,
        "bubble_pct": 100.0 * bubble_frac,
        "straggler_overhead_pct": 100.0 * (tail_mult - 1.0),
        "ckpt_avail_pct": 100.0 * availability,
        "raw_mfu_pct": 100.0 * raw_mfu,
        "effective_mfu_pct": 100.0 * effective_mfu,
        "eff_tflops_per_gpu": eff_tflops_per_gpu,
        "bf16_equiv_mfu_pct": 100.0 * bf16_equiv_mfu,
        "eff_m_tokens_per_sec": eff_tokens_per_sec / 1e6,
        "usd_per_1m_tokens": usd_per_1m_tokens,
    }


def default_configs() -> List[TrainingConfig]:
    """Six representative configurations spanning baselines, graveyard failure modes, and Pareto optima."""
    return [
        TrainingConfig("BF16-Sync-1F1B", tp=8, pp=8, ep=8, sp=True, precision="bf16", interleaved_v=1, async_rdma_ckpt=False, straggler_mitigation=False),
        TrainingConfig("TP32-RDMA-Spill", tp=32, pp=8, ep=8, sp=True, precision="fp8", interleaved_v=4, async_rdma_ckpt=True, straggler_mitigation=True),
        TrainingConfig("PP64-BubbleCliff", tp=4, pp=64, ep=16, sp=True, precision="fp8", interleaved_v=1, async_rdma_ckpt=True, straggler_mitigation=True),
        TrainingConfig("FP8-Sync-Unmitig", tp=8, pp=8, ep=8, sp=True, precision="fp8", interleaved_v=4, async_rdma_ckpt=False, straggler_mitigation=False),
        TrainingConfig("Trillion5D-FP8", tp=4, pp=8, ep=16, sp=True, precision="fp8", interleaved_v=4, async_rdma_ckpt=True, straggler_mitigation=True),
        TrainingConfig("Trillion5D-NVFP4", tp=4, pp=8, ep=16, sp=True, precision="nvfp4", interleaved_v=4, async_rdma_ckpt=True, straggler_mitigation=True),
    ]


def run_cluster_sweep(
    cluster_sizes: List[int] | None = None,
) -> Dict[int, Dict[str, Dict[str, Any]]]:
    """Evaluate all configurations across 16K–98K (~100K) GPU clusters."""
    if cluster_sizes is None:
        cluster_sizes = [16384, 32768, 65536, 98304]
    cfgs = default_configs()
    out: Dict[int, Dict[str, Dict[str, Any]]] = {}
    for n_gpus in cluster_sizes:
        out[n_gpus] = {c.name: simulate_config(n_gpus, c) for c in cfgs}
    return out


if __name__ == "__main__":
    t0 = time.perf_counter()
    sweep = run_cluster_sweep()
    for n_gpus, rows in sweep.items():
        print(f"\n=== 1.02T MoE+Dense Cluster Benchmark (N={n_gpus:,} GPUs) ===")
        for name, r in rows.items():
            print(
                f"{name:18s} | EffMFU={r['effective_mfu_pct']:5.1f}% | "
                f"EffTFLOPS={r['eff_tflops_per_gpu']:6.0f} | "
                f"Comm={r['comm_exposed_pct']:4.1f}% | Bub={r['bubble_pct']:4.1f}% | "
                f"Avail={r['ckpt_avail_pct']:4.1f}% | "
                f"Goodput={r['eff_m_tokens_per_sec']:5.2f}M tok/s | "
                f"$/1Mtok=${r['usd_per_1m_tokens']:.3f}"
            )
    print(f"\nTotal runtime: {time.perf_counter() - t0:.2f}s")
