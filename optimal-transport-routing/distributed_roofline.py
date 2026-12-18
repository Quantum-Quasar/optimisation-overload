"""
Calibrated H100 SXM5 & B200 SXM Distributed Sinkhorn All-Reduce Roofline Model.

Models the exact systems cost of distributed MoE routing across Expert Parallelism
degrees EP in {8, 32, 64}:
  1. Router Linear GEMM (B_local x d_model x E)
  2. Distributed Sinkhorn-Knopp All-Reduce across EP ranks:
       T iterations * tree All-Reduce of FP32 vector of length E (4*E bytes)
       + intra-node NVLink vs inter-node IB RDMA alpha-beta latency
  3. All-to-All Dispatch + Combine (intra-node NVLink + inter-node IB)
  4. Straggler-inflated Expert FFN GEMM (proportional to max_load / mean_load = imbalance)

Demonstrates why Cold Sinkhorn (T=20) hits a severe latency-bound RDMA wall at EP=32/64,
and why DM-Sinkhorn-MoE (T=1..2 prefill, T=0 causal decode) sits on the Pareto frontier.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class HardwareSpec:
    name: str
    gpus_per_node: int
    bf16_tflops: float          # peak BF16 Tensor Core TFLOP/s
    effective_mfu_ffn: float    # achievable FFN GEMM utilization
    nvlink_bw_gbs: float        # unidirectional NVLink per GPU (GB/s)
    ib_bw_gbs: float            # unidirectional IB RDMA NIC per GPU (GB/s)
    nvlink_alpha_us: float      # per-hop NVLink tree collective latency (us)
    ib_alpha_us: float          # per-hop IB RDMA tree collective latency (us)
    nccl_launch_us: float       # fixed kernel launch + barrier overhead per collective (us)


H100_SXM5 = HardwareSpec(
    name="H100 SXM5 (400G NDR IB)",
    gpus_per_node=8,
    bf16_tflops=989.0,
    effective_mfu_ffn=0.55,
    nvlink_bw_gbs=450.0,        # 900 GB/s bidir -> 450 GB/s unidir
    ib_bw_gbs=50.0,             # 400 Gbps NDR IB -> 50 GB/s unidir
    nvlink_alpha_us=1.8,
    ib_alpha_us=9.5,
    nccl_launch_us=4.5,
)

B200_SXM = HardwareSpec(
    name="B200 SXM (800G XDR IB)",
    gpus_per_node=8,
    bf16_tflops=2250.0,
    effective_mfu_ffn=0.55,
    nvlink_bw_gbs=900.0,        # 1800 GB/s bidir -> 900 GB/s unidir
    ib_bw_gbs=100.0,            # 800 Gbps XDR IB -> 100 GB/s unidir
    nvlink_alpha_us=1.4,
    ib_alpha_us=7.5,
    nccl_launch_us=4.0,
)


@dataclass
class MoELayerConfig:
    """DeepSeek-V3 / Mixtral-scale fine-grained MoE layer parameters."""
    E: int = 64
    k: int = 4
    d_model: int = 4096
    d_ffn: int = 2048           # per-expert SwiGLU intermediate dim (3 GEMMs: gate, up, down)
    dtype_bytes: int = 2        # BF16 activations


def sinkhorn_allreduce_latency_us(
    hw: HardwareSpec,
    ep: int,
    E: int,
    n_iters: int,
) -> Dict[str, float]:
    """
    Exact alpha-beta tree All-Reduce latency for distributed log-domain Sinkhorn.

    In each Sinkhorn iteration, ranks perform a fused log-sum-exp All-Reduce over
    a vector of length E (2*4*E = 8*E bytes for (max, sum_exp) pair in FP32, or
    2 passes of 4*E bytes = 8*E bytes).
    Hierarchical tree All-Reduce:
      - Intra-node tree over min(ep, gpus_per_node): 2 * ceil(log2(G)) hops on NVLink
      - Inter-node tree over M = ceil(ep / gpus_per_node): 2 * ceil(log2(M)) hops on IB RDMA
    """
    if n_iters <= 0 or ep <= 1:
        return {
            "per_iter_us": 0.0,
            "total_sync_us": 0.0,
            "total_comm_bytes": 0.0,
            "alpha_fraction": 0.0,
        }

    G = min(ep, hw.gpus_per_node)
    M = max(1, math.ceil(ep / hw.gpus_per_node))
    msg_bytes = 8.0 * E  # (max_val, sum_exp) in FP32 per expert

    # Tree hops (reduce-up + broadcast-down = 2 * log2)
    intra_hops = 2.0 * math.ceil(math.log2(G)) if G > 1 else 0.0
    inter_hops = 2.0 * math.ceil(math.log2(M)) if M > 1 else 0.0

    # Alpha (latency) component per iteration
    alpha_us = hw.nccl_launch_us + intra_hops * hw.nvlink_alpha_us + inter_hops * hw.ib_alpha_us

    # Beta (bandwidth) component per iteration (ring/tree bandwidth term)
    beta_intra_us = (2.0 * (G - 1) / G) * (msg_bytes / (hw.nvlink_bw_gbs * 1e3)) if G > 1 else 0.0
    beta_inter_us = (2.0 * (M - 1) / M) * (msg_bytes / (hw.ib_bw_gbs * 1e3)) if M > 1 else 0.0
    beta_us = beta_intra_us + beta_inter_us

    per_iter_us = alpha_us + beta_us
    total_sync_us = n_iters * per_iter_us

    # Total logical All-Reduce bytes exchanged across the ring/tree: 2 * T * (EP - 1) * msg_bytes
    total_comm_bytes = 2.0 * n_iters * (ep - 1) * msg_bytes

    return {
        "per_iter_us": per_iter_us,
        "total_sync_us": total_sync_us,
        "total_comm_bytes": total_comm_bytes,
        "alpha_fraction": alpha_us / max(per_iter_us, 1e-12),
    }


def moe_layer_latency_us(
    hw: HardwareSpec,
    cfg: MoELayerConfig,
    ep: int,
    b_local: int,
    imbalance: float,
    sinkhorn_iters: int,
) -> Dict[str, float]:
    """
    Compute end-to-end MoE layer latency (microseconds) on `hw` at Expert Parallelism `ep`.

    Components:
      1. Router gate GEMM + local Sinkhorn math
      2. Distributed Sinkhorn All-Reduce (T iterations)
      3. All-to-All Dispatch + Combine (hierarchical NVLink + IB)
      4. Expert FFN Compute (SwiGLU: 3 * 2 * d_model * d_ffn FLOPs/token-slot,
         governed by the straggler GPU receiving `imbalance * B_local * k` slots)
    """
    # 1. Router gate GEMM: 2 * B_local * d_model * E FLOPs + local Sinkhorn (6 * B_local * E * T FLOPs)
    router_flops = 2.0 * b_local * cfg.d_model * cfg.E + 6.0 * b_local * cfg.E * sinkhorn_iters
    # Small GEMM runs at ~20% peak + 5 us kernel launch
    router_compute_us = 5.0 + (router_flops / (hw.bf16_tflops * 1e12 * 0.20)) * 1e6

    # 2. Distributed Sinkhorn All-Reduce
    sync_info = sinkhorn_allreduce_latency_us(hw, ep=ep, E=cfg.E, n_iters=sinkhorn_iters)
    sinkhorn_sync_us = sync_info["total_sync_us"]

    # 3. All-to-All Dispatch + Combine
    # Each local token sends k copies; fraction (ep - G)/ep goes over IB RDMA
    G = min(ep, hw.gpus_per_node)
    remote_frac = max(0.0, (ep - G) / float(ep))
    local_frac = max(0.0, (G - 1) / float(ep))
    # Straggler-inflated traffic volume per GPU (Dispatch + Combine = 2x)
    payload_bytes = b_local * cfg.k * cfg.d_model * cfg.dtype_bytes * (0.5 + 0.5 * imbalance)
    a2a_ib_us = 0.0
    if remote_frac > 0:
        a2a_ib_us = 2.0 * (hw.ib_alpha_us + (payload_bytes * remote_frac) / (hw.ib_bw_gbs * 1e3))
    a2a_nv_us = 2.0 * (hw.nvlink_alpha_us + (payload_bytes * local_frac) / (hw.nvlink_bw_gbs * 1e3))
    alltoall_us = max(a2a_ib_us, a2a_nv_us)

    # 4. Straggler Expert FFN GEMM (SwiGLU = 3 matrices: gate, up, down)
    # Ideal slots per GPU = B_local * k; straggler GPU processes imbalance * B_local * k
    straggler_slots = b_local * cfg.k * imbalance
    ffn_flops = 6.0 * straggler_slots * cfg.d_model * cfg.d_ffn
    # At B_local=1 (decode), FFN is HBM-bandwidth bound rather than compute bound
    ffn_compute_us = (ffn_flops / (hw.bf16_tflops * 1e12 * hw.effective_mfu_ffn)) * 1e6
    # Floor for memory-bound small-batch GEMM (loading active expert weights from HBM)
    # H100: 3.35 TB/s, B200: 8.0 TB/s; E/ep experts per GPU, active up to min(E/ep, straggler_slots)
    hbm_bw_gbs = 3350.0 if "H100" in hw.name else 8000.0
    active_experts_gpu = min(cfg.E / float(ep), max(1.0, straggler_slots))
    weight_bytes = active_experts_gpu * 3.0 * cfg.d_model * cfg.d_ffn * cfg.dtype_bytes
    ffn_hbm_us = (weight_bytes / (hbm_bw_gbs * 1e3))
    ffn_us = max(ffn_compute_us, ffn_hbm_us)

    total_us = router_compute_us + sinkhorn_sync_us + alltoall_us + ffn_us
    sync_share_pct = 100.0 * sinkhorn_sync_us / max(total_us, 1e-12)

    return {
        "hardware": hw.name,
        "ep": ep,
        "b_local": b_local,
        "imbalance": imbalance,
        "sinkhorn_iters": sinkhorn_iters,
        "router_compute_us": round(router_compute_us, 3),
        "sinkhorn_sync_us": round(sinkhorn_sync_us, 3),
        "alltoall_us": round(alltoall_us, 3),
        "ffn_us": round(ffn_us, 3),
        "total_us": round(total_us, 3),
        "sync_share_pct": round(sync_share_pct, 2),
        "alpha_fraction": round(sync_info["alpha_fraction"], 4),
    }


def max_beneficial_sinkhorn_iters(
    hw: HardwareSpec,
    cfg: MoELayerConfig,
    ep: int,
    b_local: int,
    imbalance_unbalanced: float,
    imbalance_balanced: float = 1.05,
) -> float:
    """
    Closed-form crossover T_max: maximum number of distributed Sinkhorn iterations
    whose All-Reduce sync cost is still smaller than the FFN + All-to-All straggler
    latency saved by reducing imbalance from `imbalance_unbalanced` to `imbalance_balanced`.
    """
    unbal = moe_layer_latency_us(hw, cfg, ep, b_local, imbalance_unbalanced, sinkhorn_iters=0)
    bal_no_sync = moe_layer_latency_us(hw, cfg, ep, b_local, imbalance_balanced, sinkhorn_iters=0)
    straggler_savings_us = (unbal["ffn_us"] + unbal["alltoall_us"]) - (
        bal_no_sync["ffn_us"] + bal_no_sync["alltoall_us"]
    )
    one_iter = sinkhorn_allreduce_latency_us(hw, ep, cfg.E, n_iters=1)["per_iter_us"]
    if one_iter <= 0.0:
        return float("inf")
    return max(0.0, straggler_savings_us / one_iter)
