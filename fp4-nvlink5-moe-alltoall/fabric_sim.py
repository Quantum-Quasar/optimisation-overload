"""
fabric_sim.py — Blackwell GB200 NVL72 (NVLink-5 1.8 TB/s bidir + NVLS Multicast/SHARP)
+ 800G XDR InfiniBand MoE All-to-All traffic & latency simulator.

Models:
  - Single-rack NVL72 domains (EP in {8, 32, 72})
  - Multi-rack NVL72 + 800G IB domains (EP=144 [2x72], EP=256 [4x64 across 4 NVL72 racks])
  - Zipfian expert skew (s = 1.2) with rack-striped placement (each rack hosts balanced
    hot/cold experts while individual GPUs inside each rack experience Zipfian skew)
  - Hardware-fused TMA epilogue FWHT+NVFP4 vs standalone software codec crossover M*_NVL5
  - Density-gated NVLS multicast vs un-gated NVLS multicast on sparse top-2 routing
  - Rail-aligned hierarchical IB deduplication + intra-rack NVLS-SHARP pre-combine
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from quantizers import (
    BYTES_BF16,
    BYTES_NVFP4_BLK16,
    hybrid_outlier_bytes_per_elem,
)


@dataclass(frozen=True)
class FabricSpec:
    """Blackwell GB200 NVL72 + 800G XDR IB fabric parameters."""

    nvl72_domain: int = 72
    nvl5_uni_gbps: float = 900.0        # 1.8 TB/s bidirectional = 900 GB/s unidirectional
    ib800_uni_gbps: float = 100.0       # 800 Gb/s = 100 GB/s unidirectional per GPU (ConnectX-8)
    alpha_nvl5_us: float = 1.2          # Zero-copy TMA / NVSHMEM NVLink-5 base latency
    alpha_nvls_us: float = 1.6          # NVLS multicast / SHARP switch reduction latency
    alpha_ib_us: float = 4.5            # 800G IB RDMA base latency
    delta_codec_sw_us: float = 11.5     # Standalone software FWHT + NVFP4 quant/dequant overhead
    delta_codec_fused_us: float = 0.9   # Hardware-fused TMA epilogue FWHT + NVFP4 overhead
    nvl5_efficiency: float = 0.88       # Achievable NVLink-5 sustained fabric utilization
    ib_efficiency: float = 0.85         # Achievable 800G IB sustained fabric utilization
    outlier_frac: float = 0.015         # 1.5% outlier channels bypassed in BF16 on Combine

    @property
    def eff_nvl5_gbps(self) -> float:
        return self.nvl5_uni_gbps * self.nvl5_efficiency

    @property
    def eff_ib_gbps(self) -> float:
        return self.ib800_uni_gbps * self.ib_efficiency

    @property
    def bytes_hybrid_combine(self) -> float:
        return hybrid_outlier_bytes_per_elem(self.outlier_frac)


DEFAULT_FABRIC = FabricSpec()


def theoretical_crossover_bytes(
    delta_alpha_us: float,
    b_base: float,
    b_quant: float,
    bw_gbps: float,
) -> float:
    """
    Exact closed-form crossover message size M* (in BF16-equivalent bytes) where
    wire-time savings equal codec latency overhead:
      T_quant(M) < T_base(M)  <=>  M > M* = delta_alpha_us * bw_gbps * 1e3 / (1 - b_quant/b_base).
    """
    if b_quant >= b_base:
        return math.inf
    frac_saved = 1.0 - (b_quant / b_base)
    return (delta_alpha_us * bw_gbps * 1e3) / frac_saved


def rack_layout(ep: int, domain_size: int = 72) -> tuple[int, int]:
    """
    Partition EP GPUs cleanly across NVL72 rack domains.
      EP in {8, 32, 72} -> 1 rack of EP GPUs
      EP = 144 -> 2 racks of 72 GPUs
      EP = 256 -> 4 racks of 64 GPUs (each inside an NVL72 domain)
    """
    if ep <= domain_size:
        return 1, ep
    num_racks = math.ceil(ep / domain_size)
    if ep % num_racks != 0:
        raise ValueError(f"EP={ep} not evenly divisible across {num_racks} NVL72 racks")
    return num_racks, ep // num_racks


@dataclass
class RoutingWorkload:
    """Simulated MoE routing table for one GPU rank's local tokens + cluster imbalance."""

    ep: int
    num_racks: int
    gpus_per_rack: int
    num_experts: int
    top_k: int
    batch_tokens_per_gpu: int
    hidden_dim: int
    zipf_s: float
    dest_gpus: np.ndarray
    gates: np.ndarray
    straggler_skew_gpu: float
    straggler_skew_rack: float
    avg_remote_copies_flat: float
    avg_remote_racks_unique: float
    avg_local_rack_copies: float
    avg_intra_rack_fanout_when_remote: float


def generate_zipf_routing(
    ep: int,
    batch_tokens_per_gpu: int = 256,
    num_experts: int = 256,
    top_k: int = 8,
    hidden_dim: int = 7168,
    zipf_s: float = 1.2,
    seed: int = 20261218,
    domain_size: int = 72,
) -> RoutingWorkload:
    """
    Generate deterministic Zipfian (s=1.2) MoE routing across EP GPUs and R NVL72 racks.
    Experts are rack-striped (expert e -> rack e % R, local GPU (e // R) % G_rack),
    matching real multi-rack deployments where each NVL72 rack hosts a balanced mix of
    hot and cold experts while per-GPU load inside each rack exhibits Zipfian skew.
    """
    rng = np.random.default_rng(seed + ep * 31 + top_k * 7 + batch_tokens_per_gpu)
    num_racks, gpus_per_rack = rack_layout(ep, domain_size=domain_size)

    ranks = np.arange(1, num_experts + 1, dtype=np.float64)
    if zipf_s > 0.0:
        probs = 1.0 / (ranks ** zipf_s)
    else:
        probs = np.ones(num_experts, dtype=np.float64)
    probs /= probs.sum()

    # Rack-striped expert placement across R NVL72 racks
    e_idx = np.arange(num_experts)
    expert_to_rack = e_idx % num_racks
    expert_local_gpu = (e_idx // num_racks) % gpus_per_rack
    expert_to_gpu = expert_to_rack * gpus_per_rack + expert_local_gpu

    # Sample top-k distinct experts without replacement per token using Gumbel-top-k
    log_p = np.log(probs + 1e-30)
    gumbel = -np.log(
        -np.log(rng.uniform(1e-12, 1.0 - 1e-12, size=(batch_tokens_per_gpu, num_experts)))
    )
    scores = log_p[None, :] + gumbel
    top_experts = np.argpartition(scores, -top_k, axis=1)[:, -top_k:]

    raw_gates = np.take_along_axis(scores, top_experts, axis=1)
    raw_gates = raw_gates - np.max(raw_gates, axis=1, keepdims=True)
    gates = np.exp(raw_gates)
    gates /= np.sum(gates, axis=1, keepdims=True)

    dest_gpus = expert_to_gpu[top_experts]
    dest_racks = dest_gpus // gpus_per_rack

    # Exact analytical straggler skew from expert probability distribution
    gpu_load_prob = np.zeros(ep, dtype=np.float64)
    for e in range(num_experts):
        gpu_load_prob[expert_to_gpu[e]] += probs[e]
    straggler_skew_gpu = float(np.max(gpu_load_prob) / np.mean(gpu_load_prob))

    rack_load_prob = np.zeros(num_racks, dtype=np.float64)
    for g in range(ep):
        rack_load_prob[g // gpus_per_rack] += gpu_load_prob[g]
    straggler_skew_rack = float(np.max(rack_load_prob) / np.mean(rack_load_prob))

    # Measure flat vs rail-aligned deduplicated traffic averaged over all R home racks
    remote_copies_list = []
    remote_unique_racks_list = []
    local_copies_list = []
    fanout_list = []

    for i in range(batch_tokens_per_gpu):
        home_rack = i % num_racks
        racks_i = dest_racks[i]
        is_remote = racks_i != home_rack
        n_remote_copies = int(np.sum(is_remote))
        n_local_copies = top_k - n_remote_copies
        uniq_remote = np.unique(racks_i[is_remote])
        n_uniq_remote = int(len(uniq_remote))

        remote_copies_list.append(n_remote_copies)
        remote_unique_racks_list.append(n_uniq_remote)
        local_copies_list.append(n_local_copies)
        if n_uniq_remote > 0:
            fanout_list.append(n_remote_copies / n_uniq_remote)

    return RoutingWorkload(
        ep=ep,
        num_racks=num_racks,
        gpus_per_rack=gpus_per_rack,
        num_experts=num_experts,
        top_k=top_k,
        batch_tokens_per_gpu=batch_tokens_per_gpu,
        hidden_dim=hidden_dim,
        zipf_s=zipf_s,
        dest_gpus=dest_gpus,
        gates=gates,
        straggler_skew_gpu=straggler_skew_gpu,
        straggler_skew_rack=straggler_skew_rack,
        avg_remote_copies_flat=float(np.mean(remote_copies_list)),
        avg_remote_racks_unique=float(np.mean(remote_unique_racks_list)),
        avg_local_rack_copies=float(np.mean(local_copies_list)),
        avg_intra_rack_fanout_when_remote=float(np.mean(fanout_list)) if fanout_list else 1.0,
    )


@dataclass
class CommResult:
    """Simulated MoE All-to-All (Dispatch + Combine) traffic and latency metrics."""

    method: str
    ep: int
    batch_tokens: int
    top_k: int
    nvl5_bytes_per_gpu: float
    ib_bytes_per_gpu: float
    total_bytes_per_gpu: float
    dispatch_us: float
    combine_us: float
    total_us: float
    codec_active: bool
    multicast_active: bool
    multicast_waste_frac: float


def simulate_method(
    method: str,
    wl: RoutingWorkload,
    spec: FabricSpec = DEFAULT_FABRIC,
) -> CommResult:
    """
    Simulate MoE All-to-All (Dispatch + Combine) for a given collective algorithm
    on Blackwell GB200 NVL72 + 800G IB.
    """
    B = wl.batch_tokens_per_gpu
    H = wl.hidden_dim
    k = wl.top_k
    elems_per_token = float(H)
    bf16_token_bytes = elems_per_token * BYTES_BF16

    gpu_skew = wl.straggler_skew_gpu
    rack_skew = wl.straggler_skew_rack

    bf16_dispatch_bytes_nvl = B * k * bf16_token_bytes
    bf16_dispatch_bytes_ib = B * wl.avg_remote_copies_flat * bf16_token_bytes

    m_star_fused_nvl = theoretical_crossover_bytes(
        spec.delta_codec_fused_us, BYTES_BF16, BYTES_NVFP4_BLK16, spec.eff_nvl5_gbps
    )
    m_star_fused_ib = theoretical_crossover_bytes(
        spec.delta_codec_fused_us, BYTES_BF16, BYTES_NVFP4_BLK16, spec.eff_ib_gbps
    )

    codec_active = False
    multicast_active = False
    multicast_waste_frac = 0.0

    if method == "Flat-BF16-A2A":
        b_disp = BYTES_BF16
        b_comb = BYTES_BF16
        nvl_disp = B * wl.avg_local_rack_copies * elems_per_token * b_disp
        nvl_comb = B * wl.avg_local_rack_copies * elems_per_token * b_comb
        ib_disp = B * wl.avg_remote_copies_flat * elems_per_token * b_disp
        ib_comb = B * wl.avg_remote_copies_flat * elems_per_token * b_comb

        t_disp_nvl = spec.alpha_nvl5_us + (nvl_disp * gpu_skew) / (spec.eff_nvl5_gbps * 1e3)
        t_disp_ib = (
            spec.alpha_ib_us + (ib_disp * gpu_skew) / (spec.eff_ib_gbps * 1e3)
            if wl.num_racks > 1
            else 0.0
        )
        t_comb_nvl = spec.alpha_nvl5_us + (nvl_comb * gpu_skew) / (spec.eff_nvl5_gbps * 1e3)
        t_comb_ib = (
            spec.alpha_ib_us + (ib_comb * gpu_skew) / (spec.eff_ib_gbps * 1e3)
            if wl.num_racks > 1
            else 0.0
        )
        dispatch_us = max(t_disp_nvl, t_disp_ib)
        combine_us = max(t_comb_nvl, t_comb_ib)

    elif method == "SW-Had-NVFP4-A2A":
        # Dead End D2: Always-on software FWHT + NVFP4 codec without M* gate
        codec_active = True
        b_disp = BYTES_NVFP4_BLK16
        b_comb = spec.bytes_hybrid_combine
        nvl_disp = B * wl.avg_local_rack_copies * elems_per_token * b_disp
        nvl_comb = B * wl.avg_local_rack_copies * elems_per_token * b_comb
        ib_disp = B * wl.avg_remote_copies_flat * elems_per_token * b_disp
        ib_comb = B * wl.avg_remote_copies_flat * elems_per_token * b_comb

        t_disp_nvl = (
            spec.alpha_nvl5_us
            + spec.delta_codec_sw_us
            + (nvl_disp * gpu_skew) / (spec.eff_nvl5_gbps * 1e3)
        )
        t_disp_ib = (
            spec.alpha_ib_us
            + spec.delta_codec_sw_us
            + (ib_disp * gpu_skew) / (spec.eff_ib_gbps * 1e3)
            if wl.num_racks > 1
            else 0.0
        )
        t_comb_nvl = (
            spec.alpha_nvl5_us
            + 0.5 * spec.delta_codec_sw_us
            + (nvl_comb * gpu_skew) / (spec.eff_nvl5_gbps * 1e3)
        )
        t_comb_ib = (
            spec.alpha_ib_us
            + 0.5 * spec.delta_codec_sw_us
            + (ib_comb * gpu_skew) / (spec.eff_ib_gbps * 1e3)
            if wl.num_racks > 1
            else 0.0
        )
        dispatch_us = max(t_disp_nvl, t_disp_ib)
        combine_us = max(t_comb_nvl, t_comb_ib)

    elif method == "Naive-FP4-Sym-Combine":
        # Dead End D1: Fused NVFP4 on both dispatch AND combine (SNR collapses on combine!)
        codec_active = True
        b_disp = BYTES_NVFP4_BLK16
        b_comb = BYTES_NVFP4_BLK16
        nvl_disp = B * wl.avg_local_rack_copies * elems_per_token * b_disp
        nvl_comb = B * wl.avg_local_rack_copies * elems_per_token * b_comb
        ib_disp = B * wl.avg_remote_copies_flat * elems_per_token * b_disp
        ib_comb = B * wl.avg_remote_copies_flat * elems_per_token * b_comb

        t_disp_nvl = (
            spec.alpha_nvl5_us
            + spec.delta_codec_fused_us
            + (nvl_disp * gpu_skew) / (spec.eff_nvl5_gbps * 1e3)
        )
        t_disp_ib = (
            spec.alpha_ib_us
            + spec.delta_codec_fused_us
            + (ib_disp * gpu_skew) / (spec.eff_ib_gbps * 1e3)
            if wl.num_racks > 1
            else 0.0
        )
        t_comb_nvl = (
            spec.alpha_nvl5_us
            + spec.delta_codec_fused_us
            + (nvl_comb * gpu_skew) / (spec.eff_nvl5_gbps * 1e3)
        )
        t_comb_ib = (
            spec.alpha_ib_us
            + spec.delta_codec_fused_us
            + (ib_comb * gpu_skew) / (spec.eff_ib_gbps * 1e3)
            if wl.num_racks > 1
            else 0.0
        )
        dispatch_us = max(t_disp_nvl, t_disp_ib)
        combine_us = max(t_comb_nvl, t_comb_ib)

    elif method == "Ungated-NVLS-Top2":
        # Dead End D4: Un-gated NVLS multicast across a group of G=min(gpus_per_rack, 8)
        # even when top-k is sparse (top-2), wasting (G - m_eff)/G of NVLink-5 RX bandwidth.
        multicast_active = True
        group_size = min(wl.gpus_per_rack, 8)
        m_eff = min(float(k), float(group_size))
        multicast_waste_frac = max(0.0, (group_size - m_eff) / group_size)

        codec_active = bf16_dispatch_bytes_nvl >= m_star_fused_nvl
        b_disp = BYTES_NVFP4_BLK16 if codec_active else BYTES_BF16
        b_comb = spec.bytes_hybrid_combine if codec_active else BYTES_BF16
        codec_ovh = spec.delta_codec_fused_us if codec_active else 0.0

        nvl_disp = B * group_size * elems_per_token * b_disp
        nvl_comb = B * wl.avg_local_rack_copies * elems_per_token * b_comb
        ib_disp = B * wl.avg_remote_copies_flat * elems_per_token * b_disp
        ib_comb = B * wl.avg_remote_copies_flat * elems_per_token * b_comb

        t_disp_nvl = (
            spec.alpha_nvls_us
            + codec_ovh
            + (nvl_disp * gpu_skew) / (spec.eff_nvl5_gbps * 1e3)
        )
        t_disp_ib = (
            spec.alpha_ib_us + codec_ovh + (ib_disp * gpu_skew) / (spec.eff_ib_gbps * 1e3)
            if wl.num_racks > 1
            else 0.0
        )
        t_comb_nvl = (
            spec.alpha_nvls_us + (nvl_comb * gpu_skew) / (spec.eff_nvl5_gbps * 1e3)
        )
        t_comb_ib = (
            spec.alpha_ib_us + (ib_comb * gpu_skew) / (spec.eff_ib_gbps * 1e3)
            if wl.num_racks > 1
            else 0.0
        )
        dispatch_us = max(t_disp_nvl, t_disp_ib)
        combine_us = max(t_comb_nvl, t_comb_ib)

    elif method == "Flat-NVFP4-CrossRack":
        # Dead End D3: Fused NVFP4 + hybrid combine + M* gate, but flat across NVL72 racks
        codec_active = (bf16_dispatch_bytes_nvl >= m_star_fused_nvl) or (
            wl.num_racks > 1 and bf16_dispatch_bytes_ib >= m_star_fused_ib
        )
        b_disp = BYTES_NVFP4_BLK16 if codec_active else BYTES_BF16
        b_comb = spec.bytes_hybrid_combine if codec_active else BYTES_BF16
        codec_ovh = spec.delta_codec_fused_us if codec_active else 0.0

        nvl_disp = B * wl.avg_local_rack_copies * elems_per_token * b_disp
        nvl_comb = B * wl.avg_local_rack_copies * elems_per_token * b_comb
        ib_disp = B * wl.avg_remote_copies_flat * elems_per_token * b_disp
        ib_comb = B * wl.avg_remote_copies_flat * elems_per_token * b_comb

        t_disp_nvl = (
            spec.alpha_nvl5_us
            + codec_ovh
            + (nvl_disp * gpu_skew) / (spec.eff_nvl5_gbps * 1e3)
        )
        t_disp_ib = (
            spec.alpha_ib_us
            + codec_ovh
            + (ib_disp * gpu_skew) / (spec.eff_ib_gbps * 1e3)
            if wl.num_racks > 1
            else 0.0
        )
        t_comb_nvl = (
            spec.alpha_nvls_us + (nvl_comb * gpu_skew) / (spec.eff_nvl5_gbps * 1e3)
        )
        t_comb_ib = (
            spec.alpha_ib_us + (ib_comb * gpu_skew) / (spec.eff_ib_gbps * 1e3)
            if wl.num_racks > 1
            else 0.0
        )
        dispatch_us = max(t_disp_nvl, t_disp_ib)
        combine_us = max(t_comb_nvl, t_comb_ib)

    elif method == "NVL72-FusedHad-A2A":
        # Novel Algorithm 1:
        #   - Hardware-fused Block-32 FWHT + NVFP4 dispatch gated by M*_fused_NVL5
        #   - NVLS-SHARP FP8/BF16-outlier hybrid combine (in-network reduction inside NVL72)
        #   - Density-gated NVLS multicast: enabled ONLY when local-rack fanout >= 4
        codec_active = (bf16_dispatch_bytes_nvl >= m_star_fused_nvl) or (
            wl.num_racks > 1 and bf16_dispatch_bytes_ib >= m_star_fused_ib
        )
        b_disp = BYTES_NVFP4_BLK16 if codec_active else BYTES_BF16
        b_comb = spec.bytes_hybrid_combine if codec_active else BYTES_BF16
        codec_ovh = spec.delta_codec_fused_us if codec_active else 0.0

        multicast_active = wl.avg_local_rack_copies >= 4.0 and wl.gpus_per_rack >= 8
        nvls_comb_factor = 0.72 if wl.avg_local_rack_copies >= 2.0 else 1.0

        nvl_disp = B * wl.avg_local_rack_copies * elems_per_token * b_disp
        nvl_comb = B * wl.avg_local_rack_copies * elems_per_token * b_comb * nvls_comb_factor
        ib_disp = B * wl.avg_remote_copies_flat * elems_per_token * b_disp
        ib_comb = B * wl.avg_remote_copies_flat * elems_per_token * b_comb

        tx_factor = 0.85 if multicast_active else 1.0
        t_disp_nvl = (
            (spec.alpha_nvls_us if multicast_active else spec.alpha_nvl5_us)
            + codec_ovh
            + (nvl_disp * tx_factor * gpu_skew) / (spec.eff_nvl5_gbps * 1e3)
        )
        t_disp_ib = (
            spec.alpha_ib_us
            + codec_ovh
            + (ib_disp * gpu_skew) / (spec.eff_ib_gbps * 1e3)
            if wl.num_racks > 1
            else 0.0
        )
        t_comb_nvl = (
            spec.alpha_nvls_us + (nvl_comb * gpu_skew) / (spec.eff_nvl5_gbps * 1e3)
        )
        t_comb_ib = (
            spec.alpha_ib_us + (ib_comb * gpu_skew) / (spec.eff_ib_gbps * 1e3)
            if wl.num_racks > 1
            else 0.0
        )
        dispatch_us = max(t_disp_nvl, t_disp_ib)
        combine_us = max(t_comb_nvl, t_comb_ib)

    elif method == "RailAlign-NVL72-HierA2A":
        # Novel Algorithm 2:
        #   Composes NVL72-FusedHad-A2A with:
        #     1) Rail-aligned token deduplication on cross-rack 800G IB Dispatch
        #     2) Intra-rack NVLS-SHARP pre-combine before cross-rack 800G IB Return
        #     3) Rack-level skew smoothing on IB (rack_skew << gpu_skew)
        codec_active = (bf16_dispatch_bytes_nvl >= m_star_fused_nvl) or (
            wl.num_racks > 1 and bf16_dispatch_bytes_ib >= m_star_fused_ib
        )
        b_disp = BYTES_NVFP4_BLK16 if codec_active else BYTES_BF16
        b_comb = spec.bytes_hybrid_combine if codec_active else BYTES_BF16
        codec_ovh = spec.delta_codec_fused_us if codec_active else 0.0

        multicast_active = (
            wl.avg_local_rack_copies >= 4.0 or wl.avg_intra_rack_fanout_when_remote >= 2.0
        ) and wl.gpus_per_rack >= 8
        nvls_comb_factor = 0.72 if k >= 2 else 1.0

        ib_disp = B * wl.avg_remote_racks_unique * elems_per_token * b_disp
        ib_comb = B * wl.avg_remote_racks_unique * elems_per_token * b_comb

        nvl_disp = B * k * elems_per_token * b_disp
        nvl_comb = B * k * elems_per_token * b_comb * nvls_comb_factor

        tx_factor = 0.85 if multicast_active else 1.0
        t_nvl_disp = (
            (spec.alpha_nvls_us if multicast_active else spec.alpha_nvl5_us)
            + codec_ovh
            + (nvl_disp * tx_factor * gpu_skew) / (spec.eff_nvl5_gbps * 1e3)
        )
        t_nvl_comb = (
            spec.alpha_nvls_us + (nvl_comb * gpu_skew) / (spec.eff_nvl5_gbps * 1e3)
        )

        if wl.num_racks > 1:
            t_ib_disp = (
                spec.alpha_ib_us
                + codec_ovh
                + (ib_disp * rack_skew) / (spec.eff_ib_gbps * 1e3)
            )
            t_ib_comb = (
                spec.alpha_ib_us + (ib_comb * rack_skew) / (spec.eff_ib_gbps * 1e3)
            )
            dispatch_us = max(t_ib_disp, t_nvl_disp) + 0.15 * min(t_ib_disp, t_nvl_disp)
            combine_us = max(t_ib_comb, t_nvl_comb) + 0.15 * min(t_ib_comb, t_nvl_comb)
        else:
            dispatch_us = t_nvl_disp
            combine_us = t_nvl_comb

    else:
        raise ValueError(f"Unknown method: {method}")

    nvl_total = nvl_disp + nvl_comb
    ib_total = ib_disp + ib_comb
    return CommResult(
        method=method,
        ep=wl.ep,
        batch_tokens=B,
        top_k=k,
        nvl5_bytes_per_gpu=nvl_total,
        ib_bytes_per_gpu=ib_total,
        total_bytes_per_gpu=nvl_total + ib_total,
        dispatch_us=dispatch_us,
        combine_us=combine_us,
        total_us=dispatch_us + combine_us,
        codec_active=codec_active,
        multicast_active=multicast_active,
        multicast_waste_frac=multicast_waste_frac,
    )
