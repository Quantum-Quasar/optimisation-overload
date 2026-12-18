"""Network-topology analytical & discrete-event collective performance model.

Models modern GPU clusters (8x H100/B200 NVLink intra-node + 400G NDR InfiniBand inter-node
with SHARP in-network reduction and NVSHMEM zero-copy) across:
  - P in {8, 32, 64, 256} ranks
  - M in {64 KB, 1 MB, 32 MB, 256 MB} BF16 message sizes
"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ClusterConfig:
    """Hardware parameters for an 8-GPU/node NVLink + NDR InfiniBand cluster."""
    gpus_per_node: int = 8
    # Intra-node NVLink-4 unidirectional BW per GPU (GB/s) and latency (us)
    bw_nvlink_gbps: float = 450.0
    alpha_nvlink_us: float = 1.5
    # Inter-node NDR InfiniBand unidirectional BW per GPU (GB/s = 400 Gbps) and latency (us)
    bw_ib_gbps: float = 50.0
    alpha_ib_us: float = 4.0
    # SHARP in-network reduction effective BW (GB/s) and switch-tree latency (us)
    bw_sharp_gbps: float = 48.0
    alpha_sharp_us: float = 6.0
    # NVSHMEM zero-copy kernel-initiated launch savings (us per collective)
    nvshmem_launch_save_us: float = 2.5
    # Fused quant/dequant + block WHT kernel overhead: fixed launch/sync (us) + HBM streaming BW (GB/s)
    quant_fixed_us: float = 12.0
    quant_hbm_bw_gbps: float = 2400.0
    # Hop-by-hop ring re-quantization kernel launch per hop (us)
    hop_quant_fixed_us: float = 4.5


DEFAULT_CLUSTER = ClusterConfig()


def _bytes_to_us(n_bytes: float, bw_gbps: float) -> float:
    """Transfer time in microseconds for n_bytes over bw_gbps (1 GB/s = 1e9 B/s = 1e3 B/us)."""
    return n_bytes / (bw_gbps * 1e3)


def quant_overhead_us(
    msg_bytes_bf16: float,
    cfg: ClusterConfig = DEFAULT_CLUSTER,
    include_hadamard: bool = True,
) -> float:
    """Fused quantize + dequantize (+ optional block WHT/IWHT) kernel time in microseconds."""
    fixed = cfg.quant_fixed_us if include_hadamard else cfg.quant_fixed_us * 0.75
    # Read BF16 + write quantized + read quantized + write BF16/FP32 (~2.5x BF16 bytes traffic)
    stream = _bytes_to_us(2.5 * msg_bytes_bf16, cfg.quant_hbm_bw_gbps)
    return fixed + stream


def ring_allreduce_time_us(
    p: int,
    msg_bytes_bf16: float,
    bits_per_elem: float = 16.0,
    hop_requant: bool = False,
    cfg: ClusterConfig = DEFAULT_CLUSTER,
) -> dict[str, float]:
    """Flat Ring AllReduce across P ranks (bottlenecked by IB if P > gpus_per_node)."""
    n_nodes = max(1, p // cfg.gpus_per_node)
    if n_nodes == 1:
        bw = cfg.bw_nvlink_gbps
        alpha = cfg.alpha_nvlink_us
    else:
        bw = cfg.bw_ib_gbps
        alpha = cfg.alpha_ib_us

    wire_bytes = msg_bytes_bf16 * (bits_per_elem / 16.0)
    vol_factor = 2.0 * (p - 1) / float(p)
    latency_us = 2.0 * (p - 1) * alpha
    bw_us = _bytes_to_us(vol_factor * wire_bytes, bw)

    q_us = 0.0
    if hop_requant:
        # P-1 hops in ReduceScatter each require dequant + add + requant
        q_us = (p - 1) * (cfg.hop_quant_fixed_us + _bytes_to_us(2.0 * msg_bytes_bf16 / p, cfg.quant_hbm_bw_gbps))
    elif bits_per_elem < 16.0:
        q_us = quant_overhead_us(msg_bytes_bf16, cfg, include_hadamard=False)

    ib_volume_per_rank_bytes = vol_factor * wire_bytes if n_nodes > 1 else 0.0
    return {
        "total_us": latency_us + bw_us + q_us,
        "latency_us": latency_us,
        "bw_us": bw_us,
        "quant_us": q_us,
        "ib_bytes_per_rank": ib_volume_per_rank_bytes,
        "volume_factor": vol_factor,
    }


def rhd_allreduce_time_us(
    p: int,
    msg_bytes_bf16: float,
    bits_per_elem: float = 16.0,
    cfg: ClusterConfig = DEFAULT_CLUSTER,
) -> dict[str, float]:
    """Recursive Halving-Doubling AllReduce (2 log2(P) latency steps, 2(P-1)/P volume)."""
    n_nodes = max(1, p // cfg.gpus_per_node)
    bw = cfg.bw_nvlink_gbps if n_nodes == 1 else cfg.bw_ib_gbps
    alpha = cfg.alpha_nvlink_us if n_nodes == 1 else cfg.alpha_ib_us

    wire_bytes = msg_bytes_bf16 * (bits_per_elem / 16.0)
    vol_factor = 2.0 * (p - 1) / float(p)
    steps = 2.0 * math.log2(p)
    latency_us = steps * alpha
    bw_us = _bytes_to_us(vol_factor * wire_bytes, bw)
    q_us = quant_overhead_us(msg_bytes_bf16, cfg, include_hadamard=False) if bits_per_elem < 16.0 else 0.0
    ib_bytes = vol_factor * wire_bytes if n_nodes > 1 else 0.0
    return {
        "total_us": latency_us + bw_us + q_us,
        "latency_us": latency_us,
        "bw_us": bw_us,
        "quant_us": q_us,
        "ib_bytes_per_rank": ib_bytes,
        "volume_factor": vol_factor,
    }


def hierarchical_2d_allreduce_time_us(
    p: int,
    msg_bytes_bf16: float,
    inter_bits: float = 16.0,
    use_hadamard: bool = False,
    use_sharp: bool = False,
    use_nvshmem: bool = False,
    cfg: ClusterConfig = DEFAULT_CLUSTER,
) -> dict[str, float]:
    """Hierarchical 2D NVLink + IB AllReduce (covers Hier-2D-BF16, HR-EF-AllReduce, SHARP+NVSHMEM).

    Phase 1: Intra-node NVLink ReduceScatter across G GPUs (exact FP32/BF16, M/G shard per GPU).
    Phase 2: Inter-node IB AllReduce on M/G shard across N = P/G nodes (Ring/RHD or SHARP).
    Phase 3: Intra-node NVLink AllGather across G GPUs.
    """
    g = min(p, cfg.gpus_per_node)
    n_nodes = max(1, p // g)

    # Phase 1 & 3: Intra-node NVLink RS + AG
    nv_vol_factor = 2.0 * (g - 1) / float(g)
    nv_lat_us = 2.0 * math.log2(g) * cfg.alpha_nvlink_us if g > 1 else 0.0
    nv_bw_us = _bytes_to_us(nv_vol_factor * msg_bytes_bf16, cfg.bw_nvlink_gbps)

    # Phase 2: Inter-node IB AllReduce on shard size M / g
    # Note: each of the g GPUs owns a 1/g shard and uses its dedicated IB NIC in parallel,
    # so per-NIC payload is M / g.
    shard_bf16 = msg_bytes_bf16 / float(g)
    shard_wire = shard_bf16 * (inter_bits / 16.0)

    if n_nodes == 1:
        ib_lat_us = 0.0
        ib_bw_us = 0.0
        ib_bytes_per_rank = 0.0
        vol_factor = nv_vol_factor
    elif use_sharp:
        # SHARP in-network reduction: 1x wire volume (send once to switch tree, receive once)
        # Per-NIC volume = 1.0 * shard_wire (effective ratio vs Ring's 2(N-1)/N)
        vol_factor = 1.0
        ib_lat_us = cfg.alpha_sharp_us + 0.5 * math.log2(n_nodes)
        ib_bw_us = _bytes_to_us(1.0 * shard_wire, cfg.bw_sharp_gbps)
        ib_bytes_per_rank = 1.0 * shard_wire
    else:
        # Inter-node RHD for latency efficiency + optimal bandwidth 2(N-1)/N
        vol_factor = 2.0 * (n_nodes - 1) / float(n_nodes)
        ib_lat_us = 2.0 * math.log2(n_nodes) * cfg.alpha_ib_us
        ib_bw_us = _bytes_to_us(vol_factor * shard_wire, cfg.bw_ib_gbps)
        ib_bytes_per_rank = vol_factor * shard_wire

    # Quantization overhead applies only to the 1/g shard (when inter_bits < 16 and n_nodes > 1)
    q_us = 0.0
    if inter_bits < 16.0 and n_nodes > 1:
        q_us = quant_overhead_us(shard_bf16, cfg, include_hadamard=use_hadamard)

    nvshmem_save = cfg.nvshmem_launch_save_us if use_nvshmem else 0.0
    total_lat = max(0.5, nv_lat_us + ib_lat_us - nvshmem_save)
    total_bw = nv_bw_us + ib_bw_us

    return {
        "total_us": total_lat + total_bw + q_us,
        "latency_us": total_lat,
        "bw_us": total_bw,
        "quant_us": q_us,
        "ib_bytes_per_rank": ib_bytes_per_rank,
        "volume_factor": vol_factor,
    }


def theoretical_crossover_bytes(
    p: int,
    inter_bits: float = 4.25,
    use_hadamard: bool = True,
    cfg: ClusterConfig = DEFAULT_CLUSTER,
) -> float:
    """Exact closed-form crossover message size M* (BF16 bytes) where HR-EF-AllReduce breaks even
    with Hierarchical-2D BF16 AllReduce.

    At M < M*, quant/dequant + Hadamard kernel overhead exceeds IB wire-time savings (net slowdown).
    """
    g = min(p, cfg.gpus_per_node)
    n_nodes = max(1, p // g)
    if n_nodes <= 1:
        return float("inf")

    vol_factor = 2.0 * (n_nodes - 1) / float(n_nodes)
    # Wire time saved per BF16 byte of total message M:
    # delta_b_wire = (vol_factor / g) * (1 - inter_bits/16) / (bw_ib_gbps * 1e3)  [us / byte]
    delta_b_wire = (vol_factor / float(g)) * (1.0 - inter_bits / 16.0) / (cfg.bw_ib_gbps * 1e3)
    # Quant HBM streaming cost per BF16 byte of total message M:
    # b_quant_stream = (2.5 / g) / (quant_hbm_bw_gbps * 1e3)
    b_quant_stream = (2.5 / float(g)) / (cfg.quant_hbm_bw_gbps * 1e3)
    net_b_saving = delta_b_wire - b_quant_stream
    if net_b_saving <= 0.0:
        return float("inf")
    fixed_us = cfg.quant_fixed_us if use_hadamard else cfg.quant_fixed_us * 0.75
    return fixed_us / net_b_saving


def all_to_all_time_us(
    p: int,
    msg_bytes_bf16: float,
    dispatch_bits: float,
    combine_bits: float,
    use_hadamard_dispatch: bool = True,
    cfg: ClusterConfig = DEFAULT_CLUSTER,
) -> dict[str, float]:
    """MoE All-to-All (Dispatch + Combine) time and IB volume across P ranks."""
    g = min(p, cfg.gpus_per_node)
    n_nodes = max(1, p // g)
    inter_frac = (p - g) / float(p) if n_nodes > 1 else 0.0
    intra_frac = (g - 1) / float(p)

    def _phase(bits: float, use_had: bool) -> tuple[float, float]:
        wire = msg_bytes_bf16 * (bits / 16.0)
        ib_b = inter_frac * wire
        nv_b = intra_frac * wire
        t_ib = (cfg.alpha_ib_us * min(n_nodes - 1, 8) + _bytes_to_us(ib_b, cfg.bw_ib_gbps)) if n_nodes > 1 else 0.0
        t_nv = cfg.alpha_nvlink_us + _bytes_to_us(nv_b, cfg.bw_nvlink_gbps)
        t_q = quant_overhead_us(msg_bytes_bf16, cfg, include_hadamard=use_had) if bits < 16.0 else 0.0
        return max(t_ib, t_nv) + t_q, ib_b

    t_disp, ib_disp = _phase(dispatch_bits, use_hadamard_dispatch)
    t_comb, ib_comb = _phase(combine_bits, False)
    return {
        "total_us": t_disp + t_comb,
        "dispatch_us": t_disp,
        "combine_us": t_comb,
        "ib_bytes_per_rank": ib_disp + ib_comb,
        "total_bits_per_elem": dispatch_bits + combine_bits,
    }
