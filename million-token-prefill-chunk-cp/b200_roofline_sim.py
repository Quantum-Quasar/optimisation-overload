"""Calibrated 8x-64x NVIDIA B200 SXM Roofline & Communication Simulator for 512K-4M Chunked Prefill CP.

Models exact causal attention FLOPs, per-rank load imbalance, NVLink 5.0 intra-node
All-to-All / Ring, 400G NDR (and 800G XDR) InfiniBand inter-node Ring / All-to-All,
alpha-latency saturation for tiny chunks, Tensor Core small-tile utilization derating,
and per-GPU HBM3e KV-cache footprint (capturing Ulysses GQA-8 replication OOM).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math


@dataclass(frozen=True)
class B200ClusterSpec:
    name: str = "B200-SXM-192GB-400G-IB"
    gpus_per_node: int = 8
    bf16_peak_tflops: float = 2250.0        # B200 SXM dense BF16 peak TFLOP/s
    fa_efficiency: float = 0.70             # FlashAttention-3/4 sustained efficiency
    hbm_capacity_gb: float = 192.0          # HBM3e capacity per GPU
    hbm_weights_and_act_gb: float = 40.0    # Weights (TP/sharded) + workspace reserve
    nvlink_uni_gbps: float = 900.0          # NVLink 5.0: 1800 GB/s bidir = 900 GB/s uni
    nvlink_alpha_us: float = 1.5            # Intra-node NVLink P2P latency
    ib_uni_gbps: float = 50.0               # 400 Gbps NDR IB = 50 GB/s uni per GPU
    ib_alpha_us: float = 8.0                # Inter-node IB P2P / collective latency

    @property
    def eff_flops(self) -> float:
        return self.bf16_peak_tflops * self.fa_efficiency * 1e12  # FLOP/s


@dataclass(frozen=True)
class ModelSpec:
    name: str = "Llama3-70B-GQA8-BF16"
    num_layers: int = 80
    h_q: int = 64
    h_kv: int = 8
    head_dim: int = 128
    dtype_bytes: int = 2  # BF16

    @property
    def kv_bytes_per_tok_layer(self) -> int:
        # K and V tensors per token per layer
        return 2 * self.h_kv * self.head_dim * self.dtype_bytes  # 4096 B

    @property
    def qo_bytes_per_tok_layer(self) -> int:
        # Q + O (BF16) + online-softmax (m, l) in FP32 (8 B per head)
        return 2 * self.h_q * self.head_dim * self.dtype_bytes + 2 * self.h_q * 4  # 33280 B

    @property
    def attn_flops_per_pair(self) -> int:
        # 2 * H_q * d for QK^T + 2 * H_q * d for PV = 4 * H_q * d
        return 4 * self.h_q * self.head_dim  # 32768 FLOPs per (q, k) pair per layer


@dataclass
class SimMetrics:
    method: str
    seq_len: int
    prefix_hit_rate: float
    cp: int
    chunk_size: int
    ttft_s: float
    ideal_ttft_s: float
    imbalance_factor: float
    exposed_comm_pct: float
    alpha_latency_s: float
    effective_mfu_pct: float
    kv_hbm_gb_per_gpu: float
    oom: bool
    ring_mode: str = "pass_kv"


def _tile_utilization(q_loc: float) -> float:
    """B200 WGMMA/tcgen05 FlashAttention utilization derating for tiny Q tiles (<128 tokens)."""
    if q_loc >= 128.0:
        return 1.0
    if q_loc <= 0.0:
        return 0.01
    # Smooth roofline derating: 64->0.82, 32->0.60, 16->0.38, 8->0.22
    return max(0.15, min(1.0, (q_loc / 128.0) ** 0.65))


def exact_causal_work_contiguous(prefix_m: int, chunk_size: int, cp: int) -> List[int]:
    """Exact (q, k) causal token-pair counts per rank under contiguous splitting."""
    b = chunk_size // cp
    works = []
    for r in range(cp):
        # sum_{i = r*b}^{(r+1)*b - 1} (prefix_m + i + 1)
        w = b * prefix_m + r * b * b + b * (b + 1) // 2
        works.append(w)
    return works


def exact_causal_work_prefix_zigzag(prefix_m: int, chunk_size: int, cp: int) -> List[int]:
    """Exact (q, k) causal token-pair counts per rank under PrefixAware-ZigZag-ChunkCP."""
    mb = chunk_size // (2 * cp)
    works = []
    for r in range(cp):
        w1 = mb * prefix_m + r * mb * mb + mb * (mb + 1) // 2
        w2 = mb * prefix_m + (2 * cp - 1 - r) * mb * mb + mb * (mb + 1) // 2
        works.append(w1 + w2)
    return works


def exact_causal_work_static_global_zigzag(seq_len: int, prefix_len: int, cp: int) -> List[int]:
    """Exact (q, k) causal token-pair counts per rank under Static Global Zig-Zag with prefix skip."""
    blk = seq_len // (2 * cp)
    works = []
    for r in range(cp):
        total = 0
        for b_idx in (r, 2 * cp - 1 - r):
            start = b_idx * blk
            end = (b_idx + 1) * blk
            if end <= prefix_len:
                continue
            eff_start = max(start, prefix_len)
            count = end - eff_start
            # sum_{t = eff_start}^{end - 1} (t + 1)
            total += count * (eff_start + end + 1) // 2
        works.append(total)
    return works


def analytical_overlap_thresholds(hw: B200ClusterSpec, model: ModelSpec) -> Dict[str, float]:
    """Closed-form bandwidth-limited overlap thresholds (tokens per rank per chunk)."""
    # Pass-KV: q_loc >= b_kv * F_eff / (4 * H_q * d * B_link)
    q_star_ib = (model.kv_bytes_per_tok_layer * hw.eff_flops) / (
        model.attn_flops_per_pair * hw.ib_uni_gbps * 1e9
    )
    q_star_nvl = (model.kv_bytes_per_tok_layer * hw.eff_flops) / (
        model.attn_flops_per_pair * hw.nvlink_uni_gbps * 1e9
    )
    # Pass-Q: K_loc >= b_qo * F_eff / (4 * H_q * d * B_link)
    k_star_pass_q_ib = (model.qo_bytes_per_tok_layer * hw.eff_flops) / (
        model.attn_flops_per_pair * hw.ib_uni_gbps * 1e9
    )
    pass_q_crossover_ratio = model.qo_bytes_per_tok_layer / model.kv_bytes_per_tok_layer
    return {
        "q_star_ib_pass_kv": q_star_ib,
        "q_star_nvl_pass_kv": q_star_nvl,
        "k_star_ib_pass_q": k_star_pass_q_ib,
        "pass_q_crossover_p_over_c": pass_q_crossover_ratio,
    }


def simulate_method(
    method: str,
    seq_len: int,
    prefix_hit_rate: float,
    cp: int,
    chunk_size: int,
    hw: B200ClusterSpec = B200ClusterSpec(),
    model: ModelSpec = ModelSpec(),
) -> SimMetrics:
    """Simulate attention prefill TTFT, load imbalance, exposed comm, and HBM footprint."""
    prefix_len = int(round(seq_len * prefix_hit_rate))
    uncached_len = seq_len - prefix_len
    assert uncached_len > 0

    # Ideal total causal token-pairs for uncached suffix [P, L)
    # sum_{t=P}^{L-1} (t + 1) = U * (P + L + 1) / 2
    total_pairs = uncached_len * (prefix_len + seq_len + 1) // 2
    total_flops = total_pairs * model.attn_flops_per_pair * model.num_layers
    ideal_ttft_s = total_flops / (cp * hw.eff_flops)

    # Default KV HBM footprint per GPU (1x replication)
    base_kv_hbm_gb = (seq_len * model.kv_bytes_per_tok_layer * model.num_layers) / (cp * 1e9)
    avail_kv_hbm_gb = hw.hbm_capacity_gb - hw.hbm_weights_and_act_gb

    # Link parameters for 1D ring across CP GPUs
    is_multi_node = cp > hw.gpus_per_node
    ring_bw = (hw.ib_uni_gbps if is_multi_node else hw.nvlink_uni_gbps) * 1e9
    ring_alpha_s = (hw.ib_alpha_us if is_multi_node else hw.nvlink_alpha_us) * 1e-6

    # Handle Pure Ulysses separately (Dead End 4)
    if method == "Pure-Ulysses-GQA8":
        kv_rep = max(1, math.ceil(cp / model.h_kv))
        kv_hbm_gb = base_kv_hbm_gb * kv_rep
        oom = kv_hbm_gb > avail_kv_hbm_gb

        # Ulysses has exact 1.0x causal balance when paired with intra-chunk Zig-Zag,
        # or 1.0x head-parallel balance (every rank processes all sequence positions for its heads).
        # Blocking All-to-All before and after attention for each chunk:
        num_chunks = max(1, math.ceil(uncached_len / chunk_size))
        eff_c = uncached_len / num_chunks
        # Fraction of All-to-All traffic crossing inter-node IB
        inter_frac = max(0.0, (cp - hw.gpus_per_node) / cp)
        # Bytes per rank sent in forward All-to-All (Q + K + V) + backward/output All-to-All (O)
        # With KV replication kv_rep, K and V volume scales by kv_rep
        # Also cached KV must be present on all kv_rep replicas (or All-to-All'd).
        q_bytes = (eff_c / cp) * model.h_q * model.head_dim * model.dtype_bytes
        kv_bytes_chunk = (eff_c / cp) * model.kv_bytes_per_tok_layer * kv_rep
        o_bytes = q_bytes
        # Blocking All-to-All per chunk per layer:
        # Intra-node portion over NVLink, inter-node portion over IB (bottleneck is max of both)
        vol_a2a_per_chunk = (q_bytes + kv_bytes_chunk + o_bytes) * ((cp - 1) / cp)
        t_nvl = (vol_a2a_per_chunk * (1.0 - inter_frac)) / (hw.nvlink_uni_gbps * 1e9) + 2.0 * hw.nvlink_alpha_us * 1e-6
        t_ib = (
            (vol_a2a_per_chunk * inter_frac) / (hw.ib_uni_gbps * 1e9) + 2.0 * hw.ib_alpha_us * 1e-6
            if is_multi_node else 0.0
        )
        # Plus one-time cached-prefix KV broadcast/replication cost if kv_rep > 1
        prefix_rep_comm_s = 0.0
        if kv_rep > 1 and prefix_len > 0:
            prefix_kv_bytes_per_gpu = (prefix_len / cp) * model.kv_bytes_per_tok_layer * (kv_rep - 1)
            prefix_rep_comm_s = (
                model.num_layers * (prefix_kv_bytes_per_gpu / (hw.ib_uni_gbps * 1e9) + hw.ib_alpha_us * 1e-6)
            )

        # Compute time (head-parallel: each rank computes H_q/CP heads over full chunk)
        tile_util = _tile_utilization(eff_c)
        comp_s = ideal_ttft_s / tile_util
        comm_a2a_s = model.num_layers * num_chunks * max(t_nvl, t_ib) + prefix_rep_comm_s
        alpha_s = model.num_layers * num_chunks * (2.0 * (hw.ib_alpha_us if is_multi_node else hw.nvlink_alpha_us) * 1e-6)
        ttft_s = comp_s + comm_a2a_s  # Ulysses All-to-All is strictly blocking!
        exposed_pct = 100.0 * comm_a2a_s / ttft_s
        mfu = hw.fa_efficiency * 100.0 * (ideal_ttft_s / ttft_s)
        return SimMetrics(
            method=method, seq_len=seq_len, prefix_hit_rate=prefix_hit_rate, cp=cp,
            chunk_size=chunk_size, ttft_s=ttft_s, ideal_ttft_s=ideal_ttft_s,
            imbalance_factor=1.0, exposed_comm_pct=exposed_pct, alpha_latency_s=alpha_s,
            effective_mfu_pct=mfu, kv_hbm_gb_per_gpu=kv_hbm_gb, oom=oom, ring_mode="all_to_all",
        )

    # Handle Static Global Zig-Zag (Dead End 2)
    if method == "Static-Global-ZigZag":
        works = exact_causal_work_static_global_zigzag(seq_len, prefix_len, cp)
        max_w = max(works)
        mean_w = sum(works) / cp
        imb = max_w / mean_w if mean_w > 0 else 1.0

        # Evaluated across chunks of size chunk_size over the uncached suffix
        num_chunks = max(1, math.ceil(uncached_len / chunk_size))
        eff_c = uncached_len / num_chunks
        # In Static Global Zig-Zag, each rank holds L/CP KV tokens, active ranks process their
        # uncached queries in chunks; max rank does imb * average work.
        total_step_s = 0.0
        total_exposed_s = 0.0
        total_alpha_s = 0.0
        for m in range(num_chunks):
            p_m = prefix_len + m * eff_c
            # Max rank's compute in chunk m scaled by imbalance factor
            chunk_pairs_mean = (eff_c * (p_m + (eff_c + 1.0) / 2.0)) / cp
            chunk_pairs_max = chunk_pairs_mean * imb
            q_loc_max = (eff_c / cp) * imb
            util = _tile_utilization(q_loc_max)
            t_comp_step = (chunk_pairs_max / cp) * model.attn_flops_per_pair / (hw.eff_flops * util)
            kv_per_hop = (p_m + eff_c) / cp
            t_comm_step = ring_alpha_s + (kv_per_hop * model.kv_bytes_per_tok_layer) / ring_bw
            # Step 0 is local (no comm), CP-1 steps overlap compute & comm
            step_time = t_comp_step + (cp - 1) * max(t_comp_step, t_comm_step)
            exposed = (cp - 1) * max(0.0, t_comm_step - t_comp_step)
            total_step_s += step_time * model.num_layers
            total_exposed_s += exposed * model.num_layers
            total_alpha_s += (cp - 1) * ring_alpha_s * model.num_layers

        mfu = hw.fa_efficiency * 100.0 * (ideal_ttft_s / total_step_s)
        return SimMetrics(
            method=method, seq_len=seq_len, prefix_hit_rate=prefix_hit_rate, cp=cp,
            chunk_size=chunk_size, ttft_s=total_step_s, ideal_ttft_s=ideal_ttft_s,
            imbalance_factor=imb, exposed_comm_pct=100.0 * total_exposed_s / total_step_s,
            alpha_latency_s=total_alpha_s, effective_mfu_pct=mfu,
            kv_hbm_gb_per_gpu=base_kv_hbm_gb, oom=(base_kv_hbm_gb > avail_kv_hbm_gb),
            ring_mode="pass_kv",
        )

    # Handle 1D Ring methods: Contiguous-ChunkCP (Dead End 1) and PrefixAware-ZigZag-ChunkCP (Novel 1)
    if method in ("Contiguous-ChunkCP", "PrefixAware-ZigZag-ChunkCP"):
        num_chunks = max(1, uncached_len // chunk_size)
        eff_c = uncached_len // num_chunks
        total_work_per_rank = [0] * cp
        total_step_s = 0.0
        total_exposed_s = 0.0
        total_alpha_s = 0.0

        for m in range(num_chunks):
            p_m = prefix_len + m * eff_c
            if method == "Contiguous-ChunkCP":
                w_ranks = exact_causal_work_contiguous(p_m, eff_c, cp)
            else:
                w_ranks = exact_causal_work_prefix_zigzag(p_m, eff_c, cp)
            for r in range(cp):
                total_work_per_rank[r] += w_ranks[r]

            max_w = max(w_ranks)
            q_loc = eff_c / cp
            util = _tile_utilization(q_loc)
            # In a synchronous ring of CP steps, barrier time is bounded by slowest rank per step
            t_comp_step = (max_w / cp) * model.attn_flops_per_pair / (hw.eff_flops * util)
            kv_per_hop = (p_m + eff_c) / cp
            t_comm_step = ring_alpha_s + (kv_per_hop * model.kv_bytes_per_tok_layer) / ring_bw

            step_time = t_comp_step + (cp - 1) * max(t_comp_step, t_comm_step)
            exposed = (cp - 1) * max(0.0, t_comm_step - t_comp_step)
            total_step_s += step_time * model.num_layers
            total_exposed_s += exposed * model.num_layers
            total_alpha_s += (cp - 1) * ring_alpha_s * model.num_layers

        imb = max(total_work_per_rank) / (sum(total_work_per_rank) / cp)
        mfu = hw.fa_efficiency * 100.0 * (ideal_ttft_s / total_step_s)
        return SimMetrics(
            method=method, seq_len=seq_len, prefix_hit_rate=prefix_hit_rate, cp=cp,
            chunk_size=eff_c, ttft_s=total_step_s, ideal_ttft_s=ideal_ttft_s,
            imbalance_factor=imb, exposed_comm_pct=100.0 * total_exposed_s / total_step_s,
            alpha_latency_s=total_alpha_s, effective_mfu_pct=mfu,
            kv_hbm_gb_per_gpu=base_kv_hbm_gb, oom=(base_kv_hbm_gb > avail_kv_hbm_gb),
            ring_mode="pass_kv",
        )

    # Handle Novel Method 2: Hier2D-PrefixZigZag-ChunkCP (Ulysses-Intra x Prefix-Aware Zig-Zag Ring-Inter)
    if method in ("Hier2D-PrefixZigZag-PassKV", "Hier2D-PrefixZigZag-ChunkCP"):
        cp_u = min(hw.gpus_per_node, model.h_kv, cp)
        cp_r = cp // cp_u
        assert cp_u * cp_r == cp
        num_chunks = max(1, uncached_len // chunk_size)
        eff_c = uncached_len // num_chunks

        total_work_per_node = [0] * cp_r
        total_step_s = 0.0
        total_exposed_s = 0.0
        total_alpha_s = 0.0
        pass_q_chunks = 0

        # Intra-node NVLink All-to-All bytes per GPU for chunk eff_c:
        # Each GPU holds eff_c / CP tokens before A2A, exchanges (U-1)/U of Q, K, V, O over NVLink 5.0
        q_bytes_gpu = (eff_c / cp) * model.h_q * model.head_dim * model.dtype_bytes
        kv_bytes_gpu = (eff_c / cp) * model.kv_bytes_per_tok_layer
        a2a_vol_nvl = (2.0 * q_bytes_gpu + kv_bytes_gpu) * ((cp_u - 1) / cp_u)
        t_a2a_nvl_chunk = (
            a2a_vol_nvl / (hw.nvlink_uni_gbps * 1e9) + 2.0 * hw.nvlink_alpha_us * 1e-6
            if cp_u > 1 else 0.0
        )

        # Per-GPU inter-node ring payload sizes (1/U of heads!)
        kv_bytes_per_tok_gpu = model.kv_bytes_per_tok_layer / cp_u
        qo_bytes_per_tok_gpu = model.qo_bytes_per_tok_layer / cp_u
        flops_per_pair_gpu = model.attn_flops_per_pair / cp_u

        for m in range(num_chunks):
            p_m = prefix_len + m * eff_c
            w_nodes = exact_causal_work_prefix_zigzag(p_m, eff_c, cp_r)
            for r_n in range(cp_r):
                total_work_per_node[r_n] += w_nodes[r_n]

            max_w = max(w_nodes)  # Exact 1.0x balance across R nodes
            q_loc_2d = eff_c / cp_r  # U=8x larger than 1D ring!
            util = _tile_utilization(q_loc_2d)

            t_comp_step = (max_w / cp_r) * flops_per_pair_gpu / (hw.eff_flops * util)

            if cp_r == 1:
                t_comm_step = 0.0
                alpha_step = 0.0
            else:
                # Choose adaptive Pass-Q vs Pass-KV
                kv_hop_bytes = ((p_m + eff_c) / cp_r) * kv_bytes_per_tok_gpu
                qo_hop_bytes = (eff_c / cp_r) * qo_bytes_per_tok_gpu
                if method == "Hier2D-PrefixZigZag-ChunkCP" and qo_hop_bytes < kv_hop_bytes:
                    hop_bytes = qo_hop_bytes
                    pass_q_chunks += 1
                else:
                    hop_bytes = kv_hop_bytes
                alpha_step = hw.ib_alpha_us * 1e-6
                t_comm_step = alpha_step + hop_bytes / (hw.ib_uni_gbps * 1e9)

            ring_time = t_comp_step + (cp_r - 1) * max(t_comp_step, t_comm_step)
            exposed = (cp_r - 1) * max(0.0, t_comm_step - t_comp_step) + t_a2a_nvl_chunk
            total_step_s += (ring_time + t_a2a_nvl_chunk) * model.num_layers
            total_exposed_s += exposed * model.num_layers
            total_alpha_s += ((cp_r - 1) * alpha_step + (2.0 * hw.nvlink_alpha_us * 1e-6 if cp_u > 1 else 0.0)) * model.num_layers

        imb = max(total_work_per_node) / (sum(total_work_per_node) / cp_r)
        mfu = hw.fa_efficiency * 100.0 * (ideal_ttft_s / total_step_s)
        mode_tag = (
            "adaptive(pass_q)" if pass_q_chunks == num_chunks
            else ("adaptive(hybrid)" if pass_q_chunks > 0 else "pass_kv")
        )
        return SimMetrics(
            method=method, seq_len=seq_len, prefix_hit_rate=prefix_hit_rate, cp=cp,
            chunk_size=eff_c, ttft_s=total_step_s, ideal_ttft_s=ideal_ttft_s,
            imbalance_factor=imb, exposed_comm_pct=100.0 * total_exposed_s / total_step_s,
            alpha_latency_s=total_alpha_s, effective_mfu_pct=mfu,
            kv_hbm_gb_per_gpu=base_kv_hbm_gb, oom=(base_kv_hbm_gb > avail_kv_hbm_gb),
            ring_mode=mode_tag,
        )

    raise ValueError(f"Unknown method: {method}")
