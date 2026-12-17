"""
DeepEP NVLink + RDMA All-to-All Overlap Roofline & Micro-Batch Simulator.

Models intra-node NVLink (900 GB/s bidirectional = 450 GB/s unidirectional/GPU)
vs. inter-node InfiniBand/RoCE (400 Gbps = 50 GB/s unidirectional/GPU) dispatch
and combine latency for MoE Expert Parallelism (EP in {8, 16, 32, 64}).

Compares:
  (1) Blocking All-to-All (serialized Attn -> Dispatch -> MoE-FFN -> Combine)
  (2) Two-Microbatch Ping-Pong Overlap (DeepEP / DualPipe style)
  (3) FP8 Dispatch + BF16 Combine Quantization (with precision verification)

Quantifies straggler tail amplification (max_g L_g / mean_g L_g) across EP sizes
and its exact impact on step latency, exposed communication, and MFU.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass(frozen=True)
class HardwareSpec:
    """H100 SXM5 + 400G NDR InfiniBand cluster specification."""
    gpus_per_node: int = 8
    # Intra-node NVLink 4.0: 900 GB/s bidirectional = 450 GB/s unidirectional per GPU
    nvlink_bidir_gbs: float = 900.0
    nvlink_eff: float = 0.80  # Effective achievable NVLink efficiency (~360 GB/s uni)
    # Inter-node IB NDR / RoCEv2: 400 Gbps = 50 GB/s unidirectional per GPU
    rdma_gbps: float = 400.0
    rdma_eff: float = 0.85  # Effective achievable RDMA efficiency (~42.5 GB/s uni)
    # Fixed kernel/wire latencies (milliseconds)
    nvlink_lat_ms: float = 0.005   # 5 us
    rdma_lat_ms: float = 0.015     # 15 us
    # Compute: H100 SXM5 peak dense/MoE TFLOP/s
    bf16_peak_tflops: float = 989.0
    fp8_peak_tflops: float = 1979.0
    # Effective GEMM utilization for balanced grouped GEMM / Attention
    gemm_eff: float = 0.60
    # SM reservation for DeepEP background comm kernels in ping-pong overlap
    # (DeepSeek-V3 reserves 20/132 SMs = 15.15% for communication; compute SMs = 112/132)
    total_sms: int = 132
    comm_sms_overlap: int = 20

    @property
    def nvlink_uni_gbs(self) -> float:
        return (self.nvlink_bidir_gbs / 2.0) * self.nvlink_eff

    @property
    def rdma_uni_gbs(self) -> float:
        return (self.rdma_gbps / 8.0) * self.rdma_eff

    @property
    def overlap_compute_slowdown(self) -> float:
        """Compute stretch factor when `comm_sms_overlap` SMs are dedicated to DeepEP."""
        return float(self.total_sms) / float(self.total_sms - self.comm_sms_overlap)


@dataclass(frozen=True)
class MoELayerSpec:
    """DeepSeek-V3-scale fine-grained MoE transformer layer specification."""
    d_model: int = 7168
    d_ff_expert: int = 2048  # Fine-grained SwiGLU expert intermediate dim
    top_k: int = 8
    num_shared_experts: int = 1
    # Per-GPU microbatch tokens (for 1 full layer step; ping-pong splits into 2x T/2)
    tokens_per_gpu: int = 4096
    seq_len: int = 4096
    # Attention FLOPs per token (MLA / GQA + projections, ~32% of total layer FLOPs)
    attn_flops_per_token_mult: float = 1.0
    # Backward pass multiplier (2x forward compute, 2x forward comms -> 3x total for train)
    include_backward: bool = False  # Forward-pass layer latency by default

    def ffn_flops_per_token_slot(self) -> float:
        # SwiGLU expert: 3 matmuls (gate, up, down) * 2 FLOPs/MAC * d_model * d_ff_expert
        return 6.0 * self.d_model * self.d_ff_expert

    def shared_ffn_flops_per_gpu(self) -> float:
        return self.num_shared_experts * self.tokens_per_gpu * self.ffn_flops_per_token_slot()

    def routed_ffn_flops_per_gpu_balanced(self) -> float:
        return self.tokens_per_gpu * self.top_k * self.ffn_flops_per_token_slot()

    def attn_flops_per_gpu(self) -> float:
        # QKV + O projections + MLA/attention core (~8 * d^2 + 4 * seq * d_head_eff)
        proj = 8.0 * self.d_model * self.d_model
        core = 2.0 * self.seq_len * (self.d_model * 0.25)  # MLA compressed KV
        return self.attn_flops_per_token_mult * self.tokens_per_gpu * (proj + core)

    def total_layer_flops_per_gpu(self) -> float:
        base = (
            self.attn_flops_per_gpu()
            + self.shared_ffn_flops_per_gpu()
            + self.routed_ffn_flops_per_gpu_balanced()
        )
        return base * (3.0 if self.include_backward else 1.0)


def expected_remote_nodes_unconstrained(ep_size: int, top_k: int, gpus_per_node: int = 8) -> float:
    """
    Exact expected number of *remote* nodes a token must send to over RDMA
    under uniform unconstrained top-k routing across N = ep_size / gpus_per_node nodes.
    Occupancy formula: E[distinct remote nodes] = (N - 1) * (1 - ((N - 1) / N)^k).
    """
    N = max(1, ep_size // gpus_per_node)
    if N == 1:
        return 0.0
    return float((N - 1) * (1.0 - ((N - 1.0) / N) ** top_k))


def expected_remote_nodes_limited(
    ep_size: int, top_k: int, m_nodes: int, gpus_per_node: int = 8
) -> float:
    """
    Expected number of remote nodes per token under M_nodes-limited routing.
    Each token picks min(m_nodes, N) distinct nodes; with probability min(m_nodes, N)/N
    its home node is included, so expected remote nodes = m_eff * (1 - 1/N).
    """
    N = max(1, ep_size // gpus_per_node)
    if N == 1:
        return 0.0
    m_eff = min(m_nodes, N, top_k)
    return float(m_eff * (1.0 - 1.0 / N))


def simulate_deepep_layer(
    hw: HardwareSpec,
    layer: MoELayerSpec,
    ep_size: int,
    gpu_imbalance: float = 1.0,
    overlap_mode: str = "blocking",
    dispatch_bytes_per_elem: float = 2.0,
    combine_bytes_per_elem: float = 2.0,
    hierarchical_dedup: bool = True,
    m_nodes_limit: Optional[int] = None,
    use_fp8_compute: bool = True,
) -> Dict[str, float]:
    """
    Exact analytical + discrete-event two-microbatch roofline model for an MoE layer.

    Parameters
    ----------
    gpu_imbalance : float
        Straggler tail amplification factor max_g L_g / mean_g L_g (>= 1.0).
    overlap_mode : {"blocking", "pingpong"}
        - "blocking": Attn -> Dispatch -> MoE-FFN -> Combine serialized.
        - "pingpong": Two-microbatch DeepEP/DualPipe overlap splitting batch in half:
          Comm(B) overlaps with Compute(A) and vice versa, with SM-partitioning overhead.
    dispatch_bytes_per_elem : float
        2.0 for BF16, 1.03125 for FP8 E4M3 + per-128-elem FP32 scale.
    combine_bytes_per_elem : float
        2.0 for BF16 (recommended), 1.03125 for FP8 (lossy).
    hierarchical_dedup : bool
        If True (DeepEP), deduplicate inter-node RDMA traffic to 1 copy per remote node,
        then fan out within destination node via NVLink.
        If False (naive flat All-to-All), send every remote expert assignment over RDMA.
    m_nodes_limit : Optional[int]
        If set, caps each token to at most `m_nodes_limit` nodes (DeepSeek-V3).
    """
    assert overlap_mode in ("blocking", "pingpong")
    assert gpu_imbalance >= 1.0

    N = max(1, ep_size // hw.gpus_per_node)
    peak_tflops = hw.fp8_peak_tflops if use_fp8_compute else hw.bf16_peak_tflops
    eff_tflops = peak_tflops * hw.gemm_eff
    mult_bw = 3.0 if layer.include_backward else 1.0

    # --- 1. Compute times (ms) ---
    # Attention & shared experts are replicated/data-parallel per GPU (not skewed by EP routing)
    t_attn_ms = (layer.attn_flops_per_gpu() / (eff_tflops * 1e12)) * 1e3
    t_shared_ms = (layer.shared_ffn_flops_per_gpu() / (eff_tflops * 1e12)) * 1e3
    # Routed MoE-FFN suffers direct straggler tail amplification on the hottest GPU!
    t_routed_ideal_ms = (layer.routed_ffn_flops_per_gpu_balanced() / (eff_tflops * 1e12)) * 1e3
    t_routed_ms = t_routed_ideal_ms * gpu_imbalance
    t_comp_non_ep_ms = t_attn_ms + t_shared_ms

    # --- 2. Communication volumes (GB per GPU per direction) ---
    # Remote traffic factor per token
    if N == 1:
        remote_rdma_copies = 0.0
    else:
        if hierarchical_dedup:
            if m_nodes_limit is not None:
                remote_rdma_copies = expected_remote_nodes_limited(
                    ep_size, layer.top_k, m_nodes_limit, hw.gpus_per_node
                )
            else:
                remote_rdma_copies = expected_remote_nodes_unconstrained(
                    ep_size, layer.top_k, hw.gpus_per_node
                )
        else:
            # Flat All-to-All: every expert on a remote node gets its own RDMA transfer
            remote_rdma_copies = layer.top_k * (1.0 - 1.0 / N)

    # Intra-node NVLink fan-out copies per token:
    # Each token reaches `top_k` experts total; fraction (1 - 1/ep_size) is non-self.
    # Under DeepEP hierarchical relay, all remote arrivals are fanned out over destination NVLink,
    # and local-node non-self experts also traverse NVLink.
    nvlink_copies = layer.top_k * (1.0 - 1.0 / ep_size)

    tok_bytes_disp = layer.tokens_per_gpu * layer.d_model * dispatch_bytes_per_elem / 1e9  # GB
    tok_bytes_comb = layer.tokens_per_gpu * layer.d_model * combine_bytes_per_elem / 1e9  # GB

    # Straggler GPU receives `gpu_imbalance` times the average incoming volume
    rdma_disp_gb = tok_bytes_disp * remote_rdma_copies * gpu_imbalance
    nv_disp_gb = tok_bytes_disp * nvlink_copies * gpu_imbalance

    rdma_comb_gb = tok_bytes_comb * remote_rdma_copies * gpu_imbalance
    nv_comb_gb = tok_bytes_comb * nvlink_copies * gpu_imbalance

    # Dispatch & Combine latency (ms): RDMA and NVLink execute in pipelined/concurrent stages
    # (DeepEP overlaps intra-node NVLink forwarding with inter-node RDMA, so stage time is
    # max(RDMA, NVLink) + small pipeline fill latency; for N=1, RDMA is 0).
    t_disp_rdma_ms = (rdma_disp_gb / hw.rdma_uni_gbs) * 1e3 + (hw.rdma_lat_ms if N > 1 else 0.0)
    t_disp_nv_ms = (nv_disp_gb / hw.nvlink_uni_gbs) * 1e3 + hw.nvlink_lat_ms
    t_disp_ms = max(t_disp_rdma_ms, t_disp_nv_ms) + (hw.nvlink_lat_ms if N > 1 else 0.0)

    t_comb_rdma_ms = (rdma_comb_gb / hw.rdma_uni_gbs) * 1e3 + (hw.rdma_lat_ms if N > 1 else 0.0)
    t_comb_nv_ms = (nv_comb_gb / hw.nvlink_uni_gbs) * 1e3 + hw.nvlink_lat_ms
    t_comb_ms = max(t_comb_rdma_ms, t_comb_nv_ms) + (hw.nvlink_lat_ms if N > 1 else 0.0)

    # --- 3. Execution Schedule (Blocking vs. Two-Microbatch Ping-Pong) ---
    if overlap_mode == "blocking":
        t_step_ms = (t_comp_non_ep_ms + t_disp_ms + t_routed_ms + t_comb_ms) * mult_bw
        t_comp_total_ms = (t_comp_non_ep_ms + t_routed_ms) * mult_bw
        t_comm_total_ms = (t_disp_ms + t_comb_ms) * mult_bw
        exposed_comm_ms = t_comm_total_ms
    else:
        # Two-microbatch Ping-Pong (microbatches A and B, each T/2 tokens):
        # Compute runs on (132 - 20) = 112 SMs while 20 SMs drive DeepEP RDMA+NVLink.
        s = hw.overlap_compute_slowdown
        c_attn_half = 0.5 * t_comp_non_ep_ms * s
        c_moe_half = 0.5 * t_routed_ms * s
        d_half = 0.5 * (t_disp_ms - (hw.rdma_lat_ms if N > 1 else hw.nvlink_lat_ms)) + (
            hw.rdma_lat_ms if N > 1 else hw.nvlink_lat_ms
        )
        cb_half = 0.5 * (t_comb_ms - (hw.rdma_lat_ms if N > 1 else hw.nvlink_lat_ms)) + (
            hw.rdma_lat_ms if N > 1 else hw.nvlink_lat_ms
        )

        # Exact 4-stage ping-pong timeline for 1 layer (2 microbatches A, B):
        # Stage 1: Attn(A) [no comm yet]
        # Stage 2: max(Dispatch(A), Attn(B))
        # Stage 3: max(MoE(A), Dispatch(B))
        # Stage 4: max(Combine(A), MoE(B))
        # Stage 5: Combine(B) [drains at layer end; in multi-layer steady state,
        #          Combine(B) overlaps with next-layer Attn(A)!]
        # We compute exact steady-state per-layer time (where Combine(B) overlaps
        # next-layer Attn(A)):
        #   Stage 1 (steady): max(Combine(B_prev), Attn(A))
        #   Stage 2:          max(Dispatch(A), Attn(B))
        #   Stage 3:          max(MoE(A), Dispatch(B))
        #   Stage 4:          max(Combine(A), MoE(B))
        t_steady_fwd_ms = (
            max(cb_half, c_attn_half)
            + max(d_half, c_attn_half)
            + max(c_moe_half, d_half)
            + max(cb_half, c_moe_half)
        )
        t_step_ms = t_steady_fwd_ms * mult_bw
        t_comp_total_ms = (t_comp_non_ep_ms + t_routed_ms) * mult_bw
        t_comm_total_ms = (t_disp_ms + t_comb_ms) * mult_bw
        # Exposed communication = time beyond pure ideal (un-slowed) compute
        exposed_comm_ms = max(0.0, t_step_ms - t_comp_total_ms)

    # Achieved MFU relative to hardware peak TFLOP/s (using useful balanced layer FLOPs)
    useful_flops = layer.total_layer_flops_per_gpu()
    achieved_tflops = (useful_flops / (t_step_ms * 1e-3)) / 1e12
    mfu_pct = 100.0 * (achieved_tflops / peak_tflops)

    # Ideal zero-comm, zero-imbalance ceiling MFU is hw.gemm_eff * 100%
    return {
        "ep_size": float(ep_size),
        "num_nodes": float(N),
        "gpu_imbalance": gpu_imbalance,
        "remote_rdma_copies_per_tok": remote_rdma_copies,
        "rdma_disp_gb": rdma_disp_gb,
        "rdma_comb_gb": rdma_comb_gb,
        "t_comp_ms": t_comp_total_ms,
        "t_disp_ms": t_disp_ms * mult_bw,
        "t_comb_ms": t_comb_ms * mult_bw,
        "t_comm_total_ms": t_comm_total_ms,
        "t_step_ms": t_step_ms,
        "exposed_comm_ms": exposed_comm_ms,
        "exposed_comm_pct": 100.0 * exposed_comm_ms / t_step_ms,
        "mfu_pct": mfu_pct,
        "rdma_bound": float(t_disp_rdma_ms > t_disp_nv_ms),
    }


def simulate_fp8_dispatch_vs_combine_precision(
    num_tokens: int = 512,
    d_model: int = 256,
    top_k: int = 8,
    block_size: int = 128,
    seed: int = 99,
) -> Dict[str, float]:
    """
    Quantify numerical fidelity of:
      - BF16 Dispatch + BF16 Combine (reference)
      - FP8 E4M3 (block-128 scaled) Dispatch + BF16 Combine (DeepEP default)
      - FP8 E4M3 Dispatch + FP8 E4M3 Combine (lossy combine anti-pattern)

    In MoE combine, experts output activations with different norms and signed
    cancellations weighted by router gates g_{t,e}. Quantizing combine to FP8
    introduces significantly higher relative L2 error than FP8 dispatch + BF16 combine.
    """
    rng = np.random.default_rng(seed)

    def quant_fp8_e4m3_block(x: np.ndarray) -> np.ndarray:
        """Simulate IEEE/OCP FP8 E4M3 (3 mantissa bits, max=448) with 1x128 block scale."""
        orig_shape = x.shape
        flat = x.reshape(-1, block_size)
        amax = np.max(np.abs(flat), axis=-1, keepdims=True)
        scale = np.maximum(amax / 448.0, 1e-12)
        scaled = flat / scale
        # E4M3 has 3 mantissa bits -> relative quantization step ~ 2^-3 = 0.125 at binade
        # Simulate exact floating-point mantissa rounding in log2 space
        abs_s = np.abs(scaled)
        zero_mask = abs_s < 1e-9
        exp = np.floor(np.log2(np.where(zero_mask, 1.0, abs_s)))
        step = np.ldexp(1.0, exp.astype(np.int32) - 3)
        q = np.round(scaled / step) * step
        q = np.where(zero_mask, 0.0, q)
        return (q * scale).reshape(orig_shape)

    def quant_bf16(x: np.ndarray) -> np.ndarray:
        """Simulate BF16 (7 mantissa bits) rounding."""
        abs_x = np.abs(x)
        zero_mask = abs_x < 1e-30
        exp = np.floor(np.log2(np.where(zero_mask, 1.0, abs_x)))
        step = np.ldexp(1.0, exp.astype(np.int32) - 7)
        q = np.round(x / step) * step
        return np.where(zero_mask, 0.0, q)

    X = rng.normal(0.0, 1.0, size=(num_tokens, d_model))
    # Inject realistic outlier channel (common in Transformer activations)
    X[:, 0] *= 8.0

    # Random expert transforms with varying output scales (as in trained MoE)
    W = rng.normal(0.0, 1.0 / np.sqrt(d_model), size=(top_k, d_model, d_model))
    expert_scales = np.array([4.0, 2.5, 1.5, 1.0, 0.8, 0.5, 0.3, 0.2])
    W *= expert_scales[:, None, None]

    # Router gates
    g = rng.dirichlet(np.ones(top_k), size=num_tokens)  # [T, k]

    # FP32 ground truth
    y_fp32 = np.zeros((num_tokens, d_model), dtype=np.float64)
    for j in range(top_k):
        y_fp32 += g[:, j : j + 1] * (X @ W[j])

    # 1. BF16 Dispatch + BF16 Combine
    X_bf16 = quant_bf16(X)
    y_bf16_bf16 = np.zeros((num_tokens, d_model), dtype=np.float64)
    for j in range(top_k):
        out_j = quant_bf16(X_bf16 @ W[j])
        y_bf16_bf16 += g[:, j : j + 1] * out_j

    # 2. FP8 Dispatch + BF16 Combine (DeepEP)
    X_fp8 = quant_fp8_e4m3_block(X)
    y_fp8_bf16 = np.zeros((num_tokens, d_model), dtype=np.float64)
    for j in range(top_k):
        out_j = quant_bf16(X_fp8 @ W[j])
        y_fp8_bf16 += g[:, j : j + 1] * out_j

    # 3. FP8 Dispatch + FP8 Combine (lossy)
    y_fp8_fp8 = np.zeros((num_tokens, d_model), dtype=np.float64)
    for j in range(top_k):
        out_j = quant_fp8_e4m3_block(X_fp8 @ W[j])
        y_fp8_fp8 += g[:, j : j + 1] * out_j

    norm_ref = float(np.linalg.norm(y_fp32))
    return {
        "bf16_disp_bf16_comb_rel_l2": float(np.linalg.norm(y_bf16_bf16 - y_fp32) / norm_ref),
        "fp8_disp_bf16_comb_rel_l2": float(np.linalg.norm(y_fp8_bf16 - y_fp32) / norm_ref),
        "fp8_disp_fp8_comb_rel_l2": float(np.linalg.norm(y_fp8_fp8 - y_fp32) / norm_ref),
        "fp8_disp_bytes_per_elem": 1.0 + 4.0 / block_size,  # 1.03125 B
        "bf16_bytes_per_elem": 2.0,
    }
