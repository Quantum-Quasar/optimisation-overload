"""Hardware, 70B LLM roofline, KV-cache, communication, and CoT workload models.

All numbers are grounded in published 2024-2026 GPU specs and Llama-3-70B-class
architectures (80 layers, d_model=8192, H_q=64, H_kv=8 GQA, d_head=128).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np


@dataclass(frozen=True)
class GPUSpec:
    name: str
    hbm_gb: float
    hbm_bw_tb_s: float       # Peak HBM bandwidth (TB/s)
    bf16_tflops: float       # Dense BF16 tensor core peak (TFLOPS)
    fp8_tflops: float        # Dense FP8 tensor core peak (TFLOPS)
    nvlink_bw_gb_s: float    # Intra-node bidirectional NVLink BW per GPU (GB/s)
    ib_bw_gb_s: float        # Inter-node RDMA/IB unidirectional BW per GPU (GB/s)
    hourly_cost_usd: float   # Cloud/amortized GPU-hour cost ($/hr)
    tdp_watts: float         # Thermal design power (W)
    train_mfu: float         # Achievable FSDP+TP+CP training MFU on 70B
    decode_bw_eff: float     # Achievable HBM bandwidth efficiency in decode
    prefill_comp_eff: float  # Achievable compute efficiency in prefill

    @property
    def ridge_point_bf16(self) -> float:
        """FLOP/byte ridge point in BF16."""
        return (self.bf16_tflops * 1e12) / (self.hbm_bw_tb_s * 1e12)

    @property
    def bw_per_dollar(self) -> float:
        """TB/s per $/hr."""
        return self.hbm_bw_tb_s / self.hourly_cost_usd

    @property
    def tflops_per_dollar(self) -> float:
        """BF16 TFLOPS per $/hr."""
        return self.bf16_tflops / self.hourly_cost_usd


GPU_CATALOG: Dict[str, GPUSpec] = {
    "H100": GPUSpec(
        name="H100-SXM-80GB",
        hbm_gb=80.0,
        hbm_bw_tb_s=3.35,
        bf16_tflops=989.0,
        fp8_tflops=1979.0,
        nvlink_bw_gb_s=450.0,   # Unidirectional equivalent per direction
        ib_bw_gb_s=50.0,        # 400 Gbps NDR InfiniBand
        hourly_cost_usd=3.00,
        tdp_watts=700.0,
        train_mfu=0.45,
        decode_bw_eff=0.78,
        prefill_comp_eff=0.58,
    ),
    "H200": GPUSpec(
        name="H200-SXM-141GB",
        hbm_gb=141.0,
        hbm_bw_tb_s=4.80,
        bf16_tflops=989.0,
        fp8_tflops=1979.0,
        nvlink_bw_gb_s=450.0,
        ib_bw_gb_s=50.0,
        hourly_cost_usd=3.80,
        tdp_watts=700.0,
        train_mfu=0.46,
        decode_bw_eff=0.80,
        prefill_comp_eff=0.58,
    ),
    "B200": GPUSpec(
        name="B200-SXM-192GB",
        hbm_gb=192.0,
        hbm_bw_tb_s=8.00,
        bf16_tflops=2250.0,
        fp8_tflops=4500.0,
        nvlink_bw_gb_s=900.0,
        ib_bw_gb_s=100.0,       # 800 Gbps XDR InfiniBand
        hourly_cost_usd=6.50,
        tdp_watts=1000.0,
        train_mfu=0.48,
        decode_bw_eff=0.80,
        prefill_comp_eff=0.60,
    ),
    "H20": GPUSpec(
        name="H20-Decode-96GB",
        hbm_gb=96.0,
        hbm_bw_tb_s=4.00,
        bf16_tflops=148.0,
        fp8_tflops=296.0,
        nvlink_bw_gb_s=450.0,
        ib_bw_gb_s=50.0,
        hourly_cost_usd=1.60,
        tdp_watts=400.0,
        train_mfu=0.42,
        decode_bw_eff=0.82,
        prefill_comp_eff=0.62,
    ),
    "MI300X": GPUSpec(
        name="MI300X-192GB",
        hbm_gb=192.0,
        hbm_bw_tb_s=5.30,
        bf16_tflops=1307.0,
        fp8_tflops=2614.0,
        nvlink_bw_gb_s=400.0,   # Infinity Fabric
        ib_bw_gb_s=50.0,
        hourly_cost_usd=2.50,
        tdp_watts=750.0,
        train_mfu=0.38,
        decode_bw_eff=0.76,
        prefill_comp_eff=0.52,
    ),
}


@dataclass(frozen=True)
class ModelSpec:
    """Llama-3-70B-class dense actor model."""
    name: str = "Llama-3-70B"
    params_b: float = 70.6
    n_layers: int = 80
    d_model: int = 8192
    n_q_heads: int = 64
    n_kv_heads: int = 8
    d_head: int = 128
    weight_bytes_per_param: float = 2.0  # BF16 = 2.0, FP8 = 1.0
    kv_bytes_per_elem: float = 2.0       # BF16 KV = 2.0, FP8 KV = 1.0

    @property
    def weight_gb(self) -> float:
        return self.params_b * self.weight_bytes_per_param  # ~141.2 GB BF16

    @property
    def kv_bytes_per_token(self) -> float:
        # 2 (K and V) * n_layers * n_kv_heads * d_head * bytes_per_elem
        return 2.0 * self.n_layers * self.n_kv_heads * self.d_head * self.kv_bytes_per_elem


MODEL_70B_BF16 = ModelSpec(weight_bytes_per_param=2.0, kv_bytes_per_elem=2.0)
MODEL_70B_FP8_ROLLOUT = ModelSpec(
    name="Llama-3-70B-FP8-Rollout",
    weight_bytes_per_param=1.0,
    kv_bytes_per_elem=1.0,
)


def max_kv_tokens_per_replica(
    gpu: GPUSpec,
    model: ModelSpec = MODEL_70B_BF16,
    tp_size: int = 4,
    activation_overhead_gb: float = 8.0,
    kv_utilization: float = 0.88,
) -> int:
    """Maximum total KV tokens that fit across a TP replica."""
    weight_per_gpu = model.weight_gb / tp_size
    avail_gb_per_gpu = max(0.0, gpu.hbm_gb - weight_per_gpu - activation_overhead_gb)
    total_kv_bytes = avail_gb_per_gpu * tp_size * kv_utilization * (1024**3)
    return int(total_kv_bytes / model.kv_bytes_per_token)


def decode_step_time_sec(
    gpu: GPUSpec,
    active_batch: int,
    mean_seq_len: float,
    tp_size: int = 4,
    model: ModelSpec = MODEL_70B_BF16,
    spec_tree_width: int = 1,
    use_fp8_compute: bool = False,
) -> float:
    """Roofline latency (seconds) for one decode verification step on a TP replica.

    When spec_tree_width > 1 (e.g., EAGLE-3 verifying tree_width draft tokens per
    sequence in parallel), effective token batch becomes active_batch * spec_tree_width,
    while weights and KV cache are still read once per step (amortized across the tree).
    """
    if active_batch <= 0:
        return 0.0

    # Memory traffic per GPU (bytes): sharded weights + sharded KV cache
    weight_bytes_gpu = (model.weight_gb * 1e9) / tp_size
    kv_bytes_gpu = (active_batch * mean_seq_len * model.kv_bytes_per_token) / tp_size
    total_bytes_gpu = weight_bytes_gpu + kv_bytes_gpu

    eff_bw = gpu.hbm_bw_tb_s * 1e12 * gpu.decode_bw_eff
    t_mem = total_bytes_gpu / eff_bw

    # Compute FLOPs per GPU: linear projections + attention
    eff_tokens = active_batch * spec_tree_width
    linear_flops_gpu = (2.0 * model.params_b * 1e9 * eff_tokens) / tp_size
    attn_flops_gpu = (4.0 * model.n_layers * model.d_model * eff_tokens * mean_seq_len) / tp_size
    total_flops_gpu = linear_flops_gpu + attn_flops_gpu

    peak_tflops = gpu.fp8_tflops if use_fp8_compute else gpu.bf16_tflops
    # Decode compute efficiency scales smoothly with token batch size
    comp_eff = gpu.prefill_comp_eff * min(1.0, 0.35 + 0.65 * (eff_tokens / 64.0))
    t_comp = total_flops_gpu / (peak_tflops * 1e12 * comp_eff)

    # TP All-Reduce communication (2 per layer, ring/NVLink) + kernel launch floor
    if tp_size > 1:
        msg_bytes = eff_tokens * model.d_model * 2.0  # BF16 activations
        ar_factor = 2.0 * (tp_size - 1) / tp_size
        t_tp_bw = (2 * model.n_layers * ar_factor * msg_bytes) / (gpu.nvlink_bw_gb_s * 1e9)
        t_tp_lat = 2 * model.n_layers * 5.5e-6  # ~5.5 us NVLink collective latency
        t_comm = t_tp_bw + t_tp_lat
    else:
        t_comm = 0.0

    t_launch = 0.0012  # ~1.2 ms host/CUDA-graph overhead per 80-layer step
    return max(t_mem, t_comp) + t_comm + t_launch


def prefill_time_sec(
    gpu: GPUSpec,
    total_tokens: float,
    mean_seq_len: float,
    tp_size: int = 4,
    model: ModelSpec = MODEL_70B_BF16,
    use_fp8_compute: bool = False,
) -> float:
    """Roofline time (seconds) to prefill `total_tokens` across a TP replica.

    Used both for initial prompt prefill and for re-prefilling preempted
    partial rollouts on resume in StreamRL/SeamlessFlow.
    """
    if total_tokens <= 0:
        return 0.0

    linear_flops_gpu = (2.0 * model.params_b * 1e9 * total_tokens) / tp_size
    # Causal attention FLOPs: 2 * n_layers * d_model * sum(L_i^2) ~= 2 * n_layers * d_model * total_tokens * mean_seq_len
    attn_flops_gpu = (2.0 * model.n_layers * model.d_model * total_tokens * mean_seq_len) / tp_size
    total_flops_gpu = linear_flops_gpu + attn_flops_gpu

    peak_tflops = gpu.fp8_tflops if use_fp8_compute else gpu.bf16_tflops
    t_comp = total_flops_gpu / (peak_tflops * 1e12 * gpu.prefill_comp_eff)

    # Weight read floor
    t_mem = ((model.weight_gb * 1e9) / tp_size) / (gpu.hbm_bw_tb_s * 1e12 * gpu.decode_bw_eff)
    t_tp = 0.004 if tp_size > 1 else 0.0
    return max(t_comp, t_mem) + t_tp


def grpo_train_step_time_sec(
    gpu: GPUSpec,
    n_train_gpus: int,
    seq_lengths: np.ndarray,
    model: ModelSpec = MODEL_70B_BF16,
    ppo_epochs: int = 1,
    compute_ref_logprobs: bool = True,
    activation_ckpt_factor: float = 1.33,
) -> float:
    """Wall-clock time (seconds) for one critic-free GRPO training step on `n_train_gpus`.

    Uses packed `varlen` FlashAttention (zero padding waste):
    - Reference logprobs forward pass: 2 * N_params * sum(L) + 2 * L_layers * d * sum(L^2)
    - Actor fwd+bwd (with activation checkpointing): 6 * ckpt * N_params * sum(L) + 6 * L_layers * d * sum(L^2)
    - Plus FSDP/DP All-Reduce scaling efficiency penalty at larger GPU counts.
    """
    if n_train_gpus <= 0 or len(seq_lengths) == 0:
        return 0.0

    total_tokens = float(np.sum(seq_lengths))
    sum_sq_len = float(np.sum(seq_lengths.astype(np.float64) ** 2))

    # Linear FLOPs
    ref_mult = 2.0 if compute_ref_logprobs else 0.0
    actor_mult = 6.0 * activation_ckpt_factor * ppo_epochs
    linear_flops = (ref_mult + actor_mult) * model.params_b * 1e9 * total_tokens

    # Quadratic attention FLOPs (FlashAttention-3)
    attn_mult = (2.0 if compute_ref_logprobs else 0.0) + 6.0 * ppo_epochs
    attn_flops = attn_mult * model.n_layers * model.d_model * sum_sq_len

    total_flops = linear_flops + attn_flops

    # Scaling efficiency across FSDP/TP/CP ranks (mild degradation beyond 64 GPUs)
    scale_eff = 1.0 - 0.025 * max(0.0, np.log2(max(n_train_gpus, 8) / 8.0))
    eff_tflops_cluster = n_train_gpus * gpu.bf16_tflops * 1e12 * gpu.train_mfu * scale_eff

    # Fixed optimizer step + FSDP AllGather/ReduceScatter barrier floor
    t_opt_floor = 0.8 + 0.15 * np.log2(max(n_train_gpus, 8))
    return (total_flops / eff_tflops_cluster) + t_opt_floor


def weight_sync_time_sec(
    mode: str,
    n_gpus_total: int,
    gpu_train: GPUSpec,
    gpu_rollout: GPUSpec | None = None,
    model: ModelSpec = MODEL_70B_BF16,
    cross_pool_bw_factor: float = 1.0,
) -> float:
    """Weight resharding / broadcast latency (seconds) per RL step.

    Modes:
    - 'naive_colocated': Unoptimized disk/CPU/full-gather resharding (~25-35s for 70B).
    - 'verl_colocated': HybridFlow/veRL 3D-HybridEngine zero-redundancy in-place resharding.
    - 'disagg_blocking': Blocking RDMA weight broadcast from train pool to rollout pool.
    - 'disagg_overlapped': StreamRL/SeamlessFlow pipelined async RDMA broadcast (only tail stall exposed).
    """
    weight_gb = model.weight_gb
    if gpu_rollout is None:
        gpu_rollout = gpu_train

    if mode == "naive_colocated":
        # Full gather + host staging + vLLM reload
        return 18.0 + 0.06 * n_gpus_total
    elif mode == "verl_colocated":
        # 3D-HybridEngine: intra-node NVLink all-gather + KV-cache alloc/flush
        # ~3.0-5.5s for 70B across 64-256 GPUs
        t_nvlink = (weight_gb / 4.0) / (gpu_train.nvlink_bw_gb_s * 0.55)
        t_ib_overhead = 0.9 + 0.45 * np.log2(max(n_gpus_total / 8.0, 1.0))
        t_kv_reset = 1.4  # Offload optimizer / reallocate paged KV pool
        return t_nvlink + t_ib_overhead + t_kv_reset
    elif mode == "disagg_blocking":
        # Pipelined RDMA multicast from train ranks to rollout replicas
        eff_ib_gb_s = min(gpu_train.ib_bw_gb_s, gpu_rollout.ib_bw_gb_s) * 0.72 * cross_pool_bw_factor
        # Each rank streams its FSDP shard; bottlenecked by single-NIC ingest at rollout replica
        t_transfer = (weight_gb / 4.0) / eff_ib_gb_s  # TP=4 shards per rollout GPU
        t_sync = 0.6 + 0.25 * np.log2(max(n_gpus_total / 8.0, 1.0))
        return t_transfer + t_sync
    elif mode == "disagg_overlapped":
        # StreamRL / SeamlessFlow: layer-by-layer pipelined RDMA broadcast overlapped
        # with final backward/optimizer or rollout drain -> exposes ~25% stall
        blocking = weight_sync_time_sec(
            "disagg_blocking", n_gpus_total, gpu_train, gpu_rollout, model, cross_pool_bw_factor
        )
        return 0.25 * blocking + 0.35
    else:
        raise ValueError(f"Unknown weight sync mode: {mode}")


def sample_cot_lengths(
    rng: np.random.Generator,
    n_prompts: int,
    group_size: int,
    dist: str = "pareto",
    min_len: int = 512,
    max_len: int = 65536,
    pareto_alpha: float = 1.55,
    pareto_scale: float = 1800.0,
    lognorm_mu: float = 8.0,
    lognorm_sigma: float = 1.15,
    prompt_corr: float = 0.45,
) -> np.ndarray:
    """Sample heavy-tailed CoT rollout lengths of shape (n_prompts, group_size).

    Models intra-prompt difficulty correlation (hard prompts generate longer CoTs
    across all G rollouts) plus per-rollout heavy-tailed variance, truncated to
    [min_len, max_len].
    """
    # Generate correlated standard normal latent variables via Gaussian copula
    z_prompt = rng.standard_normal((n_prompts, 1))
    z_rollout = rng.standard_normal((n_prompts, group_size))
    z = np.sqrt(prompt_corr) * z_prompt + np.sqrt(1.0 - prompt_corr) * z_rollout

    if dist == "lognormal":
        raw = np.exp(lognorm_mu + lognorm_sigma * z)
        lengths = np.clip(raw, min_len, max_len)
    elif dist == "pareto":
        # Map normal -> uniform via erf -> truncated Pareto inverse CDF
        from scipy.special import ndtr
        u = np.clip(ndtr(z), 1e-7, 1.0 - 1e-7)
        # Lomax / shifted Pareto: x = min_len + scale * ((1 - u)^(-1/alpha) - 1)
        raw = min_len + pareto_scale * (np.power(1.0 - u, -1.0 / pareto_alpha) - 1.0)
        lengths = np.clip(raw, min_len, max_len)
    else:
        raise ValueError(f"Unknown distribution: {dist}")

    return lengths.astype(np.int32)
