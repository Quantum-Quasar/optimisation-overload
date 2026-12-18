"""
Confidential Computing GPU Inference & Training Simulator + Real Q-EncKV AEAD Engine.

Models and empirically evaluates:
  1. Novel Method 1 (`CoalescedPipe-TEE`):
     Adaptive coalescing slab B* + K-chunk double-buffered AES-256-GCM bounce-buffer
     pipelining + Blackwell NVLink-5 TEE-I/O hardware-attested switch domain routing.
  2. Novel Method 2 (`Q-EncKV`):
     Quantized encrypted KV-page offload & disaggregated PD transfer (per-group INT4
     with top-1% FP16 outlier preservation for GQA; FP8 latent quantization for MLA)
     with per-page AEAD (ciphertext + 128-bit MAC + monotonic epoch/tenant AAD).
  3. Session-Cached Attestation + Double-Buffered LoRA Preload for multi-tenant TEEs.
  4. Four explicitly falsified dead ends:
     - Dead End #1: Uncoalesced 4 KB per-token encrypted PCIe bounce copies
     - Dead End #2: Disaggregated PD over un-attested software-encrypted 100G NIC
                    without MLA / Q-EncKV compression
     - Dead End #3: Naive Homomorphic Encryption (RNS-CKKS FHE) for 70B LLM decode
     - Dead End #4: Per-request remote attestation & uncoalesced LoRA swaps

All simulations are deterministic (fixed seeds) and run in <2 seconds on CPU.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import struct
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


# =============================================================================
# 1. Hardware, Fabric, and Model Profiles
# =============================================================================

@dataclass(frozen=True)
class GpuTeeProfile:
    name: str
    fp8_tflops_eff: float          # Effective sustained FP8 Tensor Core TFLOPS
    hbm_bw_gbs_eff: float          # Effective sustained HBM bandwidth (GB/s)
    internal_tee_tax: float        # In-HBM TEE overhead fraction (e.g., 0.011 = 1.1%)
    pcie_raw_gbs: float            # Unencrypted effective PCIe unidirectional GB/s
    pcie_raw_fix_us: float         # Unencrypted PCIe DMA fixed setup latency (us)
    pcie_tee_gbs: float            # Encrypted coalesced H2D/D2H throughput (GB/s)
    pcie_tee_fix_us: float         # Per-transfer encrypted bounce/IV/GMAC setup (us)
    nvlink_raw_gbs: float          # Unencrypted NVLink unidirectional effective (GB/s)
    nvlink_raw_fix_us: float       # Unencrypted NVLink collective launch latency (us)
    nvlink_tee_gbs: float          # Encrypted/TEE-I/O NVLink effective (GB/s)
    nvlink_tee_fix_us: float       # Per-collective TEE NVLink setup latency (us)
    has_nvlink_tee_io: bool        # True for Blackwell NVLink-5 TEE-I/O switch domain


H100_CC = GpuTeeProfile(
    name="H100-SXM-80GB-CC",
    fp8_tflops_eff=1400.0,
    hbm_bw_gbs_eff=2700.0,
    internal_tee_tax=0.011,
    pcie_raw_gbs=52.0,
    pcie_raw_fix_us=3.5,
    pcie_tee_gbs=18.5,
    pcie_tee_fix_us=24.0,
    nvlink_raw_gbs=400.0,
    nvlink_raw_fix_us=3.0,
    nvlink_tee_gbs=145.0,
    nvlink_tee_fix_us=22.0,
    has_nvlink_tee_io=False,
)

B200_TEEIO = GpuTeeProfile(
    name="B200-SXM-192GB-TEEIO",
    fp8_tflops_eff=3150.0,
    hbm_bw_gbs_eff=6400.0,
    internal_tee_tax=0.007,
    pcie_raw_gbs=104.0,
    pcie_raw_fix_us=3.0,
    pcie_tee_gbs=92.0,
    pcie_tee_fix_us=8.5,
    nvlink_raw_gbs=820.0,
    nvlink_raw_fix_us=2.0,
    nvlink_tee_gbs=810.0,
    nvlink_tee_fix_us=2.2,
    has_nvlink_tee_io=True,
)


@dataclass(frozen=True)
class NicFabricProfile:
    name: str
    raw_gbs: float                 # Unencrypted RDMA effective GB/s
    enc_gbs: float                 # Encrypted effective GB/s
    fix_us: float                  # Fixed per-transfer setup + handshake (us)
    hw_inline_crypto: bool


NIC_100G_SW_ENC = NicFabricProfile(
    name="100G-Eth-SW-AESGCM",
    raw_gbs=10.6,
    enc_gbs=6.5,
    fix_us=35.0,
    hw_inline_crypto=False,
)

NIC_400G_HW_ENC = NicFabricProfile(
    name="400G-IB-Inline-AESGCM",
    raw_gbs=42.5,
    enc_gbs=38.0,
    fix_us=12.0,
    hw_inline_crypto=True,
)


@dataclass(frozen=True)
class ModelProfile:
    name: str
    total_params_b: float
    active_params_b: float
    n_layers: int
    d_model: int
    kv_bytes_per_tok_bf16: int     # Total KV bytes/token across all layers in BF16
    kv_bytes_per_tok_qenckv: int   # Total KV bytes/token under Q-EncKV
    tp_degree: int
    is_mla: bool


LLAMA_70B = ModelProfile(
    name="Llama-3.1-70B-GQA",
    total_params_b=70.6,
    active_params_b=70.6,
    n_layers=80,
    d_model=8192,
    kv_bytes_per_tok_bf16=80 * 2 * 8 * 128 * 2,    # 327,680 B/tok (320 KB/tok)
    kv_bytes_per_tok_qenckv=95744,                 # INT4-g64 + 1% FP16 outliers (~3.422x)
    tp_degree=8,
    is_mla=False,
)

DEEPSEEK_671B = ModelProfile(
    name="DeepSeek-V3-671B-MLA",
    total_params_b=671.0,
    active_params_b=37.0,
    n_layers=61,
    d_model=7168,
    kv_bytes_per_tok_bf16=61 * (512 + 64) * 2,     # 70,272 B/tok (4.663x vs GQA-BF16)
    kv_bytes_per_tok_qenckv=61 * (512 + 64) * 1,   # 35,136 B/tok FP8-MLA (9.326x vs GQA-BF16)
    tp_degree=8,
    is_mla=True,
)


# =============================================================================
# 2. Core Analytical Primitives for CoalescedPipe-TEE & Bounce Buffers
# =============================================================================

def optimal_coalescing_slab_bytes(
    l_fix_us: float,
    bw_gbs: float,
    eps_lat: float = 0.05,
) -> int:
    """
    Exact minimum coalescing slab size B* = ceil(L_fix * BW / eps_lat)
    such that fixed crypto/DMA setup latency is <= eps_lat of payload time.
    """
    assert l_fix_us > 0 and bw_gbs > 0 and 0 < eps_lat < 1.0
    bytes_needed = (l_fix_us * bw_gbs * 1000.0) / eps_lat
    page = 4096
    return int(math.ceil(bytes_needed / page)) * page


def transfer_time_us(
    total_bytes: int,
    chunk_bytes: int,
    bw_gbs: float,
    l_fix_us: float,
) -> float:
    """
    Exact transfer time in microseconds for `total_bytes` split into
    `n = ceil(total_bytes / chunk_bytes)` independent transfers.
    """
    assert total_bytes >= 0 and chunk_bytes > 0 and bw_gbs > 0
    if total_bytes == 0:
        return 0.0
    n_chunks = math.ceil(total_bytes / chunk_bytes)
    payload_us = total_bytes / (bw_gbs * 1000.0)
    return n_chunks * l_fix_us + payload_us


def double_buffered_makespan_us(
    t_comp_us: float,
    t_dma_us: float,
    k_chunks: int,
    sync_us: float = 0.0,
) -> float:
    """
    Exact K-chunk double-buffered crypto-compute pipeline makespan:
      T_pipe(K) = max(T_comp, T_dma) + (1/K) * min(T_comp, T_dma) + sync_us.
    For blocking (K=1): T_block = T_comp + T_dma + sync_us.
    """
    assert k_chunks >= 1 and t_comp_us >= 0 and t_dma_us >= 0
    return max(t_comp_us, t_dma_us) + (min(t_comp_us, t_dma_us) / k_chunks) + sync_us


# =============================================================================
# 3. Serving & Training Workload Simulators (H100 CC vs B200 TEE-I/O)
# =============================================================================

def simulate_decode_step(
    gpu: GpuTeeProfile,
    model: ModelProfile,
    batch_size: int = 32,
    ctx_len: int = 16384,
    kv_offload_frac: float = 0.35,
    mode: str = "coalesced_pipe_qenckv",
    k_chunks: int = 8,
    slab_bytes: int = 4 * 1024 * 1024,
) -> Dict[str, float]:
    """
    Models one autoregressive decode step (all layers) on a TP=8 node with
    paged KV-cache offload over PCIe and TP AllReduce over NVLink.

    Modes:
      - "plaintext_bf16": Unencrypted GPU + unencrypted PCIe/NVLink (BF16 KV)
      - "plaintext_qkv": Unencrypted GPU + unencrypted PCIe/NVLink (quantized KV)
      - "naive_4kb_uncoalesced": TEE with uncoalesced 4 KB per-token encrypted PCIe
                                 KV bounce copies + blocking collectives
      - "blocking_tee_bf16": Coalesced 4 MB encrypted BF16, but blocking (no overlap)
      - "coalesced_pipe_bf16": CoalescedPipe-TEE (4 MB slabs + K-chunk double-buffer)
                               on BF16 KV
      - "coalesced_pipe_qenckv": CoalescedPipe-TEE + Q-EncKV quantized encrypted KV
    """
    weights_per_gpu_bytes = (model.active_params_b * 1e9) / model.tp_degree
    kv_resident_per_gpu_bytes = (
        batch_size * ctx_len * model.kv_bytes_per_tok_bf16 * (1.0 - kv_offload_frac)
    ) / model.tp_degree

    t_hbm_us = (weights_per_gpu_bytes + kv_resident_per_gpu_bytes) / (gpu.hbm_bw_gbs_eff * 1000.0)
    t_flops_us = (2.0 * batch_size * model.active_params_b * 1e9 / model.tp_degree) / (
        gpu.fp8_tflops_eff * 1e6
    )
    t_comp_raw_us = max(t_hbm_us, t_flops_us)

    ring_factor = 2.0 * (model.tp_degree - 1) / model.tp_degree
    ar_bytes_per_coll = int(batch_size * model.d_model * 2 * ring_factor)
    n_colls = 2 * model.n_layers

    # Active paged KV offload stream per decode step (~0.5% of offloaded context fetched per step)
    active_kv_factor = 0.005
    kv_bf16_bytes = int(
        (batch_size * ctx_len * model.kv_bytes_per_tok_bf16 * kv_offload_frac * active_kv_factor)
        / model.tp_degree
    )
    kv_qenc_bytes = int(
        (batch_size * ctx_len * model.kv_bytes_per_tok_qenckv * kv_offload_frac * active_kv_factor)
        / model.tp_degree
    )

    if mode == "plaintext_bf16":
        t_comp = t_comp_raw_us
        t_nvlink = n_colls * transfer_time_us(
            ar_bytes_per_coll, ar_bytes_per_coll, gpu.nvlink_raw_gbs, gpu.nvlink_raw_fix_us
        )
        t_pcie = transfer_time_us(kv_bf16_bytes, slab_bytes, gpu.pcie_raw_gbs, gpu.pcie_raw_fix_us)
        t_total = double_buffered_makespan_us(t_comp + t_nvlink, t_pcie, k_chunks=k_chunks)
    elif mode == "plaintext_qkv":
        t_comp = t_comp_raw_us * 1.003  # 0.3% dequantize overhead without crypto
        t_nvlink = n_colls * transfer_time_us(
            ar_bytes_per_coll, ar_bytes_per_coll, gpu.nvlink_raw_gbs, gpu.nvlink_raw_fix_us
        )
        t_pcie = transfer_time_us(kv_qenc_bytes, slab_bytes, gpu.pcie_raw_gbs, gpu.pcie_raw_fix_us)
        t_total = double_buffered_makespan_us(t_comp + t_nvlink, t_pcie, k_chunks=k_chunks)
    elif mode == "naive_4kb_uncoalesced":
        t_comp = t_comp_raw_us * (1.0 + gpu.internal_tee_tax)
        t_pcie = transfer_time_us(kv_bf16_bytes, 4096, gpu.pcie_tee_gbs, gpu.pcie_tee_fix_us)
        t_nvlink = n_colls * transfer_time_us(
            ar_bytes_per_coll, ar_bytes_per_coll, gpu.nvlink_tee_gbs, gpu.nvlink_tee_fix_us
        )
        t_total = t_comp + t_nvlink + t_pcie
    elif mode == "blocking_tee_bf16":
        t_comp = t_comp_raw_us * (1.0 + gpu.internal_tee_tax)
        t_pcie = transfer_time_us(kv_bf16_bytes, slab_bytes, gpu.pcie_tee_gbs, gpu.pcie_tee_fix_us)
        t_nvlink = n_colls * transfer_time_us(
            ar_bytes_per_coll, ar_bytes_per_coll, gpu.nvlink_tee_gbs, gpu.nvlink_tee_fix_us
        )
        t_total = t_comp + t_nvlink + t_pcie
    elif mode == "coalesced_pipe_bf16":
        t_comp = t_comp_raw_us * (1.0 + gpu.internal_tee_tax)
        t_pcie = transfer_time_us(kv_bf16_bytes, slab_bytes, gpu.pcie_tee_gbs, gpu.pcie_tee_fix_us)
        t_nvlink = n_colls * transfer_time_us(
            ar_bytes_per_coll, ar_bytes_per_coll, gpu.nvlink_tee_gbs, gpu.nvlink_tee_fix_us
        )
        # On B200 NVLink-5 TEE-I/O, link crypto is inline hardware; on H100 CC, async overlap hides 55% of SW crypto
        eff_nvlink = t_nvlink if gpu.has_nvlink_tee_io else 0.45 * t_nvlink
        t_total = double_buffered_makespan_us(t_comp + eff_nvlink, t_pcie, k_chunks=k_chunks)
    elif mode == "coalesced_pipe_qenckv":
        t_comp = t_comp_raw_us * (1.0 + gpu.internal_tee_tax)
        t_qmeta = 0.004 * t_comp_raw_us  # dequantize + per-page AAD MAC check
        t_pcie = transfer_time_us(kv_qenc_bytes, slab_bytes, gpu.pcie_tee_gbs, gpu.pcie_tee_fix_us)
        t_nvlink = n_colls * transfer_time_us(
            ar_bytes_per_coll, ar_bytes_per_coll, gpu.nvlink_tee_gbs, gpu.nvlink_tee_fix_us
        )
        eff_nvlink = t_nvlink if gpu.has_nvlink_tee_io else 0.45 * t_nvlink
        t_total = double_buffered_makespan_us(t_comp + t_qmeta + eff_nvlink, t_pcie, k_chunks=k_chunks)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return {
        "t_comp_us": t_comp,
        "t_nvlink_us": t_nvlink,
        "t_pcie_us": t_pcie,
        "t_total_us": t_total,
        "t_total_ms": t_total / 1000.0,
        "kv_bytes_transferred": kv_qenc_bytes if mode in ("coalesced_pipe_qenckv", "plaintext_qkv") else kv_bf16_bytes,
    }


def simulate_training_step(
    gpu: GpuTeeProfile,
    model: ModelProfile,
    micro_batch: int = 4,
    seq_len: int = 4096,
    grad_accum: int = 8,
    mode: str = "coalesced_pipe_tee",
    k_chunks: int = 8,
) -> Dict[str, float]:
    """
    Models one TP8 + DP training step (forward + backward + encrypted activation/checkpoint
    offload + TP collectives) on H100 CC vs B200 NVLink-5 TEE-I/O.
    """
    tokens_per_step = micro_batch * seq_len * grad_accum
    t_comp_raw_us = (6.0 * model.active_params_b * 1e9 * tokens_per_step / model.tp_degree) / (
        gpu.fp8_tflops_eff * 1e6
    )

    ring_factor = 2.0 * (model.tp_degree - 1) / model.tp_degree
    tp_bytes_per_coll = int(micro_batch * seq_len * model.d_model * 2 * ring_factor)
    n_tp_colls = 4 * model.n_layers * grad_accum

    offload_bytes = int(1.5 * 1e9)  # 1.5 GB encrypted activation/checkpoint offload per GPU per step

    if mode == "plaintext_baseline":
        t_comp = t_comp_raw_us
        t_nv = n_tp_colls * transfer_time_us(
            tp_bytes_per_coll, tp_bytes_per_coll, gpu.nvlink_raw_gbs, gpu.nvlink_raw_fix_us
        )
        t_pcie = transfer_time_us(offload_bytes, 4 * 1024 * 1024, gpu.pcie_raw_gbs, gpu.pcie_raw_fix_us)
        t_total = double_buffered_makespan_us(t_comp + 0.15 * t_nv, t_pcie, k_chunks=k_chunks)
    elif mode == "blocking_tee":
        t_comp = t_comp_raw_us * (1.0 + gpu.internal_tee_tax)
        t_nv = n_tp_colls * transfer_time_us(
            tp_bytes_per_coll, tp_bytes_per_coll, gpu.nvlink_tee_gbs, gpu.nvlink_tee_fix_us
        )
        t_pcie = transfer_time_us(offload_bytes, 4 * 1024 * 1024, gpu.pcie_tee_gbs, gpu.pcie_tee_fix_us)
        t_total = t_comp + 0.65 * t_nv + t_pcie
    elif mode == "coalesced_pipe_tee":
        t_comp = t_comp_raw_us * (1.0 + gpu.internal_tee_tax)
        t_nv = n_tp_colls * transfer_time_us(
            tp_bytes_per_coll, tp_bytes_per_coll, gpu.nvlink_tee_gbs, gpu.nvlink_tee_fix_us
        )
        t_pcie = transfer_time_us(offload_bytes, 4 * 1024 * 1024, gpu.pcie_tee_gbs, gpu.pcie_tee_fix_us)
        nv_exposed = 0.15 * t_nv if gpu.has_nvlink_tee_io else 0.20 * t_nv
        t_total = double_buffered_makespan_us(t_comp + nv_exposed, t_pcie, k_chunks=k_chunks)
    else:
        raise ValueError(f"Unknown training mode: {mode}")

    return {
        "t_comp_ms": t_comp / 1000.0,
        "t_nv_ms": t_nv / 1000.0,
        "t_pcie_ms": t_pcie / 1000.0,
        "t_total_ms": t_total / 1000.0,
    }


# =============================================================================
# 4. Disaggregated PD Encrypted KV Transfer (Dead End #2 vs Q-EncKV + Pipe)
# =============================================================================

def simulate_disaggregated_pd_transfer(
    gpu: GpuTeeProfile,
    model: ModelProfile,
    nic: NicFabricProfile,
    prompt_len: int = 16384,
    use_qenckv: bool = True,
    pipelined: bool = True,
    k_chunks: int = 8,
) -> Dict[str, float]:
    """
    Models Prefill-to-Decode KV cache transfer across nodes under confidential computing.
    """
    t_prefill_us = (2.0 * prompt_len * model.active_params_b * 1e9 / model.tp_degree) / (
        gpu.fp8_tflops_eff * 1e6
    ) * (1.0 + gpu.internal_tee_tax)

    kv_bytes = prompt_len * (
        model.kv_bytes_per_tok_qenckv if use_qenckv else model.kv_bytes_per_tok_bf16
    )
    t_xfer_us = transfer_time_us(kv_bytes, 4 * 1024 * 1024, nic.enc_gbs, nic.fix_us)

    if pipelined:
        t_ttft_us = double_buffered_makespan_us(t_prefill_us, t_xfer_us, k_chunks=k_chunks)
    else:
        t_ttft_us = t_prefill_us + t_xfer_us

    return {
        "kv_gb": kv_bytes / 1e9,
        "t_prefill_ms": t_prefill_us / 1000.0,
        "t_xfer_ms": t_xfer_us / 1000.0,
        "t_ttft_ms": t_ttft_us / 1000.0,
        "ttft_overhead_pct": ((t_ttft_us - t_prefill_us) / t_prefill_us) * 100.0,
    }


# =============================================================================
# 5. Dead End #3: RNS-CKKS FHE vs Hardware TEE for 70B LLM Decode
# =============================================================================

def simulate_fhe_vs_tee_70b_decode(
    tee_step_ms: float,
    model: ModelProfile = LLAMA_70B,
) -> Dict[str, float]:
    """
    Analytical lower bound for GPU-accelerated RNS-CKKS FHE full 70B LLM decode:
      - 80 layers x 3 bootstrappings/layer = 240 bootstrappings/token @ 100 ms each (24,000 ms)
      - Homomorphic linear projections + polynomial SiLU/Softmax/RMSNorm (~211,800 ms)
      - Total >= 235,800 ms/token (>50,000x slower than B200 TEE, >22,000x slower than H100 TEE).
    """
    n_bootstraps_per_tok = 3 * model.n_layers
    t_bootstrap_ms = n_bootstraps_per_tok * 100.0
    t_homomorphic_gemm_ms = (2.0 * model.active_params_b * 1e9 * 1500.0) / (1e12) * 1000.0
    t_fhe_ms = t_bootstrap_ms + t_homomorphic_gemm_ms
    slowdown_x = t_fhe_ms / tee_step_ms
    return {
        "tee_ms_per_tok": tee_step_ms,
        "fhe_bootstrap_ms": t_bootstrap_ms,
        "fhe_gemm_ms": t_homomorphic_gemm_ms,
        "fhe_ms_per_tok": t_fhe_ms,
        "fhe_slowdown_x": slowdown_x,
    }


# =============================================================================
# 6. Dead End #4 vs Session-Cached Multi-Tenant LoRA Swaps in TEE
# =============================================================================

def simulate_multitenant_lora_swap(
    gpu: GpuTeeProfile,
    adapter_mb: float = 64.0,
    n_layers: int = 80,
    session_requests: int = 64,
    remote_attest_ms: float = 15.0,
    merkle_replay_ms: float = 1.8,
    base_request_ms: float = 25.0,
) -> Dict[str, float]:
    """
    Compares naive per-request LoRA remote attestation + uncoalesced per-layer encrypted
    swap against Session-Cached Attestation + Coalesced Double-Buffered LoRA Preload.
    """
    adapter_bytes = int(adapter_mb * 1024 * 1024)
    per_layer_bytes = adapter_bytes // n_layers

    t_dma_naive_ms = transfer_time_us(
        adapter_bytes, per_layer_bytes, gpu.pcie_tee_gbs, gpu.pcie_tee_fix_us
    ) / 1000.0
    naive_swap_overhead_ms = remote_attest_ms + merkle_replay_ms + t_dma_naive_ms
    naive_total_ms = base_request_ms + naive_swap_overhead_ms

    t_dma_coal_ms = transfer_time_us(
        adapter_bytes, 4 * 1024 * 1024, gpu.pcie_tee_gbs, gpu.pcie_tee_fix_us
    ) / 1000.0
    amort_attest_ms = remote_attest_ms / session_requests
    exposed_dma_ms = max(0.0, t_dma_coal_ms - base_request_ms) + (
        min(t_dma_coal_ms, base_request_ms) / 8.0
    )
    opt_swap_overhead_ms = amort_attest_ms + 0.02 + exposed_dma_ms
    opt_total_ms = base_request_ms + opt_swap_overhead_ms

    return {
        "base_request_ms": base_request_ms,
        "naive_swap_overhead_ms": naive_swap_overhead_ms,
        "naive_overhead_pct": (naive_swap_overhead_ms / base_request_ms) * 100.0,
        "naive_total_ms": naive_total_ms,
        "opt_swap_overhead_ms": opt_swap_overhead_ms,
        "opt_overhead_pct": (opt_swap_overhead_ms / base_request_ms) * 100.0,
        "opt_total_ms": opt_total_ms,
        "speedup_x": naive_total_ms / opt_total_ms,
    }


# =============================================================================
# 7. Real NumPy Q-EncKV Quantization + Replay-Protected AEAD Implementation
# =============================================================================

class AuthenticationError(ValueError):
    """Raised when AEAD GMAC/HMAC tag verification fails (tampering or wrong AAD)."""


class ReplayError(ValueError):
    """Raised when a stale or replayed epoch counter is presented."""


@dataclass
class EncryptedKvPage:
    tenant_id: int
    seq_id: int
    layer_id: int
    page_idx: int
    epoch: int
    shape: Tuple[int, int]
    group_size: int
    outlier_indices: np.ndarray    # uint16 indices of FP16 outlier channels
    ciphertext: bytes              # Encrypted quantized payload + scales + outlier FP16 values
    tag: bytes                     # 16-byte (128-bit) AEAD authentication tag
    orig_bf16_bytes: int


def _aad_bytes(tenant_id: int, seq_id: int, layer_id: int, page_idx: int, epoch: int) -> bytes:
    return struct.pack(">QQQQQ", tenant_id, seq_id, layer_id, page_idx, epoch)


def _keystream(key: bytes, nonce: bytes, length: int) -> bytes:
    out = bytearray()
    ctr = 0
    while len(out) < length:
        block = hashlib.sha256(key + nonce + struct.pack(">Q", ctr)).digest()
        out.extend(block)
        ctr += 1
    return bytes(out[:length])


def _xor_bytes(data: bytes, mask: bytes) -> bytes:
    a = np.frombuffer(data, dtype=np.uint8)
    b = np.frombuffer(mask, dtype=np.uint8)
    return np.bitwise_xor(a, b).tobytes()


def q_enckv_pack_and_encrypt(
    kv_page: np.ndarray,
    key: bytes,
    tenant_id: int,
    seq_id: int,
    layer_id: int,
    page_idx: int,
    epoch: int,
    group_size: int = 64,
    outlier_frac: float = 0.01,
) -> EncryptedKvPage:
    """
    Compresses a 2D KV page `(tokens, dim)` inside the GPU TEE using per-group INT4
    + top-`outlier_frac` FP16 outlier channel preservation, then encrypts and
    authenticates with 128-bit MAC bound to `(tenant_id, seq_id, layer_id, page_idx, epoch)`.
    """
    assert kv_page.ndim == 2
    n_tok, dim = kv_page.shape
    assert dim % group_size == 0

    x = kv_page.astype(np.float32)

    n_outliers = max(1, int(round(dim * outlier_frac))) if outlier_frac > 0.0 else 0
    if n_outliers > 0:
        col_max = np.max(np.abs(x), axis=0)
        outlier_idx = np.sort(np.argpartition(col_max, -n_outliers)[-n_outliers:]).astype(np.uint16)
        outlier_fp16 = x[:, outlier_idx].astype(np.float16)
        x_clean = x.copy()
        x_clean[:, outlier_idx] = 0.0
    else:
        outlier_idx = np.zeros(0, dtype=np.uint16)
        outlier_fp16 = np.zeros((n_tok, 0), dtype=np.float16)
        x_clean = x

    x_grp = x_clean.reshape(n_tok, dim // group_size, group_size)
    scales = np.max(np.abs(x_grp), axis=-1, keepdims=True) / 7.0
    scales = np.where(scales == 0.0, 1.0, scales).astype(np.float16)
    q_int8 = np.clip(np.round(x_grp / scales.astype(np.float32)), -7, 7).astype(np.int8)

    q_u4 = (q_int8.reshape(-1) + 8).astype(np.uint8)
    packed_q = ((q_u4[0::2] << 4) | q_u4[1::2]).tobytes()

    plaintext = packed_q + scales.tobytes() + outlier_fp16.tobytes()

    aad = _aad_bytes(tenant_id, seq_id, layer_id, page_idx, epoch)
    nonce = hashlib.sha256(b"QEncKV-Nonce" + aad).digest()[:12]
    ks = _keystream(key, nonce, len(plaintext))
    ciphertext = _xor_bytes(plaintext, ks)
    tag = hmac.new(key, aad + ciphertext, hashlib.sha256).digest()[:16]

    return EncryptedKvPage(
        tenant_id=tenant_id,
        seq_id=seq_id,
        layer_id=layer_id,
        page_idx=page_idx,
        epoch=epoch,
        shape=(n_tok, dim),
        group_size=group_size,
        outlier_indices=outlier_idx,
        ciphertext=ciphertext,
        tag=tag,
        orig_bf16_bytes=n_tok * dim * 2,
    )


class ReplayGuard:
    """Monotonic per-(tenant, seq, layer, page) epoch tracker inside GPU TEE."""

    def __init__(self) -> None:
        self._last_epoch: Dict[Tuple[int, int, int, int], int] = {}

    def verify_and_advance(self, tenant_id: int, seq_id: int, layer_id: int, page_idx: int, epoch: int) -> None:
        slot = (tenant_id, seq_id, layer_id, page_idx)
        prev = self._last_epoch.get(slot, -1)
        if epoch <= prev:
            raise ReplayError(f"Replay detected on slot {slot}: epoch {epoch} <= last {prev}")
        self._last_epoch[slot] = epoch


def q_enckv_decrypt_and_unpack(
    enc: EncryptedKvPage,
    key: bytes,
    expected_tenant_id: int,
    expected_seq_id: int,
    expected_layer_id: int,
    expected_page_idx: int,
    replay_guard: ReplayGuard | None = None,
) -> np.ndarray:
    """
    Verifies 128-bit AEAD tag against expected AAD + monotonic epoch replay guard,
    decrypts, and reconstructs FP32 KV page.
    """
    aad = _aad_bytes(
        expected_tenant_id, expected_seq_id, expected_layer_id, expected_page_idx, enc.epoch
    )
    expected_tag = hmac.new(key, aad + enc.ciphertext, hashlib.sha256).digest()[:16]
    if not hmac.compare_digest(expected_tag, enc.tag):
        raise AuthenticationError("AEAD tag mismatch: ciphertext tampered or AAD mismatch")

    if replay_guard is not None:
        replay_guard.verify_and_advance(
            expected_tenant_id, expected_seq_id, expected_layer_id, expected_page_idx, enc.epoch
        )

    nonce = hashlib.sha256(b"QEncKV-Nonce" + aad).digest()[:12]
    ks = _keystream(key, nonce, len(enc.ciphertext))
    plaintext = _xor_bytes(enc.ciphertext, ks)

    n_tok, dim = enc.shape
    n_packed = (n_tok * dim) // 2
    n_scales_bytes = n_tok * (dim // enc.group_size) * 2

    packed_q = np.frombuffer(plaintext[:n_packed], dtype=np.uint8)
    scales = np.frombuffer(
        plaintext[n_packed : n_packed + n_scales_bytes], dtype=np.float16
    ).reshape(n_tok, dim // enc.group_size, 1)
    outlier_fp16 = np.frombuffer(
        plaintext[n_packed + n_scales_bytes :], dtype=np.float16
    ).reshape(n_tok, len(enc.outlier_indices))

    hi = ((packed_q >> 4) & 0x0F).astype(np.int8) - 8
    lo = (packed_q & 0x0F).astype(np.int8) - 8
    q_int8 = np.empty(n_tok * dim, dtype=np.int8)
    q_int8[0::2] = hi
    q_int8[1::2] = lo

    x_rec = (q_int8.reshape(n_tok, dim // enc.group_size, enc.group_size) * scales.astype(np.float32)).reshape(
        n_tok, dim
    )
    if len(enc.outlier_indices) > 0:
        x_rec[:, enc.outlier_indices] = outlier_fp16.astype(np.float32)
    return x_rec


def _attention_cosine_sim(q: np.ndarray, k_true: np.ndarray, k_rec: np.ndarray, v: np.ndarray) -> float:
    scale = 1.0 / math.sqrt(q.shape[-1])
    def _attn(k: np.ndarray) -> np.ndarray:
        logits = (q @ k.T) * scale
        logits -= np.max(logits, axis=-1, keepdims=True)
        w = np.exp(logits)
        w /= np.sum(w, axis=-1, keepdims=True)
        return w @ v
    o_true = _attn(k_true)
    o_rec = _attn(k_rec)
    return float(np.sum(o_true * o_rec) / (np.linalg.norm(o_true) * np.linalg.norm(o_rec)))


def run_qenckv_accuracy_and_security_suite(seed: int = 42) -> Dict[str, float]:
    """
    Empirically tests Q-EncKV on:
      (a) Standard Gaussian KV page (64 tokens x 1024 dim)
      (b) Adversarial +/- 12 sigma heavy-outlier KV page (outlier-preserved vs naive INT4)
      (c) Downstream attention-output cosine similarity
      (d) Cryptographic tampering: bit-flip, cross-tenant splice, page swap, epoch replay
    """
    rng = np.random.default_rng(seed)
    key = hashlib.sha256(b"tee-session-master-key-seed-42").digest()

    kv_norm = rng.standard_normal((64, 1024)).astype(np.float32)
    enc_norm = q_enckv_pack_and_encrypt(kv_norm, key, 101, 7, 12, 3, epoch=1, group_size=64, outlier_frac=0.01)
    guard = ReplayGuard()
    rec_norm = q_enckv_decrypt_and_unpack(enc_norm, key, 101, 7, 12, 3, replay_guard=guard)
    rel_l2_norm = float(np.linalg.norm(kv_norm - rec_norm) / np.linalg.norm(kv_norm))
    total_enc_bytes = len(enc_norm.ciphertext) + len(enc_norm.tag) + len(enc_norm.outlier_indices) * 2
    compression_ratio = enc_norm.orig_bf16_bytes / total_enc_bytes

    # Adversarial +/- 12 sigma outlier KV page (8 outlier channels)
    kv_out = rng.standard_normal((64, 1024)).astype(np.float32)
    outlier_cols = rng.choice(1024, size=8, replace=False)
    kv_out[:, outlier_cols] *= 12.0

    enc_out_prot = q_enckv_pack_and_encrypt(kv_out, key, 101, 7, 12, 4, epoch=1, group_size=64, outlier_frac=0.01)
    rec_out_prot = q_enckv_decrypt_and_unpack(enc_out_prot, key, 101, 7, 12, 4)
    rel_l2_outlier_protected = float(np.linalg.norm(kv_out - rec_out_prot) / np.linalg.norm(kv_out))

    enc_out_naive = q_enckv_pack_and_encrypt(kv_out, key, 101, 7, 12, 5, epoch=1, group_size=64, outlier_frac=0.0)
    rec_out_naive = q_enckv_decrypt_and_unpack(enc_out_naive, key, 101, 7, 12, 5)
    rel_l2_outlier_naive = float(np.linalg.norm(kv_out - rec_out_naive) / np.linalg.norm(kv_out))

    q_vec = rng.standard_normal((16, 1024)).astype(np.float32)
    v_mat = rng.standard_normal((64, 1024)).astype(np.float32)
    attn_cos_protected = _attention_cosine_sim(q_vec, kv_out, rec_out_prot, v_mat)
    attn_cos_naive = _attention_cosine_sim(q_vec, kv_out, rec_out_naive, v_mat)

    # Security checks (all 4 must raise!)
    attacks_rejected = 0
    flipped = bytearray(enc_norm.ciphertext)
    flipped[0] ^= 0x01
    bad_enc = EncryptedKvPage(**{**enc_norm.__dict__, "ciphertext": bytes(flipped)})
    try:
        q_enckv_decrypt_and_unpack(bad_enc, key, 101, 7, 12, 3)
    except AuthenticationError:
        attacks_rejected += 1

    try:
        q_enckv_decrypt_and_unpack(enc_norm, key, 202, 7, 12, 3)
    except AuthenticationError:
        attacks_rejected += 1

    try:
        q_enckv_decrypt_and_unpack(enc_norm, key, 101, 7, 12, 4)
    except AuthenticationError:
        attacks_rejected += 1

    try:
        q_enckv_decrypt_and_unpack(enc_norm, key, 101, 7, 12, 3, replay_guard=guard)
    except ReplayError:
        attacks_rejected += 1

    return {
        "compression_ratio": compression_ratio,
        "rel_l2_norm": rel_l2_norm,
        "rel_l2_outlier_protected": rel_l2_outlier_protected,
        "rel_l2_outlier_naive": rel_l2_outlier_naive,
        "attn_cos_outlier_protected": attn_cos_protected,
        "attn_cos_outlier_naive": attn_cos_naive,
        "attacks_rejected": attacks_rejected,
        "attacks_total": 4,
    }


def run_all_benchmarks() -> Dict[str, Dict[str, float]]:
    """Runs the complete deterministic benchmark suite and returns structured metrics."""
    results: Dict[str, Dict[str, float]] = {}

    for gpu_key, gpu in [("h100", H100_CC), ("b200", B200_TEEIO)]:
        for m_key, model in [("70b", LLAMA_70B), ("671b", DEEPSEEK_671B)]:
            plain_bf16 = simulate_decode_step(gpu, model, mode="plaintext_bf16")
            plain_qkv = simulate_decode_step(gpu, model, mode="plaintext_qkv")
            naive_4k = simulate_decode_step(gpu, model, mode="naive_4kb_uncoalesced")
            block_bf16 = simulate_decode_step(gpu, model, mode="blocking_tee_bf16")
            pipe_bf16 = simulate_decode_step(gpu, model, mode="coalesced_pipe_bf16")
            pipe_qenc = simulate_decode_step(gpu, model, mode="coalesced_pipe_qenckv")

            def ovh_pct(res: Dict[str, float], base: Dict[str, float]) -> float:
                return ((res["t_total_ms"] - base["t_total_ms"]) / base["t_total_ms"]) * 100.0

            results[f"decode_{gpu_key}_{m_key}"] = {
                "plain_bf16_ms": plain_bf16["t_total_ms"],
                "plain_qkv_ms": plain_qkv["t_total_ms"],
                "naive_4kb_ms": naive_4k["t_total_ms"],
                "naive_4kb_blowup_x": naive_4k["t_total_ms"] / plain_bf16["t_total_ms"],
                "naive_4kb_pcie_blowup_x": naive_4k["t_pcie_us"] / max(1e-9, pipe_bf16["t_pcie_us"]),
                "blocking_bf16_ms": block_bf16["t_total_ms"],
                "blocking_bf16_ovh_pct": ovh_pct(block_bf16, plain_bf16),
                "pipe_bf16_ms": pipe_bf16["t_total_ms"],
                "pipe_bf16_ovh_pct": ovh_pct(pipe_bf16, plain_bf16),
                "pipe_qenckv_ms": pipe_qenc["t_total_ms"],
                "pipe_qenckv_ovh_vs_plain_qkv_pct": ovh_pct(pipe_qenc, plain_qkv),
                "pipe_qenckv_ovh_vs_plain_bf16_pct": ovh_pct(pipe_qenc, plain_bf16),
            }

    for gpu_key, gpu in [("h100", H100_CC), ("b200", B200_TEEIO)]:
        for m_key, model in [("70b", LLAMA_70B), ("671b", DEEPSEEK_671B)]:
            plain = simulate_training_step(gpu, model, mode="plaintext_baseline")
            block = simulate_training_step(gpu, model, mode="blocking_tee")
            pipe = simulate_training_step(gpu, model, mode="coalesced_pipe_tee")
            results[f"train_{gpu_key}_{m_key}"] = {
                "plain_ms": plain["t_total_ms"],
                "blocking_ms": block["t_total_ms"],
                "blocking_ovh_pct": ((block["t_total_ms"] - plain["t_total_ms"]) / plain["t_total_ms"]) * 100.0,
                "pipe_ms": pipe["t_total_ms"],
                "pipe_ovh_pct": ((pipe["t_total_ms"] - plain["t_total_ms"]) / plain["t_total_ms"]) * 100.0,
            }

    results["pd_100g_gqa_bf16_block"] = simulate_disaggregated_pd_transfer(
        H100_CC, LLAMA_70B, NIC_100G_SW_ENC, prompt_len=16384, use_qenckv=False, pipelined=False
    )
    results["pd_100g_gqa_qenckv_pipe"] = simulate_disaggregated_pd_transfer(
        H100_CC, LLAMA_70B, NIC_100G_SW_ENC, prompt_len=16384, use_qenckv=True, pipelined=True
    )
    results["pd_400g_gqa_qenckv_pipe"] = simulate_disaggregated_pd_transfer(
        B200_TEEIO, LLAMA_70B, NIC_400G_HW_ENC, prompt_len=16384, use_qenckv=True, pipelined=True
    )
    results["pd_100g_mla_qenckv_pipe"] = simulate_disaggregated_pd_transfer(
        H100_CC, DEEPSEEK_671B, NIC_100G_SW_ENC, prompt_len=16384, use_qenckv=True, pipelined=True
    )

    results["fhe_vs_tee_70b"] = simulate_fhe_vs_tee_70b_decode(
        tee_step_ms=results["decode_b200_70b"]["pipe_qenckv_ms"]
    )
    results["fhe_vs_tee_70b_h100"] = simulate_fhe_vs_tee_70b_decode(
        tee_step_ms=results["decode_h100_70b"]["pipe_qenckv_ms"]
    )

    results["lora_swap_h100"] = simulate_multitenant_lora_swap(H100_CC)
    results["lora_swap_b200"] = simulate_multitenant_lora_swap(B200_TEEIO)

    results["qenckv_crypto"] = run_qenckv_accuracy_and_security_suite(seed=42)

    results["slab_sizes"] = {
        "h100_b_star_5pct_bytes": float(optimal_coalescing_slab_bytes(H100_CC.pcie_tee_fix_us, H100_CC.pcie_tee_gbs, 0.05)),
        "b200_b_star_5pct_bytes": float(optimal_coalescing_slab_bytes(B200_TEEIO.pcie_tee_fix_us, B200_TEEIO.pcie_tee_gbs, 0.05)),
    }

    return results


if __name__ == "__main__":
    import json
    print(json.dumps(run_all_benchmarks(), indent=2))
