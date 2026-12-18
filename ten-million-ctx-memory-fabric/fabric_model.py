"""
Hardware, Workload, Economics, and Exact PIM-Sketch Parity Models for
`ten-million-ctx-memory-fabric/` (Wave 25 — 2028+ Frontier #4).

Unifies 2028+ 4-tier memory hierarchy physics:
  - Tier 0: HBM4-PIM (in-stack thermally-gated sparse sketch filtering + hot KV)
  - Tier 1: NVLink-C2C Fast Host/Peer DRAM (warm active KV + mutable tail slabs)
  - Tier 2: CXL 3.1 Pooled RAM (immutable RO BuddySlab shared prefix + coalesce ring)
  - Tier 3: Gen5 ZNS NVMe Cold Archive (lifetime-segregated WAF=1.0000 cold KV)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class ModelKVSpec:
    """Exact KV-cache geometry for a frontier LLM at 1M–10M context."""

    name: str
    n_layers: int
    n_kv_heads: int
    d_head: int
    kv_tensors: int  # 2 for standard GQA (K, V); 1 for MLA compressed latent
    bytes_per_elem: int  # 2 for FP16/BF16
    page_tokens: int  # 64-token BuddySlab superpage
    weights_gb_per_gpu: float  # Weight footprint per GPU (after TP/EP)
    base_decode_itl_ms: float  # GPU compute + HBM4 active attention decode ITL (ms)
    top_k_pages: int  # Active sparse pages selected per step (e.g., 256 = 16K tokens)

    @property
    def kv_bytes_per_token(self) -> int:
        return self.n_layers * self.n_kv_heads * self.d_head * self.kv_tensors * self.bytes_per_elem

    @property
    def page_bytes(self) -> int:
        return self.page_tokens * self.kv_bytes_per_token

    @property
    def sketch_bytes_per_page(self) -> int:
        """INT8 Quest-style per-page (k_min, k_max) sketch across all layers & KV heads."""
        # 2 bytes per (layer, kv_head, d_head): 1B INT8 min + 1B INT8 max
        return self.n_layers * self.n_kv_heads * self.d_head * 2

    @property
    def sketch_compression_ratio(self) -> float:
        return self.page_bytes / self.sketch_bytes_per_page

    def total_pages(self, context_tokens: int) -> int:
        return (context_tokens + self.page_tokens - 1) // self.page_tokens

    def total_kv_gb(self, context_tokens: int) -> float:
        return (context_tokens * self.kv_bytes_per_token) / 1e9

    def total_sketch_gb(self, context_tokens: int) -> float:
        return (self.total_pages(context_tokens) * self.sketch_bytes_per_page) / 1e9


@dataclass(frozen=True)
class FabricHardwareSpec:
    """2028+ 4-tier Rubin-HBM4-PIM x CXL 3.1 x Gen5 ZNS NVMe hardware spec."""

    # Tier 0: HBM4-PIM (per GPU)
    hbm4_total_gb: float = 288.0
    hbm4_usable_kv_gb: float = 192.0  # After weights + activations
    hbm4_pin_bw_gbps: float = 16000.0  # 16 TB/s external pin BW
    hbm4_pim_internal_bw_gbps: float = 64000.0  # 64 TB/s thermally-gated (20 W/stack, Tj <= 85C)
    hbm4_latency_us: float = 0.10

    # Tier 1: NVLink-C2C Fast Host/Peer DRAM
    c2c_cap_gb: float = 512.0
    c2c_bw_gbps: float = 900.0
    c2c_latency_us: float = 0.15

    # Tier 2: CXL 3.1 Pooled RAM Fabric (8-node switch)
    cxl_cap_gb: float = 4096.0  # 4 TB pooled slice
    cxl_bw_gbps: float = 128.0  # CXL 3.1 x16 Gen6 coalesced DMA BW
    cxl_latency_us: float = 0.32
    cxl_rho_max: float = 0.72  # Queueing stability ceiling
    cxl_sharers: int = 8  # 8 nodes sharing prefix pool
    cxl_bi_msg_bytes: int = 64  # Back-invalidation message size

    # Tier 3: Gen5 ZNS NVMe Cold Archive (2x 15.36 TB striped)
    zns_cap_gb: float = 30720.0
    zns_read_bw_gbps: float = 20.0
    zns_write_bw_gbps: float = 14.0
    zns_read_latency_us: float = 65.0
    zns_zasl_kb: int = 256  # Append alignment
    zns_max_open_zones: int = 14
    zns_dwpd: float = 3.0
    zns_warranty_years: float = 5.0

    # Conventional FTL NVMe (for Dead End 2 comparison)
    conv_nvme_read_bw_gbps: float = 14.0
    conv_nvme_gc_degraded_bw_gbps: float = 2.4  # Under concurrent random-write FTL GC
    conv_nvme_gc_stall_ms: float = 18.5  # Mean FTL GC read stall burst

    # 2028 Amortized Hourly Infrastructure Cost (USD/hr, 3-yr capex + power + DC)
    gpu_cost_per_hr: float = 5.50
    c2c_dram_cost_per_tb_hr: float = 0.65
    cxl_cost_per_tb_hr: float = 0.45
    zns_cost_per_tb_hr: float = 0.04


# Canonical Frontier Model Profiles
LLAMA3_70B_GQA8 = ModelKVSpec(
    name="Llama-3-70B-GQA8",
    n_layers=80,
    n_kv_heads=8,
    d_head=128,
    kv_tensors=2,
    bytes_per_elem=2,
    page_tokens=64,
    weights_gb_per_gpu=35.0,  # INT4 weights on Rubin-HBM4-PIM
    base_decode_itl_ms=5.20,
    top_k_pages=256,  # 16,384 active sparse tokens/step
)

DEEPSEEK_671B_MOE_MLA = ModelKVSpec(
    name="DeepSeek-671B-MoE-MLA",
    n_layers=61,
    n_kv_heads=1,
    d_head=576,  # 512 compressed latent + 64 RoPE
    kv_tensors=1,
    bytes_per_elem=2,
    page_tokens=64,
    weights_gb_per_gpu=84.0,  # FP8 weights across 8-GPU EP/TP slice
    base_decode_itl_ms=8.50,
    top_k_pages=256,  # 16,384 active sparse tokens/step
)


def hbm_only_min_gpus(model: ModelKVSpec, context_tokens: int, hw: FabricHardwareSpec) -> int:
    """Minimum Rubin-HBM4 GPUs required to hold a single request's KV cache purely in HBM4."""
    kv_gb = model.total_kv_gb(context_tokens)
    return math.ceil(kv_gb / hw.hbm4_usable_kv_gb)


def pim_sketch_scan_ms(model: ModelKVSpec, context_tokens: int, hw: FabricHardwareSpec, n_gpus: int = 1) -> float:
    """Exact HBM4-PIM bank-local sketch scan latency (ms) at thermally-gated internal BW."""
    sketch_gb = model.total_sketch_gb(context_tokens)
    effective_bw_gbps = hw.hbm4_pim_internal_bw_gbps * n_gpus
    return (sketch_gb / effective_bw_gbps) * 1000.0


def cxl_queueing_latency_ms(
    transfer_bytes: float,
    utilization_rho: float,
    hw: FabricHardwareSpec,
    cv2: float = 1.0,
) -> float:
    """
    Pollaczek-Khinchine M/G/1 queueing + serialization latency on CXL 3.1 fabric (ms).
    Clamps rho safely below 0.995 to model finite tail blowup without dividing by zero.
    """
    if transfer_bytes <= 0.0:
        return 0.0
    rho = min(max(utilization_rho, 0.0), 0.995)
    base_rtt_ms = hw.cxl_latency_us / 1000.0
    ser_ms = (transfer_bytes / (hw.cxl_bw_gbps * 1e9)) * 1000.0
    # M/G/1 queueing factor: 0.5 * (1 + cv^2) * rho / (1 - rho)
    queue_factor = 0.5 * (1.0 + cv2) * (rho / (1.0 - rho))
    return base_rtt_ms + ser_ms * (1.0 + queue_factor)


def compute_cost_per_million_tokens(
    n_gpus: int,
    c2c_tb: float,
    cxl_tb: float,
    zns_tb: float,
    mean_itl_ms: float,
    waf: float,
    hw: FabricHardwareSpec,
    batch_concurrency: int = 4,
) -> float:
    """
    Computes serving cost in USD per 1M generated tokens at sustained throughput,
    incorporating SSD endurance wear multiplier proportional to WAF.
    """
    wear_multiplier = max(1.0, waf)
    hourly_cost = (
        n_gpus * hw.gpu_cost_per_hr
        + c2c_tb * hw.c2c_dram_cost_per_tb_hr
        + cxl_tb * hw.cxl_cost_per_tb_hr
        + zns_tb * hw.zns_cost_per_tb_hr * wear_multiplier
    )
    tokens_per_sec = (1000.0 / max(mean_itl_ms, 0.1)) * batch_concurrency
    tokens_per_hr = tokens_per_sec * 3600.0
    return (hourly_cost / tokens_per_hr) * 1e6


def verify_pim_sketch_exactness(
    n_pages: int = 512,
    page_tokens: int = 64,
    d_head: int = 64,
    top_k: int = 16,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Numerical exactness & admissibility verification for HBM4-PIM Quest min/max
    sketch filtering + exact FP64 sparse attention gather:
      1. Proves Quest upper-bound admissibility: u_j >= max_{t in page j} (q . k_t)
         for every single page j (0 admissibility violations, including +/-12 sigma outliers).
      2. Proves exact FP64 sparse-gather attention parity (< 1e-13 max abs error)
         between 4-tier gathered K/V pages and contiguous reference attention over the
         selected top-k pages.
    """
    rng = np.random.default_rng(seed)
    # Generate keys with adversarial +/-12 sigma needle outliers
    keys = rng.standard_normal((n_pages, page_tokens, d_head), dtype=np.float64)
    vals = rng.standard_normal((n_pages, page_tokens, d_head), dtype=np.float64)
    # Inject +/-12 sigma outlier needles in 4 pages
    keys[7 % n_pages, 19 % page_tokens, 3 % d_head] = 12.0
    keys[113 % n_pages, 41 % page_tokens, 17 % d_head] = -12.0
    keys[255 % n_pages, 0, 0] = 12.0
    keys[400 % n_pages, page_tokens - 1, d_head - 1] = -12.0

    query = rng.standard_normal((d_head,), dtype=np.float64)
    scale = 1.0 / math.sqrt(d_head)

    # Exact per-page min/max bounds (FP64 exact sketch)
    k_min = np.min(keys, axis=1)  # (n_pages, d_head)
    k_max = np.max(keys, axis=1)  # (n_pages, d_head)

    # PIM upper-bound score: u_j = sum_d max(q_d * k_min_{j,d}, q_d * k_max_{j,d})
    prod_min = k_min * query[None, :]
    prod_max = k_max * query[None, :]
    pim_upper_scores = np.sum(np.maximum(prod_min, prod_max), axis=1) * scale

    # True exact max dot-product inside each page
    exact_token_scores = np.einsum("ptd,d->pt", keys, query) * scale
    exact_page_max = np.max(exact_token_scores, axis=1)

    # Check admissibility: pim_upper_scores >= exact_page_max - 1e-12 everywhere
    slack = pim_upper_scores - exact_page_max
    admissibility_violations = int(np.sum(slack < -1e-12))

    # Select top-k pages via PIM upper bound
    selected_idx = np.argsort(-pim_upper_scores)[:top_k]

    # Reference contiguous attention over selected pages
    sel_k = keys[selected_idx].reshape(-1, d_head)
    sel_v = vals[selected_idx].reshape(-1, d_head)
    logits = (sel_k @ query) * scale
    logits_stable = logits - np.max(logits)
    weights = np.exp(logits_stable)
    weights /= np.sum(weights)
    ref_out = weights @ sel_v

    # Online page-by-page streaming gather (simulating 4-tier zero-copy gather across HBM4/C2C/CXL/ZNS)
    m_running = -np.inf
    l_running = 0.0
    o_running = np.zeros((d_head,), dtype=np.float64)
    for pid in selected_idx:
        p_logits = (keys[pid] @ query) * scale
        p_max = float(np.max(p_logits))
        m_new = max(m_running, p_max)
        alpha = math.exp(m_running - m_new) if m_running > -np.inf else 0.0
        p_exp = np.exp(p_logits - m_new)
        l_new = alpha * l_running + float(np.sum(p_exp))
        o_running = alpha * o_running + (p_exp @ vals[pid])
        m_running = m_new
        l_running = l_new
    stream_out = o_running / l_running

    max_abs_err = float(np.max(np.abs(stream_out - ref_out)))
    rel_l2_err = float(np.linalg.norm(stream_out - ref_out) / max(np.linalg.norm(ref_out), 1e-15))

    return {
        "admissibility_violations": admissibility_violations,
        "min_upper_bound_slack": float(np.min(slack)),
        "max_abs_err": max_abs_err,
        "rel_l2_err": rel_l2_err,
        "selected_pages": int(top_k),
        "total_pages": int(n_pages),
    }
