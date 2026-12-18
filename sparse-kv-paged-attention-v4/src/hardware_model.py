"""Hardware HBM3/HBM3e burst, TLB/L2/SMEM page-table model, and Exact-PageSize-Opt solver."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class GPUProfile:
    name: str
    hbm_bw_tbs: float          # Peak HBM bandwidth (TB/s)
    smem_per_sm_kib: float     # Shared memory per SM (KiB)
    l2_cache_mib: float        # L2 cache capacity (MiB)
    num_sms: int               # Streaming Multiprocessors
    burst_setup_bytes: float   # Equivalent HBM/TMA burst-setup penalty per non-contiguous page gather (bytes)
    pte_bytes: int = 4         # Page-table entry size (int32 physical block ID)
    radix_meta_bytes: int = 8  # Radix hash / sparse bitmask metadata per block (bytes)


H100_SXM5 = GPUProfile(
    name="H100-SXM5",
    hbm_bw_tbs=3.35,
    smem_per_sm_kib=228.0,
    l2_cache_mib=50.0,
    num_sms=132,
    burst_setup_bytes=2048.0,   # 2.0 KiB effective TMA + HBM3 row-buffer setup per independent page gather
)

B200_SXM = GPUProfile(
    name="B200-SXM",
    hbm_bw_tbs=8.00,
    smem_per_sm_kib=256.0,
    l2_cache_mib=96.0,
    num_sms=148,
    burst_setup_bytes=3072.0,   # 3.0 KiB effective TMA + HBM3e higher bandwidth-delay product
)

GPU_PROFILES: Dict[str, GPUProfile] = {
    "H100-SXM5": H100_SXM5,
    "B200-SXM": B200_SXM,
}


@dataclass(frozen=True)
class KVModelConfig:
    """Llama-3-70B / Qwen-72B style GQA KV-cache geometry."""
    num_layers: int = 80
    num_kv_heads: int = 8
    head_dim: int = 128
    elem_bytes: int = 2  # BF16/FP16 = 2 bytes; FP8 = 1 byte

    @property
    def bytes_per_token_per_head_kv(self) -> int:
        """Bytes for K+V of 1 token in 1 KV head (2 * head_dim * elem_bytes = 512 B for BF16)."""
        return 2 * self.head_dim * self.elem_bytes

    @property
    def bytes_per_token_per_layer(self) -> int:
        """Bytes for K+V of 1 token across all KV heads in 1 layer (4,096 B for GQA-8 BF16)."""
        return self.num_kv_heads * self.bytes_per_token_per_head_kv

    @property
    def bytes_per_token_all_layers(self) -> int:
        """Bytes for K+V of 1 token across all layers (327,680 B = 320 KiB for 80L GQA-8 BF16)."""
        return self.num_layers * self.bytes_per_token_per_layer


DEFAULT_MODEL = KVModelConfig()


def single_page_burst_efficiency(page_tokens: int, gpu: GPUProfile, model: KVModelConfig = DEFAULT_MODEL) -> float:
    """Effective HBM3/HBM3e burst efficiency for gathering a contiguous page of `page_tokens` K+V tokens."""
    if page_tokens <= 0:
        raise ValueError("page_tokens must be positive")
    payload_bytes = float(page_tokens * model.bytes_per_token_per_head_kv)
    return payload_bytes / (payload_bytes + gpu.burst_setup_bytes)


def evaluate_page_table_and_hbm(
    seq_lengths: List[int],
    page_tokens_super: int,
    page_tokens_slab: int | None,
    gpu: GPUProfile,
    model: KVModelConfig = DEFAULT_MODEL,
    per_layer_sparse_pt: bool = True,
) -> Dict[str, float]:
    """Compute exact page-table SRAM/L2 footprint, PTE HBM traffic, and effective HBM3e bandwidth.

    If `page_tokens_slab` is None, evaluates single-tier fixed paging with `B_p = page_tokens_super`.
    If `page_tokens_slab` is provided, evaluates two-tier `BuddySlab(B_super, B_slab)`.
    """
    n_seq = len(seq_lengths)
    assert n_seq > 0
    total_live_tokens = sum(seq_lengths)
    max_len = max(seq_lengths)

    total_ptes = 0
    super_tokens_served = 0
    slab_tokens_served = 0
    num_super_fetches = 0
    num_slab_fetches = 0

    for L in seq_lengths:
        if page_tokens_slab is None:
            n_pages = (L + page_tokens_super - 1) // page_tokens_super
            total_ptes += n_pages
            super_tokens_served += L
            num_super_fetches += n_pages
        else:
            q = L // page_tokens_super
            rem = L % page_tokens_super
            s = (rem + page_tokens_slab - 1) // page_tokens_slab if rem > 0 else 0
            # Superpages use 1 PTE each; tail-slabs use 1 packed descriptor per slab
            total_ptes += q + s
            super_tokens_served += q * page_tokens_super
            slab_tokens_served += rem
            num_super_fetches += q
            num_slab_fetches += s

    # Per-CTA page-table working set for the longest sequence (K+V block IDs in SMEM)
    if page_tokens_slab is None:
        max_seq_ptes = (max_len + page_tokens_super - 1) // page_tokens_super
    else:
        max_seq_ptes = (max_len // page_tokens_super) + (
            ((max_len % page_tokens_super) + page_tokens_slab - 1) // page_tokens_slab
        )

    per_seq_pt_kib = (max_seq_ptes * gpu.pte_bytes) / 1024.0
    # Batch-wide page-table footprint across active sequences (shared across layers for dense,
    # or per-layer sparse index table when sparse block selection is active)
    layer_mult = model.num_layers if per_layer_sparse_pt else 1
    # For sparse per-layer indexing, each block needs 4B ID (or 2B compressed index); use pte_bytes=4B
    # For batch-wide L2 residency check, a single layer's active batch page table must stay in L2;
    # across all layers, total HBM PT footprint is layer_mult * single_layer_pt.
    single_layer_pt_mib = (total_ptes * gpu.pte_bytes) / (1024.0 * 1024.0)
    all_layers_pt_mib = single_layer_pt_mib * layer_mult

    # Does per-sequence PT fit inside 50% of SMEM budget (leaving room for Q/K/V tiles)?
    smem_pt_budget_kib = 0.5 * gpu.smem_per_sm_kib
    smem_spill_frac = max(0.0, (per_seq_pt_kib - smem_pt_budget_kib) / per_seq_pt_kib) if per_seq_pt_kib > 0 else 0.0

    # Does single-layer batch PT fit inside 25% of L2 cache (leaving room for KV/weights)?
    l2_pt_budget_mib = 0.25 * gpu.l2_cache_mib
    l2_spill_frac = max(0.0, (single_layer_pt_mib - l2_pt_budget_mib) / single_layer_pt_mib) if single_layer_pt_mib > 0 else 0.0

    # Effective HBM traffic per head (payload + burst setup + PTE HBM traffic on spill/cold fetch)
    s_tok = float(model.bytes_per_token_per_head_kv)
    useful_kv_bytes = total_live_tokens * s_tok
    burst_overhead_bytes = (num_super_fetches + num_slab_fetches) * gpu.burst_setup_bytes

    # Each PTE fetch on SMEM/L2 spill pulls a full 32B HBM3e sector per uncoalesced lookup (or 4B coalesced)
    # Coalesced PTE read = 4B/PTE; when overflowing SMEM+L2, pointer-chase adds cacheline miss amplification (32B)
    pte_bytes_per_entry = gpu.pte_bytes * (1.0 + 7.0 * (0.5 * smem_spill_frac + 0.5 * l2_spill_frac))
    # Plus extra HBM pointer-chase serialization penalty when page_tokens == 1 (random 512B reads)
    pte_hbm_bytes = total_ptes * pte_bytes_per_entry

    total_hbm_equiv_bytes = useful_kv_bytes + burst_overhead_bytes + pte_hbm_bytes
    eff_bw_frac = useful_kv_bytes / total_hbm_equiv_bytes
    eff_bw_tbs = eff_bw_frac * gpu.hbm_bw_tbs
    pte_traffic_pct = 100.0 * pte_hbm_bytes / useful_kv_bytes

    return {
        "total_ptes": float(total_ptes),
        "per_seq_pt_kib": per_seq_pt_kib,
        "single_layer_pt_mib": single_layer_pt_mib,
        "all_layers_pt_mib": all_layers_pt_mib,
        "smem_overflow": 1.0 if per_seq_pt_kib > smem_pt_budget_kib else 0.0,
        "l2_overflow": 1.0 if single_layer_pt_mib > l2_pt_budget_mib else 0.0,
        "pte_traffic_pct": pte_traffic_pct,
        "effective_bw_pct": 100.0 * eff_bw_frac,
        "effective_bw_tbs": eff_bw_tbs,
        "superpage_token_share_pct": 100.0 * super_tokens_served / total_live_tokens,
    }


@dataclass(frozen=True)
class OptimalPageSizeResult:
    alpha: float
    gamma: float
    b_star_continuous: float
    b_star_pow2: int
    am_gm_floor_cost: float
    single_tier_opt_cost: float
    buddyslab_cost: float
    buddyslab_beats_am_gm: bool
    buddyslab_savings_vs_opt_pct: float


def exact_pagesize_opt(
    mean_seq_len: float,
    gpu: GPUProfile,
    prefix_branch_weight: float = 0.0,
    model: KVModelConfig = DEFAULT_MODEL,
    b_super: int = 64,
    b_slab: int = 8,
    candidates: Tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256),
) -> OptimalPageSizeResult:
    """Novel Algorithm 2 (`Exact-PageSize-Opt`): Closed-form AM-GM optimal page size B_p*.

    Minimizes normalized total overhead:
        J(B_p) = alpha * B_p + gamma / B_p
    where:
        alpha = (1 + prefix_branch_weight) / (2 * mean_seq_len)   [expected internal + prefix-align waste]
        gamma = (burst_setup_bytes + pte_bytes) / bytes_per_token_per_head_kv  [burst + PTE overhead/page]

    By AM-GM, J(B_p) >= 2 * sqrt(alpha * gamma), with unique continuous optimum B_p* = sqrt(gamma / alpha).
    Over powers of two, the exact discrete minimizer satisfies:
        2^{k-1} * 2^k <= gamma / alpha <= 2^k * 2^{k+1}  (geometric-mean midpoint rule).
    """
    if mean_seq_len <= 0:
        raise ValueError("mean_seq_len must be positive")
    s_tok = float(model.bytes_per_token_per_head_kv)
    alpha = (1.0 + prefix_branch_weight) / (2.0 * mean_seq_len)
    gamma = (gpu.burst_setup_bytes + float(gpu.pte_bytes)) / s_tok

    b_star_cont = math.sqrt(gamma / alpha)
    am_gm_floor = 2.0 * math.sqrt(alpha * gamma)

    def single_cost(bp: int) -> float:
        return alpha * bp + gamma / bp

    # Exact discrete minimizer over power-of-two candidates
    b_star_pow2 = min(candidates, key=single_cost)
    opt_cost = single_cost(b_star_pow2)

    # Two-tier BuddySlab(b_super, b_slab) effective cost:
    # Fragmentation & prefix alignment scale with b_slab; bulk burst scales with b_super,
    # plus at most ~0.5 * (b_super / b_slab) tail-slab fetches amortized over mean_seq_len.
    expected_tail_slabs = min(mean_seq_len / b_slab, (b_super / (2.0 * b_slab)))
    bulk_frac = max(0.0, (mean_seq_len - 0.5 * b_super) / mean_seq_len)
    buddyslab_cost = alpha * b_slab + (bulk_frac * (gamma / b_super) + (expected_tail_slabs * gamma / mean_seq_len))
    # Ensure exact comparison against single-tier AM-GM floor
    beats_am_gm = buddyslab_cost < am_gm_floor
    savings_pct = 100.0 * (opt_cost - buddyslab_cost) / opt_cost

    return OptimalPageSizeResult(
        alpha=alpha,
        gamma=gamma,
        b_star_continuous=b_star_cont,
        b_star_pow2=b_star_pow2,
        am_gm_floor_cost=am_gm_floor,
        single_tier_opt_cost=opt_cost,
        buddyslab_cost=buddyslab_cost,
        buddyslab_beats_am_gm=beats_am_gm,
        buddyslab_savings_vs_opt_pct=savings_pct,
    )
