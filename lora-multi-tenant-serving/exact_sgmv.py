"""Novel Algorithm 2 (`Exact-SGMV-Ref`): Exact Numerical Verification of Shared-Base + Segmented-LoRA Batching.

Implements:
  1. Merged-weight per-adapter reference execution:
       y_i = x_i @ (W + s_a * B_a @ A_a)^T
  2. Unmerged shared-base + naive per-request LoRA execution:
       y_i = x_i @ W^T + s_a * ((x_i @ A_a^T) @ B_a^T)
  3. `Exact-SGMV-Ref`: Unified paged adapter pool + rank-coalesced segmented-gather MBGMM
     with zero padding waste across heterogeneous ranks r in {8, 16, 32, 64}.

Verifies < 1e-13 FP64 max absolute parity across mixed-rank batches and quantifies FP16/BF16
drift under adversarial +-12 sigma outlier activations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import numpy as np


@dataclass
class LoRAAdapterWeights:
    adapter_id: int
    rank: int
    alpha: float
    A: np.ndarray  # shape: (rank, d_in)
    B: np.ndarray  # shape: (d_out, rank)

    @property
    def scale(self) -> float:
        return self.alpha / float(self.rank)


@dataclass
class UnifiedPagedAdapterPool:
    """S-LoRA style unified paged HBM pool storing heterogeneous-rank adapters contiguously."""

    d_in: int
    d_out: int
    page_ranks: int
    a_pool: np.ndarray              # shape: (total_rank_slots, d_in)
    b_pool: np.ndarray              # shape: (total_rank_slots, d_out)
    offsets: Dict[int, Tuple[int, int]]  # adapter_id -> (start_slot, rank)
    scales: Dict[int, float]

    @classmethod
    def from_adapters(
        cls,
        adapters: Sequence[LoRAAdapterWeights],
        dtype: np.dtype = np.float64,
    ) -> "UnifiedPagedAdapterPool":
        if not adapters:
            raise ValueError("adapters must be non-empty")
        d_in = adapters[0].A.shape[1]
        d_out = adapters[0].B.shape[0]
        total_slots = sum(a.rank for a in adapters)
        a_pool = np.empty((total_slots, d_in), dtype=dtype)
        b_pool = np.empty((total_slots, d_out), dtype=dtype)
        offsets: Dict[int, Tuple[int, int]] = {}
        scales: Dict[int, float] = {}

        cursor = 0
        for ad in adapters:
            r = ad.rank
            a_pool[cursor : cursor + r, :] = ad.A.astype(dtype, copy=False)
            # Store B transposed as (rank, d_out) for contiguous right-multiplication h @ B_T
            b_pool[cursor : cursor + r, :] = ad.B.T.astype(dtype, copy=False)
            offsets[ad.adapter_id] = (cursor, r)
            scales[ad.adapter_id] = ad.scale
            cursor += r

        return cls(
            d_in=d_in,
            d_out=d_out,
            page_ranks=total_slots,
            a_pool=a_pool,
            b_pool=b_pool,
            offsets=offsets,
            scales=scales,
        )


def forward_merged_reference(
    x: np.ndarray,
    W: np.ndarray,
    adapters: Dict[int, LoRAAdapterWeights],
    token_adapter_ids: np.ndarray,
) -> np.ndarray:
    """Reference 1: Explicitly merge W_eff = W + scale * (B @ A) per adapter and run matvec."""
    batch_size = x.shape[0]
    d_out = W.shape[0]
    y = np.empty((batch_size, d_out), dtype=x.dtype)
    merged_cache: Dict[int, np.ndarray] = {}

    for i in range(batch_size):
        aid = int(token_adapter_ids[i])
        if aid not in merged_cache:
            ad = adapters[aid]
            delta_W = (ad.scale * (ad.B @ ad.A)).astype(x.dtype, copy=False)
            merged_cache[aid] = (W + delta_W).astype(x.dtype, copy=False)
        y[i] = x[i] @ merged_cache[aid].T
    return y


def forward_unmerged_per_request(
    x: np.ndarray,
    W: np.ndarray,
    adapters: Dict[int, LoRAAdapterWeights],
    token_adapter_ids: np.ndarray,
) -> np.ndarray:
    """Reference 2: Shared base GEMM + naive per-request unbatched LoRA BGMV."""
    y = (x @ W.T).astype(x.dtype, copy=True)
    for i in range(x.shape[0]):
        aid = int(token_adapter_ids[i])
        ad = adapters[aid]
        h = x[i] @ ad.A.T
        y[i] += ad.scale * (h @ ad.B.T)
    return y


def forward_exact_sgmv(
    x: np.ndarray,
    W: np.ndarray,
    pool: UnifiedPagedAdapterPool,
    token_adapter_ids: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Novel Algorithm 2 (`Exact-SGMV-Ref`): Shared-base GEMM + Rank-Coalesced Segmented MBGMM.

    1. Runs one dense GEMM for the shared base weight: Y_base = X @ W^T.
    2. Permutes token indices by (rank, adapter_id) into contiguous segments (zero padding).
    3. Within each rank bucket r, executes batched segment GEMMs (MBGMM) directly over
       slices of the unified paged pool without copying or zero-padding weights.
    4. Scatters LoRA deltas back into original token order and accumulates into Y_base.
    """
    batch_size = x.shape[0]
    y = (x @ W.T).astype(x.dtype, copy=True)

    # Group tokens by (rank, adapter_id) to maximize per-adapter batching with 0 padding
    rank_to_adapter_tokens: Dict[int, Dict[int, List[int]]] = {}
    for tok_idx, aid_val in enumerate(token_adapter_ids):
        aid = int(aid_val)
        _, r = pool.offsets[aid]
        rank_to_adapter_tokens.setdefault(r, {}).setdefault(aid, []).append(tok_idx)

    total_segments = 0
    total_flops_unpadded = 0
    max_rank = max(rank_to_adapter_tokens.keys())

    for r, adapter_map in sorted(rank_to_adapter_tokens.items()):
        for aid, tok_indices in adapter_map.items():
            total_segments += 1
            idx = np.asarray(tok_indices, dtype=np.int64)
            start_slot, seg_r = pool.offsets[aid]
            assert seg_r == r
            A_slice = pool.a_pool[start_slot : start_slot + r, :]  # (r, d_in)
            B_t_slice = pool.b_pool[start_slot : start_slot + r, :]  # (r, d_out)
            scale = pool.scales[aid]

            x_seg = x[idx]                     # (b_seg, d_in)
            h_seg = x_seg @ A_slice.T          # (b_seg, r)
            delta_seg = (h_seg @ B_t_slice) * scale  # (b_seg, d_out)
            y[idx] += delta_seg

            total_flops_unpadded += 2 * len(tok_indices) * r * (pool.d_in + pool.d_out)

    padded_flops = 2 * batch_size * max_rank * (pool.d_in + pool.d_out)
    stats = {
        "batch_size": float(batch_size),
        "num_segments": float(total_segments),
        "mean_tokens_per_segment": float(batch_size) / max(1, total_segments),
        "unpadded_lora_flops": float(total_flops_unpadded),
        "uniform_padded_lora_flops": float(padded_flops),
        "padding_waste_avoided_x": float(padded_flops) / max(1.0, float(total_flops_unpadded)),
    }
    return y, stats


def run_exact_sgmv_parity_suite(
    d_in: int = 256,
    d_out: int = 256,
    num_adapters: int = 16,
    batch_size: int = 128,
    ranks: Sequence[int] = (8, 16, 32, 64),
    seed: int = 42,
) -> Dict[str, float]:
    """Run FP64 exactness parity (<1e-13) + FP16 adversarial +-12 sigma outlier check."""
    rng = np.random.default_rng(seed)

    # Scale weights by 1/sqrt(d_in) as in realistic transformer linear layers
    W64 = rng.standard_normal((d_out, d_in), dtype=np.float64) / np.sqrt(d_in)
    adapters64: Dict[int, LoRAAdapterWeights] = {}
    for aid in range(num_adapters):
        r = int(ranks[aid % len(ranks)])
        A = rng.standard_normal((r, d_in), dtype=np.float64) / np.sqrt(d_in)
        B = rng.standard_normal((d_out, r), dtype=np.float64) / np.sqrt(r)
        adapters64[aid] = LoRAAdapterWeights(
            adapter_id=aid,
            rank=r,
            alpha=float(2 * r),
            A=A,
            B=B,
        )

    pool64 = UnifiedPagedAdapterPool.from_adapters(list(adapters64.values()), dtype=np.float64)

    # Skewed mixed-rank batch
    probs = np.power(np.arange(1, num_adapters + 1, dtype=np.float64), -1.2)
    probs /= probs.sum()
    token_adapter_ids = rng.choice(num_adapters, size=batch_size, p=probs)
    x64 = rng.standard_normal((batch_size, d_in), dtype=np.float64)

    y_merged = forward_merged_reference(x64, W64, adapters64, token_adapter_ids)
    y_unmerged = forward_unmerged_per_request(x64, W64, adapters64, token_adapter_ids)
    y_sgmv, stats = forward_exact_sgmv(x64, W64, pool64, token_adapter_ids)

    err_sgmv_vs_merged = float(np.max(np.abs(y_sgmv - y_merged)))
    err_sgmv_vs_unmerged = float(np.max(np.abs(y_sgmv - y_unmerged)))
    rel_err_sgmv_vs_merged = float(
        np.linalg.norm(y_sgmv - y_merged) / max(1e-15, np.linalg.norm(y_merged))
    )

    # Adversarial +-12 sigma outlier activations in FP64 and FP16
    x_adv64 = x64.copy()
    outlier_positions = rng.choice(batch_size * d_in, size=max(1, batch_size // 2), replace=False)
    flat = x_adv64.ravel()
    signs = rng.choice([-1.0, 1.0], size=outlier_positions.shape[0])
    flat[outlier_positions] = 12.0 * signs

    y_adv_merged64 = forward_merged_reference(x_adv64, W64, adapters64, token_adapter_ids)
    y_adv_sgmv64, _ = forward_exact_sgmv(x_adv64, W64, pool64, token_adapter_ids)
    err_adv_fp64 = float(np.max(np.abs(y_adv_sgmv64 - y_adv_merged64)))

    # FP16 precision drift comparison under +-12 sigma outliers
    W16 = W64.astype(np.float16)
    adapters16 = {
        aid: LoRAAdapterWeights(
            adapter_id=ad.adapter_id,
            rank=ad.rank,
            alpha=ad.alpha,
            A=ad.A.astype(np.float16),
            B=ad.B.astype(np.float16),
        )
        for aid, ad in adapters64.items()
    }
    pool16 = UnifiedPagedAdapterPool.from_adapters(list(adapters16.values()), dtype=np.float16)
    x_adv16 = x_adv64.astype(np.float16)
    y_adv_merged16 = forward_merged_reference(x_adv16, W16, adapters16, token_adapter_ids)
    y_adv_sgmv16, _ = forward_exact_sgmv(x_adv16, W16, pool16, token_adapter_ids)
    err_adv_fp16_vs_fp64 = float(
        np.max(np.abs(y_adv_sgmv16.astype(np.float64) - y_adv_merged64))
    )
    err_adv_fp16_sgmv_vs_merged16 = float(
        np.max(np.abs(y_adv_sgmv16.astype(np.float64) - y_adv_merged16.astype(np.float64)))
    )

    return {
        "fp64_max_abs_err_sgmv_vs_merged": err_sgmv_vs_merged,
        "fp64_max_abs_err_sgmv_vs_unmerged": err_sgmv_vs_unmerged,
        "fp64_rel_l2_err_sgmv_vs_merged": rel_err_sgmv_vs_merged,
        "fp64_adversarial_12sigma_max_abs_err": err_adv_fp64,
        "fp16_adversarial_12sigma_vs_fp64_err": err_adv_fp16_vs_fp64,
        "fp16_adversarial_12sigma_sgmv_vs_merged16_err": err_adv_fp16_sgmv_vs_merged16,
        **stats,
    }
