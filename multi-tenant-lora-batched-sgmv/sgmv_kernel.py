"""Exact Heterogeneous-Rank Multi-Tenant LoRA SGMV/BGMV Kernel & Prefix Coalescing.

Implements:
- Reference merged-weight per-request LoRA execution (FP64 ground truth).
- Novel Algorithm 1 (`Tiered-SGMV-PrefixCoalesce`): zero-padding heterogeneous-rank
  segmented gather matrix-vector/matrix-matrix (SGMV/BGMV) execution with exact
  prefix-aware request coalescing and 3-tier (SRAM / HBM / PCIe) memory accounting.
- Dead End 1 (`Uniform-Pad64-BGMV`): uniform padding of heterogeneous ranks
  r in {4, 8, 16, 32, 64} to r_max = 64.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import numpy as np


@dataclass(frozen=True)
class LoRAAdapter:
    """Single tenant LoRA adapter with heterogeneous rank r."""

    adapter_id: int
    rank: int
    alpha: float
    A: np.ndarray  # shape: (d_in, rank), float64
    B: np.ndarray  # shape: (rank, d_out), float64

    @property
    def scale(self) -> float:
        return self.alpha / float(self.rank)

    def bytes_fp16(self, num_layers: int = 32, num_proj: int = 4) -> int:
        """Exact FP16 footprint in bytes across all transformer layers & projections."""
        d_in, r = self.A.shape
        _, d_out = self.B.shape
        return int(num_layers * num_proj * r * (d_in + d_out) * 2)


@dataclass(frozen=True)
class BatchedLoRARequest:
    """One request in a multi-tenant batch with optional shared prefix."""

    req_id: int
    adapter_id: int
    prefix_id: int  # -1 means unique/no shared prefix
    X_prefix: np.ndarray  # shape: (L_p, d_in)
    X_suffix: np.ndarray  # shape: (L_s, d_in)


@dataclass(frozen=True)
class SGMVAccounting:
    """Exact FLOP and HBM byte accounting for a batched LoRA forward pass."""

    lora_flops: int
    lora_weight_bytes_hbm: int
    lora_weight_bytes_sram: int
    padding_waste_ratio: float
    prefix_coalesce_factor: float


def generate_synthetic_adapters(
    num_adapters: int,
    d_in: int,
    d_out: int,
    ranks: Sequence[int] = (4, 8, 16, 32, 64),
    rank_probs: Sequence[float] = (0.35, 0.30, 0.20, 0.10, 0.05),
    seed: int = 42,
    outlier_scale: float = 0.0,
) -> Dict[int, LoRAAdapter]:
    """Deterministically generate heterogeneous-rank LoRA adapters."""
    rng = np.random.default_rng(seed)
    probs = np.asarray(rank_probs, dtype=np.float64)
    probs = probs / probs.sum()
    chosen_ranks = rng.choice(ranks, size=num_adapters, p=probs)
    adapters: Dict[int, LoRAAdapter] = {}
    for aid in range(num_adapters):
        r = int(chosen_ranks[aid])
        A = rng.standard_normal((d_in, r)) * (1.0 / np.sqrt(d_in))
        B = rng.standard_normal((r, d_out)) * (1.0 / np.sqrt(r))
        if outlier_scale > 0.0:
            # Inject adversarial +/- outlier_scale * sigma spikes
            mask_a = rng.random(A.shape) < 0.02
            mask_b = rng.random(B.shape) < 0.02
            A = np.where(mask_a, np.sign(A) * outlier_scale * np.std(A), A)
            B = np.where(mask_b, np.sign(B) * outlier_scale * np.std(B), B)
        adapters[aid] = LoRAAdapter(
            adapter_id=aid,
            rank=r,
            alpha=float(2 * r),
            A=A,
            B=B,
        )
    return adapters


def reference_merged_forward(
    W0: np.ndarray,
    adapters: Dict[int, LoRAAdapter],
    requests: Sequence[BatchedLoRARequest],
) -> List[np.ndarray]:
    """Ground-truth FP64 per-request merged-weight execution: X @ (W0 + s * A @ B)."""
    outputs: List[np.ndarray] = []
    for req in requests:
        ad = adapters[req.adapter_id]
        W_merged = W0 + ad.scale * (ad.A @ ad.B)
        X_full = np.vstack([req.X_prefix, req.X_suffix])
        outputs.append(X_full @ W_merged)
    return outputs


def tiered_sgmv_prefix_coalesce_forward(
    W0: np.ndarray,
    adapters: Dict[int, LoRAAdapter],
    requests: Sequence[BatchedLoRARequest],
    sram_pinned: Sequence[int] = (),
) -> Tuple[List[np.ndarray], SGMVAccounting]:
    """Novel Algorithm 1: Zero-padding heterogeneous-rank SGMV + exact prefix coalescing.

    1. Deduplicates identical (prefix_id, adapter_id) prefix tiles (prefix_id >= 0),
       evaluating base W0 and LoRA SGMV exactly once per unique prefix group and
       broadcasting the exact output to all requests sharing that prefix & adapter.
    2. Groups suffix/decode tokens by (rank_bucket, adapter_id) into contiguous
       zero-padding SGMV/BGMV segments.
    3. Accounts exact FLOPs and splits weight traffic between SRAM-pinned and HBM tiers.
    """
    sram_set = set(sram_pinned)
    d_in, d_out = W0.shape
    num_reqs = len(requests)
    outputs: List[np.ndarray] = [np.empty((0, d_out), dtype=np.float64) for _ in range(num_reqs)]

    # Step 1: Prefix-aware coalescing grouped by (prefix_id, adapter_id)
    prefix_groups: Dict[Tuple[int, int], List[int]] = {}
    uncoalesced_prefix_tokens = 0
    coalesced_prefix_tokens = 0
    lora_flops = 0
    weight_bytes_hbm = 0
    weight_bytes_sram = 0

    for idx, req in enumerate(requests):
        Lp = req.X_prefix.shape[0]
        if Lp == 0:
            continue
        uncoalesced_prefix_tokens += Lp
        if req.prefix_id >= 0:
            key = (req.prefix_id, req.adapter_id)
        else:
            key = (-1 - idx, req.adapter_id)
        prefix_groups.setdefault(key, []).append(idx)

    prefix_outputs: Dict[int, np.ndarray] = {}
    for (_, aid), member_indices in prefix_groups.items():
        rep_req = requests[member_indices[0]]
        Xp = rep_req.X_prefix
        Lp = Xp.shape[0]
        coalesced_prefix_tokens += Lp
        ad = adapters[aid]
        # Base + LoRA SGMV evaluated ONCE for the entire coalesced prefix group
        base_p = Xp @ W0
        lora_p = ad.scale * ((Xp @ ad.A) @ ad.B)
        out_p = base_p + lora_p
        # Exact FLOPs for LoRA branch: 2 * Lp * d_in * r + 2 * Lp * r * d_out
        lora_flops += 2 * Lp * ad.rank * (d_in + d_out)
        w_bytes = ad.rank * (d_in + d_out) * 2  # FP16 adapter weights loaded once per tile
        if aid in sram_set:
            weight_bytes_sram += w_bytes
        else:
            weight_bytes_hbm += w_bytes
        for m_idx in member_indices:
            prefix_outputs[m_idx] = out_p

    # Step 2: Zero-padding rank-bucketed SGMV for suffix/decode tokens
    # Group suffix slices by adapter_id (each adapter has its own exact rank r_a)
    suffix_by_adapter: Dict[int, List[Tuple[int, int, int]]] = {}
    all_suffix_rows: List[np.ndarray] = []
    cursor = 0
    for idx, req in enumerate(requests):
        Ls = req.X_suffix.shape[0]
        if Ls > 0:
            all_suffix_rows.append(req.X_suffix)
            suffix_by_adapter.setdefault(req.adapter_id, []).append((idx, cursor, cursor + Ls))
            cursor += Ls

    suffix_outputs: Dict[int, np.ndarray] = {}
    if all_suffix_rows:
        X_suf_all = np.vstack(all_suffix_rows)
        base_suf_all = X_suf_all @ W0
        for aid, spans in suffix_by_adapter.items():
            ad = adapters[aid]
            # Contiguous gather for this adapter segment (exact rank r_a, 0 padding)
            seg_rows = np.concatenate([np.arange(s, e) for (_, s, e) in spans])
            X_seg = X_suf_all[seg_rows]
            lora_seg = ad.scale * ((X_seg @ ad.A) @ ad.B)
            n_tok = X_seg.shape[0]
            lora_flops += 2 * n_tok * ad.rank * (d_in + d_out)
            w_bytes = ad.rank * (d_in + d_out) * 2
            if aid in sram_set:
                weight_bytes_sram += w_bytes
            else:
                weight_bytes_hbm += w_bytes

            offset = 0
            for (req_idx, s, e) in spans:
                length = e - s
                suffix_outputs[req_idx] = base_suf_all[s:e] + lora_seg[offset : offset + length]
                offset += length

    # Step 3: Assemble per-request outputs
    for idx, req in enumerate(requests):
        parts: List[np.ndarray] = []
        if idx in prefix_outputs:
            parts.append(prefix_outputs[idx])
        if idx in suffix_outputs:
            parts.append(suffix_outputs[idx])
        outputs[idx] = np.vstack(parts) if len(parts) > 1 else parts[0]

    coalesce_factor = (
        float(uncoalesced_prefix_tokens) / float(coalesced_prefix_tokens)
        if coalesced_prefix_tokens > 0
        else 1.0
    )
    acct = SGMVAccounting(
        lora_flops=lora_flops,
        lora_weight_bytes_hbm=weight_bytes_hbm,
        lora_weight_bytes_sram=weight_bytes_sram,
        padding_waste_ratio=1.0,
        prefix_coalesce_factor=coalesce_factor,
    )
    return outputs, acct


def uniform_pad64_bgmv_forward(
    W0: np.ndarray,
    adapters: Dict[int, LoRAAdapter],
    requests: Sequence[BatchedLoRARequest],
    r_max: int = 64,
) -> Tuple[List[np.ndarray], SGMVAccounting]:
    """Dead End 1: Uniformly pad every adapter to r_max=64 and run uncoalesced BGMV."""
    d_in, d_out = W0.shape
    outputs: List[np.ndarray] = []
    lora_flops = 0
    weight_bytes_hbm = 0
    useful_flops = 0

    for req in requests:
        ad = adapters[req.adapter_id]
        if ad.rank > r_max:
            raise ValueError(f"Adapter rank {ad.rank} exceeds r_max={r_max}")
        A_pad = np.zeros((d_in, r_max), dtype=np.float64)
        B_pad = np.zeros((r_max, d_out), dtype=np.float64)
        A_pad[:, : ad.rank] = ad.A
        B_pad[: ad.rank, :] = ad.B

        X_full = np.vstack([req.X_prefix, req.X_suffix])
        n_tok = X_full.shape[0]
        out = (X_full @ W0) + ad.scale * ((X_full @ A_pad) @ B_pad)
        outputs.append(out)

        lora_flops += 2 * n_tok * r_max * (d_in + d_out)
        useful_flops += 2 * n_tok * ad.rank * (d_in + d_out)
        weight_bytes_hbm += r_max * (d_in + d_out) * 2

    waste_ratio = float(lora_flops) / float(max(useful_flops, 1))
    acct = SGMVAccounting(
        lora_flops=lora_flops,
        lora_weight_bytes_hbm=weight_bytes_hbm,
        lora_weight_bytes_sram=0,
        padding_waste_ratio=waste_ratio,
        prefix_coalesce_factor=1.0,
    )
    return outputs, acct
