"""Simulator for NaViT native-resolution aspect-preserving patch packing & block-diagonal attention.

Implements:
- Novel Algorithm 1: `NaViT-FFD-BlockDiagAttn` (First-Fit Decreasing native-res packing + exact block-diagonal attention)
- Novel Algorithm 2: `NaViT-QuadBalanced-Pack` (Quadratic-work-balanced native-res packing minimizing straggler attention FLOPs)
- Dead End D1: `FixedPad-MaxSeq-Batch` (Pads all images in batch to N_max, wasting quadratic attention FLOPs)
- Dead End D2: `Unmasked-Concat-Pack` (Packs sequences without block-diagonal masking, causing cross-image attention leakage)
- Dead End D3: `NaiveFIFO-OnlinePack` (Online Next-Fit FIFO packing causing high padding fragmentation & straggler skew)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


@dataclass(frozen=True)
class ImageSpec:
    image_id: int
    height: int
    width: int
    patch_size: int = 16

    @property
    def grid_h(self) -> int:
        return max(1, self.height // self.patch_size)

    @property
    def grid_w(self) -> int:
        return max(1, self.width // self.patch_size)

    @property
    def num_patches(self) -> int:
        return self.grid_h * self.grid_w

    @property
    def aspect_ratio(self) -> float:
        return float(self.width) / float(max(1, self.height))


@dataclass(frozen=True)
class PackResult:
    method: str
    num_packs: int
    total_tokens: int
    total_padded_slots: int
    padding_waste_pct: float
    total_attn_ops: int
    dense_padded_attn_ops: int
    attn_flops_reduction_pct: float
    max_pack_quad_ops: int
    straggler_ratio: float
    max_l2_error_vs_exact: float
    max_aspect_distortion: float


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / np.sum(e, axis=axis, keepdims=True)


def exact_per_image_attention(
    q_list: List[np.ndarray],
    k_list: List[np.ndarray],
    v_list: List[np.ndarray],
) -> List[np.ndarray]:
    """FP64 exact unbatched per-image self-attention reference."""
    outs: List[np.ndarray] = []
    for q, k, v in zip(q_list, k_list, v_list):
        d = q.shape[-1]
        scores = (q @ k.T) / np.sqrt(float(d))
        probs = _softmax(scores, axis=-1)
        outs.append(probs @ v)
    return outs


def run_packed_attention(
    packs: List[List[int]],
    q_list: List[np.ndarray],
    k_list: List[np.ndarray],
    v_list: List[np.ndarray],
    use_block_diag_mask: bool = True,
) -> Dict[int, np.ndarray]:
    """Runs packed attention across packs; returns per-image outputs keyed by index."""
    outputs: Dict[int, np.ndarray] = {}
    for pack in packs:
        if not pack:
            continue
        q_cat = np.concatenate([q_list[i] for i in pack], axis=0)
        k_cat = np.concatenate([k_list[i] for i in pack], axis=0)
        v_cat = np.concatenate([v_list[i] for i in pack], axis=0)
        lengths = [q_list[i].shape[0] for i in pack]
        total_n = sum(lengths)
        d = q_cat.shape[-1]

        scores = (q_cat @ k_cat.T) / np.sqrt(float(d))
        if use_block_diag_mask:
            mask = np.full((total_n, total_n), -1e30, dtype=np.float64)
            offset = 0
            for ln in lengths:
                mask[offset : offset + ln, offset : offset + ln] = 0.0
                offset += ln
            scores = scores + mask

        probs = _softmax(scores, axis=-1)
        out_cat = probs @ v_cat

        offset = 0
        for idx, ln in zip(pack, lengths):
            outputs[idx] = out_cat[offset : offset + ln]
            offset += ln
    return outputs


def pack_ffd(lengths: List[int], capacity: int) -> List[List[int]]:
    """Novel Algorithm 1: First-Fit Decreasing (FFD) bin packing."""
    order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
    packs: List[List[int]] = []
    used: List[int] = []
    for idx in order:
        ln = lengths[idx]
        if ln > capacity:
            raise ValueError(f"Sequence length {ln} exceeds pack capacity {capacity}")
        placed = False
        for p_idx in range(len(packs)):
            if used[p_idx] + ln <= capacity:
                packs[p_idx].append(idx)
                used[p_idx] += ln
                placed = True
                break
        if not placed:
            packs.append([idx])
            used.append(ln)
    return packs


def pack_quad_balanced(lengths: List[int], capacity: int) -> List[List[int]]:
    """Novel Algorithm 2: Quadratic-work-balanced packing.

    First finds minimum feasible pack count `P` via FFD, then assigns sorted items
    greedily to the feasible pack with minimum current quadratic attention work
    `sum(n_i^2)` (opening a new pack only if no existing pack fits).
    """
    ffd_packs = pack_ffd(lengths, capacity)
    num_packs = len(ffd_packs)
    order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))

    packs: List[List[int]] = [[] for _ in range(num_packs)]
    used: List[int] = [0] * num_packs
    quad_work: List[int] = [0] * num_packs

    for idx in order:
        ln = lengths[idx]
        best_p = -1
        best_q = 10**18
        for p_idx in range(len(packs)):
            if used[p_idx] + ln <= capacity and quad_work[p_idx] < best_q:
                best_q = quad_work[p_idx]
                best_p = p_idx
        if best_p == -1:
            packs.append([idx])
            used.append(ln)
            quad_work.append(ln * ln)
        else:
            packs[best_p].append(idx)
            used[best_p] += ln
            quad_work[best_p] += ln * ln
    return [p for p in packs if p]


def pack_naive_fifo(lengths: List[int], capacity: int) -> List[List[int]]:
    """Dead End D3: Online Next-Fit FIFO packing without sorting."""
    packs: List[List[int]] = []
    cur_used = 0
    for idx, ln in enumerate(lengths):
        if ln > capacity:
            raise ValueError(f"Sequence length {ln} exceeds pack capacity {capacity}")
        if not packs or cur_used + ln > capacity:
            packs.append([idx])
            cur_used = ln
        else:
            packs[-1].append(idx)
            cur_used += ln
    return packs


def build_workload(name: str, seed: int = 42) -> Tuple[List[ImageSpec], int]:
    """Generates deterministic heterogeneous native-resolution image workloads."""
    rng = np.random.default_rng(seed)
    specs: List[ImageSpec] = []
    if name == "mixed_ocr_web_32":
        # Mix of thumbnails, standard 4:3, wide banners, and tall OCR documents
        templates = [
            (128, 128),   # 64 patches
            (128, 256),   # 128 patches
            (256, 128),   # 128 patches
            (192, 192),   # 144 patches
            (128, 512),   # 256 patches (4:1 wide banner)
            (512, 128),   # 256 patches (1:4 tall receipt)
            (256, 384),   # 384 patches
            (384, 384),   # 576 patches
        ]
        # Deterministic interleaved arrival order to stress FIFO packing
        for i in range(32):
            if i % 4 == 0:
                h, w = templates[7]  # 576
            elif i % 4 == 1:
                h, w = templates[4 if (i // 4) % 2 == 0 else 5]  # 256
            elif i % 4 == 2:
                h, w = templates[6]  # 384
            else:
                h, w = templates[int(rng.integers(0, 4))]  # 64-144
            specs.append(ImageSpec(image_id=i, height=h, width=w))
        return specs, 768
    elif name == "document_heavy_24":
        # High-skew document & thumbnail mix
        for i in range(24):
            if i % 3 == 0:
                h, w = (512, 256)  # 512 patches
            elif i % 3 == 1:
                h, w = (128, 128)  # 64 patches
            else:
                h, w = (256, 256)  # 256 patches
            specs.append(ImageSpec(image_id=i, height=h, width=w))
        return specs, 768
    else:
        # High-res multi-aspect benchmark (16 images)
        choices = [(128, 128), (128, 384), (384, 128), (256, 512), (512, 256), (384, 384)]
        for i in range(16):
            h, w = choices[i % len(choices)]
            specs.append(ImageSpec(image_id=i, height=h, width=w))
        return specs, 768


def _evaluate_packing(
    method: str,
    specs: List[ImageSpec],
    packs: List[List[int]],
    capacity: int,
    q_list: List[np.ndarray],
    k_list: List[np.ndarray],
    v_list: List[np.ndarray],
    exact_refs: List[np.ndarray],
    use_block_diag_mask: bool = True,
    is_fixed_pad_baseline: bool = False,
) -> PackResult:
    lengths = [s.num_patches for s in specs]
    total_tokens = sum(lengths)
    max_n = max(lengths)
    dense_padded_ops = len(specs) * (max_n * max_n)

    if is_fixed_pad_baseline:
        # Padded to max_n per image, one image per batch row
        total_padded_slots = len(specs) * max_n
        padding_waste_pct = 100.0 * (total_padded_slots - total_tokens) / float(total_padded_slots)
        total_attn_ops = dense_padded_ops
        max_pack_quad_ops = max_n * max_n
        mean_pack_quad_ops = float(max_n * max_n)
        max_l2_err = 0.0
        # If forced to square resize 224x224, aspect distortion is max(ar, 1/ar)
        max_aspect_dist = max(max(s.aspect_ratio, 1.0 / s.aspect_ratio) for s in specs)
        return PackResult(
            method=method,
            num_packs=len(specs),
            total_tokens=total_tokens,
            total_padded_slots=total_padded_slots,
            padding_waste_pct=padding_waste_pct,
            total_attn_ops=total_attn_ops,
            dense_padded_attn_ops=dense_padded_ops,
            attn_flops_reduction_pct=0.0,
            max_pack_quad_ops=max_pack_quad_ops,
            straggler_ratio=max_pack_quad_ops / mean_pack_quad_ops,
            max_l2_error_vs_exact=max_l2_err,
            max_aspect_distortion=max_aspect_dist,
        )

    num_packs = len(packs)
    total_padded_slots = num_packs * capacity
    padding_waste_pct = 100.0 * (total_padded_slots - total_tokens) / float(total_padded_slots)

    pack_quads: List[int] = []
    for p in packs:
        if use_block_diag_mask:
            q_ops = sum(lengths[i] * lengths[i] for i in p)
        else:
            s_len = sum(lengths[i] for i in p)
            q_ops = s_len * s_len
        pack_quads.append(q_ops)

    total_attn_ops = sum(pack_quads)
    attn_red_pct = 100.0 * (1.0 - float(total_attn_ops) / float(dense_padded_ops))
    max_q = max(pack_quads)
    mean_q = float(total_attn_ops) / float(num_packs)
    straggler_ratio = float(max_q) / max(1.0, mean_q)

    # Numerical attention parity check (on first 12 images for fast deterministic CPU runtime)
    sub_limit = min(len(specs), 12)
    sub_packs = [[i for i in p if i < sub_limit] for p in packs]
    sub_packs = [p for p in sub_packs if p]
    packed_outs = run_packed_attention(
        sub_packs, q_list[:sub_limit], k_list[:sub_limit], v_list[:sub_limit], use_block_diag_mask=use_block_diag_mask
    )
    max_l2_err = 0.0
    for i in range(sub_limit):
        err = float(np.linalg.norm(packed_outs[i] - exact_refs[i]))
        if err > max_l2_err:
            max_l2_err = err

    return PackResult(
        method=method,
        num_packs=num_packs,
        total_tokens=total_tokens,
        total_padded_slots=total_padded_slots,
        padding_waste_pct=padding_waste_pct,
        total_attn_ops=total_attn_ops,
        dense_padded_attn_ops=dense_padded_ops,
        attn_flops_reduction_pct=attn_red_pct,
        max_pack_quad_ops=max_q,
        straggler_ratio=straggler_ratio,
        max_l2_error_vs_exact=max_l2_err,
        max_aspect_distortion=1.0,
    )


def run_workload(name: str, seed: int = 42, head_dim: int = 32) -> Dict[str, object]:
    specs, capacity = build_workload(name, seed=seed)
    lengths = [s.num_patches for s in specs]

    # Generate deterministic FP64 Q, K, V for exact numerical parity verification
    rng = np.random.default_rng(seed + 100)
    sub_limit = min(len(specs), 12)
    q_list = [rng.standard_normal((lengths[i], head_dim)) for i in range(sub_limit)]
    k_list = [rng.standard_normal((lengths[i], head_dim)) for i in range(sub_limit)]
    v_list = [rng.standard_normal((lengths[i], head_dim)) for i in range(sub_limit)]
    exact_refs = exact_per_image_attention(q_list, k_list, v_list)

    p_ffd = pack_ffd(lengths, capacity)
    p_qb = pack_quad_balanced(lengths, capacity)
    p_fifo = pack_naive_fifo(lengths, capacity)

    alg1 = _evaluate_packing("NaViT-FFD-BlockDiagAttn", specs, p_ffd, capacity, q_list, k_list, v_list, exact_refs, True)
    alg2 = _evaluate_packing("NaViT-QuadBalanced-Pack", specs, p_qb, capacity, q_list, k_list, v_list, exact_refs, True)
    d1 = _evaluate_packing("FixedPad-MaxSeq-Batch", specs, [], capacity, q_list, k_list, v_list, exact_refs, True, True)
    d2 = _evaluate_packing("Unmasked-Concat-Pack", specs, p_ffd, capacity, q_list, k_list, v_list, exact_refs, False)
    d3 = _evaluate_packing("NaiveFIFO-OnlinePack", specs, p_fifo, capacity, q_list, k_list, v_list, exact_refs, True)

    return {
        "workload": name,
        "capacity": capacity,
        "alg1": alg1,
        "alg2": alg2,
        "d1": d1,
        "d2": d2,
        "d3": d3,
    }


def run_all_benchmarks(seed: int = 42) -> List[Dict[str, object]]:
    return [
        run_workload("mixed_ocr_web_32", seed=seed),
        run_workload("document_heavy_24", seed=seed + 1),
        run_workload("multiaspect_16", seed=seed + 2),
    ]
