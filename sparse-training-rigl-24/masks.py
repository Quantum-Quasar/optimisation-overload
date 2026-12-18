"""Exact and heuristic 2:4 semi-structured, transposable 2:4, and RigL sparsity masks.

Provides:
- Exact row-wise 2:4 N:M projection (`row_24_mask`)
- Bit-exact 2:4 value + 2-bit metadata packing/unpacking (`pack_24_metadata`, `unpack_24_metadata`)
- Exact enumeration of all 90 doubly-2-regular 4x4 transposable 2:4 patterns (`TRANSPOSABLE_24_PATTERNS`)
- Novel O(1)/block globally Frobenius-optimal Transposable 2:4 projection (`exact_transposable_24_mask`)
- Hysteresis-damped Exact Transposable 2:4 projection (`hysteresis_transposable_24_mask`)
- Vectorized naive greedy Transposable 2:4 heuristic (`greedy_transposable_24_mask`)
- Unstructured RigL dynamic sparse mask update (`rigl_update_mask`)
"""

from __future__ import annotations

from itertools import combinations, product
from typing import Tuple

import numpy as np


def _build_transposable_24_patterns() -> np.ndarray:
    """Enumerate all 4x4 binary matrices with row sums == 2 and col sums == 2.

    There are exactly 90 such matrices (18 with 2 repeated complementary row pairs
    + 72 with 4 distinct rows formed by 2 complementary pairs).
    """
    valid_rows = []
    for cols in combinations(range(4), 2):
        row = np.zeros(4, dtype=np.uint8)
        row[list(cols)] = 1
        valid_rows.append(row)

    patterns = []
    for r0, r1, r2, r3 in product(valid_rows, repeat=4):
        mat = np.stack([r0, r1, r2, r3], axis=0)
        if np.all(mat.sum(axis=0) == 2):
            patterns.append(mat.reshape(16))

    arr = np.asarray(patterns, dtype=np.uint8)
    assert arr.shape == (90, 16), f"Expected 90 patterns, got {arr.shape}"
    return arr


# Shape (90, 16), uint8 in {0, 1}; float64 copy for fast BLAS GEMM scoring
TRANSPOSABLE_24_PATTERNS_U8: np.ndarray = _build_transposable_24_patterns()
TRANSPOSABLE_24_PATTERNS_F64: np.ndarray = TRANSPOSABLE_24_PATTERNS_U8.astype(np.float64)


def row_24_mask(W: np.ndarray) -> np.ndarray:
    """Exact row-wise 2:4 N:M mask (keeps top-2 by |w| in every 4-element group along axis=-1)."""
    orig_shape = W.shape
    if orig_shape[-1] % 4 != 0:
        raise ValueError(f"Last dimension must be divisible by 4, got {orig_shape}")
    groups = np.abs(W).reshape(-1, 4)
    order = np.argsort(-groups, axis=1, kind="mergesort")
    mask = np.zeros_like(groups, dtype=np.uint8)
    idx = np.arange(groups.shape[0])
    mask[idx, order[:, 0]] = 1
    mask[idx, order[:, 1]] = 1
    return mask.reshape(orig_shape)


def is_valid_row_24(mask: np.ndarray) -> bool:
    """Check whether every 4-element group along the last axis has exactly 2 ones."""
    if mask.shape[-1] % 4 != 0:
        return False
    groups = mask.reshape(-1, 4)
    return bool(np.all((groups == 0) | (groups == 1)) and np.all(groups.sum(axis=1) == 2))


def is_valid_transposable_24(mask: np.ndarray) -> bool:
    """Check whether every 4x4 block has exactly 2 ones in every row AND every column."""
    if mask.ndim != 2 or mask.shape[0] % 4 != 0 or mask.shape[1] % 4 != 0:
        return False
    m, n = mask.shape
    blocks = mask.reshape(m // 4, 4, n // 4, 4).transpose(0, 2, 1, 3)
    valid_vals = np.all((blocks == 0) | (blocks == 1))
    valid_rows = np.all(blocks.sum(axis=3) == 2)
    valid_cols = np.all(blocks.sum(axis=2) == 2)
    return bool(valid_vals and valid_rows and valid_cols)


def pack_24_metadata(W: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Bit-exact 2:4 compressed storage: values (shape M x N/2) + 4-bit-per-group metadata.

    Each 4-element group stores 2 nonzero values and two 2-bit positions (pos0 in [0..3],
    pos1 in [0..3]) packed into a 4-bit nibble: `nibble = pos0 | (pos1 << 2)`.
    Two consecutive groups pack into 1 byte (exact 1 bit/element metadata overhead).
    """
    if W.shape != mask.shape or W.ndim != 2 or W.shape[1] % 4 != 0:
        raise ValueError(f"Invalid shapes for 2:4 packing: W={W.shape}, mask={mask.shape}")
    if not is_valid_row_24(mask):
        raise ValueError("Mask is not a valid row-wise 2:4 mask.")

    m, n = W.shape
    w_groups = W.reshape(-1, 4)
    m_groups = mask.reshape(-1, 4)
    num_groups = w_groups.shape[0]

    pos_rows, pos_cols = np.nonzero(m_groups)
    assert pos_rows.size == 2 * num_groups
    pos_pairs = pos_cols.reshape(num_groups, 2).astype(np.uint8)

    vals = np.empty((num_groups, 2), dtype=W.dtype)
    g_idx = np.arange(num_groups)
    vals[:, 0] = w_groups[g_idx, pos_pairs[:, 0]]
    vals[:, 1] = w_groups[g_idx, pos_pairs[:, 1]]

    nibbles = (pos_pairs[:, 0] | (pos_pairs[:, 1] << 2)).astype(np.uint8)
    if nibbles.size % 2 == 1:
        nibbles = np.concatenate([nibbles, np.zeros(1, dtype=np.uint8)])
    packed_meta = (nibbles[0::2] | (nibbles[1::2] << 4)).astype(np.uint8)
    return vals.reshape(m, n // 2), packed_meta


def unpack_24_metadata(
    vals: np.ndarray, packed_meta: np.ndarray, shape: Tuple[int, int]
) -> Tuple[np.ndarray, np.ndarray]:
    """Losslessly reconstruct dense 2:4 masked weight matrix and binary mask from packed form."""
    m, n = shape
    num_groups = m * (n // 4)
    lo = packed_meta & 0x0F
    hi = (packed_meta >> 4) & 0x0F
    nibbles = np.empty(packed_meta.size * 2, dtype=np.uint8)
    nibbles[0::2] = lo
    nibbles[1::2] = hi
    nibbles = nibbles[:num_groups]

    pos0 = nibbles & 0x03
    pos1 = (nibbles >> 2) & 0x03

    w_groups = np.zeros((num_groups, 4), dtype=vals.dtype)
    m_groups = np.zeros((num_groups, 4), dtype=np.uint8)
    v_groups = vals.reshape(num_groups, 2)
    g_idx = np.arange(num_groups)
    w_groups[g_idx, pos0] = v_groups[:, 0]
    w_groups[g_idx, pos1] = v_groups[:, 1]
    m_groups[g_idx, pos0] = 1
    m_groups[g_idx, pos1] = 1
    return w_groups.reshape(m, n), m_groups.reshape(m, n)


def exact_transposable_24_mask(W: np.ndarray, metric: str = "l2") -> np.ndarray:
    """Globally optimal 4x4 Transposable 2:4 mask via vectorized 90-pattern lookup.

    Minimizing ||W - M * W||_F^2 over all doubly-2-regular 4x4 masks M is exact-equivalent
    to maximizing <M, W^2> over the 90 valid 4x4 patterns. Executed as a single BLAS GEMM
    of shape (num_blocks, 16) @ (16, 90) -> O(1) per 4x4 block.
    """
    if W.ndim != 2 or W.shape[0] % 4 != 0 or W.shape[1] % 4 != 0:
        raise ValueError(f"Weight matrix must be 2D with dims divisible by 4, got {W.shape}")
    m, n = W.shape
    blocks = W.reshape(m // 4, 4, n // 4, 4).transpose(0, 2, 1, 3).reshape(-1, 16)
    if metric == "l2":
        scores_elem = (blocks.astype(np.float64)) ** 2
    elif metric == "l1":
        scores_elem = np.abs(blocks.astype(np.float64))
    else:
        raise ValueError(f"Unsupported metric: {metric}")

    pattern_scores = scores_elem @ TRANSPOSABLE_24_PATTERNS_F64.T  # (B, 90)
    best_idx = np.argmax(pattern_scores, axis=1)
    best_masks = TRANSPOSABLE_24_PATTERNS_U8[best_idx]  # (B, 16)
    return (
        best_masks.reshape(m // 4, n // 4, 4, 4)
        .transpose(0, 2, 1, 3)
        .reshape(m, n)
    )


def hysteresis_transposable_24_mask(
    score_matrix: np.ndarray,
    prev_pattern_idx: np.ndarray | None,
    hysteresis_tau: float = 0.04,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact 90-pattern Transposable 2:4 projection with relative-margin hysteresis.

    A 4x4 block flips from its previous pattern p_prev to the new argmax pattern p_best
    only if:
        score(p_best) > (1 + hysteresis_tau) * score(p_prev).
    Guarantees every block stays in the exact 90-pattern transposable 2:4 manifold.
    """
    m, n = score_matrix.shape
    blocks = (
        score_matrix.astype(np.float64)
        .reshape(m // 4, 4, n // 4, 4)
        .transpose(0, 2, 1, 3)
        .reshape(-1, 16)
    )
    pattern_scores = blocks @ TRANSPOSABLE_24_PATTERNS_F64.T  # (B, 90)
    best_idx = np.argmax(pattern_scores, axis=1)

    if prev_pattern_idx is None:
        chosen_idx = best_idx
    else:
        b_idx = np.arange(blocks.shape[0])
        best_score = pattern_scores[b_idx, best_idx]
        prev_score = pattern_scores[b_idx, prev_pattern_idx]
        flip = best_score > (1.0 + hysteresis_tau) * prev_score
        chosen_idx = np.where(flip, best_idx, prev_pattern_idx)

    chosen_masks = (
        TRANSPOSABLE_24_PATTERNS_U8[chosen_idx]
        .reshape(m // 4, n // 4, 4, 4)
        .transpose(0, 2, 1, 3)
        .reshape(m, n)
    )
    return chosen_masks, chosen_idx


def greedy_transposable_24_mask(W: np.ndarray, allow_dead_end: bool = True) -> Tuple[np.ndarray, int]:
    """Vectorized naive greedy 4x4 Transposable 2:4 heuristic.

    In each 4x4 block, visits entries in descending |w_ij| order and selects an entry
    iff row_count[r] < 2 and col_count[c] < 2. Returns (mask, dead_block_count), where
    dead_block_count is the number of 4x4 blocks stuck at < 8 nonzeros (invalid 2:4 mask!).
    """
    if W.ndim != 2 or W.shape[0] % 4 != 0 or W.shape[1] % 4 != 0:
        raise ValueError(f"Weight matrix must be 2D with dims divisible by 4, got {W.shape}")
    m, n = W.shape
    bm, bn = m // 4, n // 4
    abs_blocks = (
        np.abs(W)
        .reshape(bm, 4, bn, 4)
        .transpose(0, 2, 1, 3)
        .reshape(-1, 16)
    )
    num_blocks = abs_blocks.shape[0]
    order = np.argsort(-abs_blocks, axis=1, kind="mergesort")  # (B, 16)

    out = np.zeros((num_blocks, 16), dtype=np.uint8)
    row_cnt = np.zeros((num_blocks, 4), dtype=np.uint8)
    col_cnt = np.zeros((num_blocks, 4), dtype=np.uint8)
    b_idx = np.arange(num_blocks)

    for step in range(16):
        flat_pos = order[:, step]
        r = flat_pos >> 2
        c = flat_pos & 3
        can_pick = (row_cnt[b_idx, r] < 2) & (col_cnt[b_idx, c] < 2)
        if np.any(can_pick):
            sel_b = b_idx[can_pick]
            out[sel_b, flat_pos[can_pick]] = 1
            row_cnt[sel_b, r[can_pick]] += 1
            col_cnt[sel_b, c[can_pick]] += 1

    dead_blocks = int(np.sum(out.sum(axis=1) < 8))
    mask = out.reshape(bm, bn, 4, 4).transpose(0, 2, 1, 3).reshape(m, n)
    return mask, dead_blocks


def frobenius_retention(W: np.ndarray, mask: np.ndarray) -> float:
    """Fraction of squared Frobenius energy retained: ||M * W||_F^2 / ||W||_F^2."""
    denom = float(np.sum(W.astype(np.float64) ** 2))
    if denom == 0.0:
        return 1.0
    num = float(np.sum((W.astype(np.float64) * mask) ** 2))
    return num / denom


def random_unstructured_mask(
    shape: Tuple[int, ...], sparsity: float, rng: np.random.Generator
) -> np.ndarray:
    """Create a deterministic random unstructured binary mask with exact target sparsity."""
    total = int(np.prod(shape))
    nnz = max(1, int(round(total * (1.0 - sparsity))))
    flat = np.zeros(total, dtype=np.uint8)
    chosen = rng.choice(total, size=nnz, replace=False)
    flat[chosen] = 1
    return flat.reshape(shape)


def rigl_update_mask(
    W: np.ndarray,
    grad: np.ndarray,
    mask: np.ndarray,
    drop_fraction: float,
) -> np.ndarray:
    """Exact RigL (Evci et al., 2020) prune-and-regrow topology update.

    1. Drop the k = floor(drop_fraction * nnz) active weights with smallest |W|.
    2. Regrow the k inactive weights with largest |grad|.
    Exact sparsity (nnz) is preserved.
    """
    flat_w = np.abs(W).reshape(-1)
    flat_g = np.abs(grad).reshape(-1)
    flat_m = mask.reshape(-1).copy()

    active_idx = np.flatnonzero(flat_m == 1)
    inactive_idx = np.flatnonzero(flat_m == 0)
    k = int(np.floor(drop_fraction * active_idx.size))
    k = min(k, active_idx.size, inactive_idx.size)
    if k <= 0:
        return mask.copy()

    drop_order = np.argsort(flat_w[active_idx], kind="mergesort")
    to_drop = active_idx[drop_order[:k]]

    grow_order = np.argsort(-flat_g[inactive_idx], kind="mergesort")
    to_grow = inactive_idx[grow_order[:k]]

    flat_m[to_drop] = 0
    flat_m[to_grow] = 1
    return flat_m.reshape(mask.shape)
