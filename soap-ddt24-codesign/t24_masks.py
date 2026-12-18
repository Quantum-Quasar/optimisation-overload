"""Exact 90-pattern Transposable 2:4 (T24) mask primitives, hysteresis gate,
hardware-validity verifier, and rotated-basis sparsity destruction test.

All matrices using T24 must have dimensions divisible by 4.
"""

from __future__ import annotations

import numpy as np


def _enumerate_transposable_24_patterns() -> np.ndarray:
    """Enumerate all 90 valid 4x4 doubly-2-regular (transposable 2:4) binary matrices.

    Returns:
        Array of shape (90, 16) with dtype uint8, where each row is a flattened 4x4 mask
        having exactly 2 ones per row and 2 ones per column.
    """
    valid_rows = []
    for r in range(16):
        bits = [(r >> c) & 1 for c in range(4)]
        if sum(bits) == 2:
            valid_rows.append(bits)

    patterns = []
    for r0 in valid_rows:
        for r1 in valid_rows:
            for r2 in valid_rows:
                # r3 is uniquely determined if col sums of r0+r1+r2 are in {1, 2}
                col_sums = [r0[c] + r1[c] + r2[c] for c in range(4)]
                if all(s in (1, 2) for s in col_sums):
                    r3 = [2 - s for s in col_sums]
                    if sum(r3) == 2:
                        patterns.append(r0 + r1 + r2 + r3)

    arr = np.array(patterns, dtype=np.uint8)
    assert arr.shape == (90, 16), f"Expected 90 T24 patterns, got {arr.shape}"
    return arr


TRANSPOSABLE_24_PATTERNS_U8: np.ndarray = _enumerate_transposable_24_patterns()
TRANSPOSABLE_24_PATTERNS_F64: np.ndarray = TRANSPOSABLE_24_PATTERNS_U8.astype(np.float64)


def reshape_to_4x4_blocks(W: np.ndarray) -> np.ndarray:
    """Reshape (M, N) array into (B, 16) flattened 4x4 blocks."""
    M, N = W.shape
    if M % 4 != 0 or N % 4 != 0:
        raise ValueError(f"T24 requires dimensions divisible by 4, got {W.shape}")
    return W.reshape(M // 4, 4, N // 4, 4).transpose(0, 2, 1, 3).reshape(-1, 16)


def unreshape_from_4x4_blocks(blocks: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Inverse of reshape_to_4x4_blocks."""
    M, N = shape
    return blocks.reshape(M // 4, N // 4, 4, 4).transpose(0, 2, 1, 3).reshape(M, N)


def exact_transposable_24_mask(
    W: np.ndarray,
    score_override: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Globally Frobenius-optimal 4x4 transposable 2:4 mask via single GEMM.

    Args:
        W: Weight matrix of shape (M, N) with M, N divisible by 4.
        score_override: Optional non-negative importance scores of shape (M, N).
            If None, uses W^2 (Frobenius-optimal).

    Returns:
        mask: Binary float64 mask of shape (M, N) with values in {0.0, 1.0}.
        pattern_ids: int64 array of shape (M//4 * N//4,) with chosen pattern index in [0, 89].
    """
    scores = (W * W) if score_override is None else score_override
    blocks = reshape_to_4x4_blocks(scores)  # (B, 16)
    pattern_scores = blocks @ TRANSPOSABLE_24_PATTERNS_F64.T  # (B, 90)
    pattern_ids = np.argmax(pattern_scores, axis=1)
    mask_blocks = TRANSPOSABLE_24_PATTERNS_F64[pattern_ids]  # (B, 16)
    mask = unreshape_from_4x4_blocks(mask_blocks, W.shape)
    return mask, pattern_ids


def hysteresis_transposable_24_mask(
    scores: np.ndarray,
    prev_pattern_ids: np.ndarray | None,
    tau: float = 0.08,
) -> tuple[np.ndarray, np.ndarray]:
    """Relative-margin hysteresis T24 projection:
    Switches block b from p_prev to p_best only if
        U[b, p_best] > (1 + tau) * U[b, p_prev].
    """
    blocks = reshape_to_4x4_blocks(scores)  # (B, 16)
    pattern_scores = blocks @ TRANSPOSABLE_24_PATTERNS_F64.T  # (B, 90)
    best_ids = np.argmax(pattern_scores, axis=1)

    if prev_pattern_ids is None:
        chosen_ids = best_ids
    else:
        b_idx = np.arange(blocks.shape[0])
        best_vals = pattern_scores[b_idx, best_ids]
        prev_vals = pattern_scores[b_idx, prev_pattern_ids]
        switch = best_vals > (1.0 + tau) * prev_vals
        chosen_ids = np.where(switch, best_ids, prev_pattern_ids)

    mask_blocks = TRANSPOSABLE_24_PATTERNS_F64[chosen_ids]
    mask = unreshape_from_4x4_blocks(mask_blocks, scores.shape)
    return mask, chosen_ids


def verify_t24_hardware_validity(W_or_mask: np.ndarray, tol: float = 1e-12) -> dict:
    """Check whether a matrix satisfies hardware transposable 2:4 sparsity
    (every 4x4 block has <= 2 nonzeros per row and <= 2 nonzeros per column,
    and exact-T24 has == 2 per row and == 2 per column).
    """
    M, N = W_or_mask.shape
    if M % 4 != 0 or N % 4 != 0:
        return {"valid": False, "valid_block_frac": 0.0, "exact_block_frac": 0.0, "total_blocks": 0}
    nz = (np.abs(W_or_mask) > tol).astype(np.int32)
    blocks = nz.reshape(M // 4, 4, N // 4, 4).transpose(0, 2, 1, 3).reshape(-1, 4, 4)
    row_sums = blocks.sum(axis=2)  # (B, 4)
    col_sums = blocks.sum(axis=1)  # (B, 4)
    valid_blocks = np.all(row_sums <= 2, axis=1) & np.all(col_sums <= 2, axis=1)
    exact_blocks = np.all(row_sums == 2, axis=1) & np.all(col_sums == 2, axis=1)
    B = blocks.shape[0]
    return {
        "valid": bool(np.all(valid_blocks)),
        "exact_t24": bool(np.all(exact_blocks)),
        "valid_block_frac": float(np.mean(valid_blocks)),
        "exact_block_frac": float(np.mean(exact_blocks)),
        "nonzero_frac": float(np.mean(nz)),
        "total_blocks": int(B),
    }


def mask_flip_rate(prev_mask: np.ndarray | None, curr_mask: np.ndarray) -> float:
    """Fraction of matrix entries whose binary mask flipped between steps."""
    if prev_mask is None:
        return 0.0
    return float(np.mean(prev_mask != curr_mask))


def test_rotated_basis_destroys_t24(seed: int = 42, dim: int = 32) -> dict:
    """Demonstrate Dead End F2: applying 2:4 pruning inside the rotated Kronecker
    eigenbasis Q_L^T W Q_R and rotating back Q_L M_rot Q_R^T destroys physical 2:4
    hardware layout in standard coordinates.
    """
    rng = np.random.default_rng(seed)
    W = rng.standard_normal((dim, dim))
    # Random orthogonal Kronecker eigenbases
    Q_L, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    Q_R, _ = np.linalg.qr(rng.standard_normal((dim, dim)))

    # Rotate into Kronecker eigenbasis and apply exact T24
    W_rot = Q_L.T @ W @ Q_R
    M_rot, _ = exact_transposable_24_mask(W_rot)
    W_rot_sparse = M_rot * W_rot
    rot_validity = verify_t24_hardware_validity(W_rot_sparse)

    # Rotate back to standard coordinates for hardware GEMM execution
    W_phys = Q_L @ W_rot_sparse @ Q_R.T
    phys_validity = verify_t24_hardware_validity(W_phys)

    # Compare against standard-coordinate T24
    M_std, _ = exact_transposable_24_mask(W)
    W_std_sparse = M_std * W
    std_validity = verify_t24_hardware_validity(W_std_sparse)

    return {
        "dim": dim,
        "rotated_basis_valid_frac": rot_validity["valid_block_frac"],
        "physical_after_unrotate_valid_frac": phys_validity["valid_block_frac"],
        "physical_after_unrotate_nonzero_frac": phys_validity["nonzero_frac"],
        "standard_coord_valid_frac": std_validity["valid_block_frac"],
        "standard_coord_nonzero_frac": std_validity["nonzero_frac"],
    }
