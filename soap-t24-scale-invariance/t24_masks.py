"""Exact 90-pattern Transposable 2:4 (T24) masks and Eigenbasis-Synchronized Hysteresis."""

from __future__ import annotations

from itertools import combinations
import numpy as np


def _build_transposable_24_patterns() -> np.ndarray:
    """Enumerate all 90 doubly-2-regular 4x4 binary matrices (exact T24 set)."""
    row_patterns = []
    for cols in combinations(range(4), 2):
        r = [0, 0, 0, 0]
        r[cols[0]] = 1
        r[cols[1]] = 1
        row_patterns.append(r)

    valid = []
    for r0 in row_patterns:
        for r1 in row_patterns:
            for r2 in row_patterns:
                for r3 in row_patterns:
                    mat = np.array([r0, r1, r2, r3], dtype=np.uint8)
                    if np.all(mat.sum(axis=0) == 2):
                        valid.append(mat.reshape(16))
    patterns = np.stack(valid, axis=0)
    assert patterns.shape == (90, 16), f"Expected 90 T24 patterns, got {patterns.shape}"
    return patterns


TRANSPOSABLE_24_PATTERNS_U8: np.ndarray = _build_transposable_24_patterns()
TRANSPOSABLE_24_PATTERNS_F64: np.ndarray = TRANSPOSABLE_24_PATTERNS_U8.astype(np.float64)


def is_valid_t24_mask(mask: np.ndarray) -> bool:
    """Return True iff every 4x4 block has exactly 2 nonzeros per row and per column."""
    m, n = mask.shape
    if m % 4 != 0 or n % 4 != 0:
        return False
    b = (mask != 0).astype(np.uint8).reshape(m // 4, 4, n // 4, 4).transpose(0, 2, 1, 3)
    row_ok = bool(np.all(b.sum(axis=3) == 2))
    col_ok = bool(np.all(b.sum(axis=2) == 2))
    return row_ok and col_ok


def is_valid_row24_mask(mask: np.ndarray) -> bool:
    """Return True iff every 1x4 row group has exactly 2 nonzeros."""
    m, n = mask.shape
    if n % 4 != 0:
        return False
    g = (mask != 0).astype(np.uint8).reshape(m, n // 4, 4)
    return bool(np.all(g.sum(axis=2) == 2))


def row_24_mask(weights: np.ndarray) -> np.ndarray:
    """Forward-only row-wise 2:4 magnitude mask (top-2 per 4-element row group)."""
    m, n = weights.shape
    if n % 4 != 0:
        raise ValueError(f"Column dim {n} must be divisible by 4 for 2:4 sparsity.")
    blocks = np.abs(weights).reshape(m, n // 4, 4)
    top2 = np.argpartition(blocks, -2, axis=2)[:, :, -2:]
    mask = np.zeros_like(blocks, dtype=np.float64)
    rows = np.arange(m)[:, None, None]
    grps = np.arange(n // 4)[None, :, None]
    mask[rows, grps, top2] = 1.0
    return mask.reshape(m, n)


def exact_t24_mask(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Globally Frobenius-optimal exact 90-pattern transposable 2:4 projection.

    Returns (mask_f64, pattern_ids) where pattern_ids has shape (m//4, n//4).
    """
    m, n = weights.shape
    if m % 4 != 0 or n % 4 != 0:
        raise ValueError(f"Shape {(m, n)} must be divisible by 4 for T24.")
    bm, bn = m // 4, n // 4
    w_sq = (weights * weights).reshape(bm, 4, bn, 4).transpose(0, 2, 1, 3).reshape(bm * bn, 16)
    scores = w_sq @ TRANSPOSABLE_24_PATTERNS_F64.T  # (bm*bn, 90)
    best_ids = np.argmax(scores, axis=1)
    chosen = TRANSPOSABLE_24_PATTERNS_F64[best_ids]  # (bm*bn, 16)
    mask = chosen.reshape(bm, bn, 4, 4).transpose(0, 2, 1, 3).reshape(m, n)
    return mask, best_ids.reshape(bm, bn)


class SynchronizedHysteresisT24:
    """Eigenbasis-Synchronized Hysteresis T24 mask controller.

    Combines:
      1. Exact 90-pattern 4x4 transposable 2:4 projection.
      2. EMA-smoothed squared-weight utility with relative-margin hysteresis gate tau.
      3. Eigenbasis-rotation cooldown: suppresses mask flips for `sync_cooldown` steps
         after any SOAP eigenbasis refresh so rotated AdamW moments settle without thrashing.
      4. Late-stage support lock (final `lock_frac` of steps -> 0% flips).
    """

    def __init__(
        self,
        shape: tuple[int, int],
        ema_beta: float = 0.85,
        hysteresis_tau: float = 0.08,
        sync_cooldown: int = 5,
        lock_step: int | None = None,
    ) -> None:
        m, n = shape
        if m % 4 != 0 or n % 4 != 0:
            raise ValueError(f"Shape {shape} must be divisible by 4.")
        self.shape = shape
        self.bm = m // 4
        self.bn = n // 4
        self.ema_beta = ema_beta
        self.hysteresis_tau = hysteresis_tau
        self.sync_cooldown = sync_cooldown
        self.lock_step = lock_step

        self.ema_sq: np.ndarray | None = None
        self.pattern_ids: np.ndarray | None = None
        self.mask: np.ndarray | None = None
        self.cooldown_remaining: int = 0
        self.total_flips: int = 0
        self.total_elements: int = 0
        self.step_flip_rates: list[float] = []

    def notify_eigenbasis_refresh(self) -> None:
        """Freeze mask updates during the post-refresh eigenbasis settling window."""
        self.cooldown_remaining = max(self.cooldown_remaining, self.sync_cooldown)

    def update(self, weights: np.ndarray, step: int, force_init: bool = False) -> tuple[np.ndarray, float]:
        """Update and return (mask, flip_rate) for the current step."""
        w_sq = weights * weights
        if self.ema_sq is None or force_init:
            self.ema_sq = w_sq.copy()
        else:
            self.ema_sq = self.ema_beta * self.ema_sq + (1.0 - self.ema_beta) * w_sq

        if self.mask is None or force_init:
            mask, pids = exact_t24_mask(np.sqrt(np.maximum(self.ema_sq, 0.0)))
            self.mask = mask
            self.pattern_ids = pids
            self.step_flip_rates.append(0.0)
            return self.mask, 0.0

        # Late-stage support lock
        if self.lock_step is not None and step >= self.lock_step:
            self.step_flip_rates.append(0.0)
            return self.mask, 0.0

        # Eigenbasis-rotation cooldown
        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1
            self.step_flip_rates.append(0.0)
            return self.mask, 0.0

        bm, bn = self.bm, self.bn
        blocks = self.ema_sq.reshape(bm, 4, bn, 4).transpose(0, 2, 1, 3).reshape(bm * bn, 16)
        scores = blocks @ TRANSPOSABLE_24_PATTERNS_F64.T  # (B, 90)
        best_ids = np.argmax(scores, axis=1)
        best_scores = scores[np.arange(bm * bn), best_ids]

        assert self.pattern_ids is not None
        curr_ids = self.pattern_ids.reshape(-1)
        curr_scores = scores[np.arange(bm * bn), curr_ids]

        switch = best_scores > (1.0 + self.hysteresis_tau) * curr_scores
        new_ids = np.where(switch, best_ids, curr_ids)
        chosen = TRANSPOSABLE_24_PATTERNS_F64[new_ids]
        new_mask = chosen.reshape(bm, bn, 4, 4).transpose(0, 2, 1, 3).reshape(self.shape)

        flips = int(np.sum(new_mask != self.mask))
        flip_rate = flips / float(weights.size)
        self.total_flips += flips
        self.total_elements += weights.size
        self.step_flip_rates.append(flip_rate)

        self.pattern_ids = new_ids.reshape(bm, bn)
        self.mask = new_mask
        return self.mask, flip_rate
