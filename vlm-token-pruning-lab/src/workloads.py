"""Deterministic ViT patch-grid stress-test workloads for VLM token pruning.

Generates realistic 2D patch-grid representations (24x24 = 576 and 48x48 = 2304 patches)
modeling three regimes:
1. `dense_ocr`: Multi-region document/chart with high-CLS visual layout regions (header,
   bars, shaded panels), dense text/table content (~22% of patches sharing a font-stroke
   subspace), and tiny 1-4 patch target numeric needles (low global CLS saliency, weak
   coarse CLIP query alignment, high local spatial-frequency contrast against local
   whitespace padding, and distinct adjacent digit identities vulnerable to ToMe merging).
2. `multiturn_bg`: Cluttered multi-object scene with a prominent foreground subject
   queried in Turn 1 (high CLS + high Q1 alignment), diverse textured background objects
   (realistic residual variance), and a small Turn-2 background detail needle (low CLS,
   near-zero Q1 alignment, high Q2 alignment).
3. `natural_salient`: Standard natural-image VQA control baseline where the queried
   salient foreground subject aligns with both global CLS attention and Turn-1/Turn-2 queries.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np


@dataclass
class PatchGridScene:
    """A single synthetic VLM visual + query test instance."""
    workload: str
    grid_h: int
    grid_w: int
    d_feat: int
    # Visual patch embeddings [N, d_feat] (L2-normalized)
    patch_feats: np.ndarray
    # Value vectors [N, d_feat] for exact attention-output L2 evaluation
    patch_values: np.ndarray
    # Global CLS attention weights [N] (sum to 1.0)
    cls_attn: np.ndarray
    # Shallow LLM Layer-K (K=2) attention scores from Turn-1 prompt [N] (sum to 1.0)
    layer_k_attn_t1: np.ndarray
    # Turn-1 and Turn-2 cross-modal query vectors [d_feat]
    query_t1: np.ndarray
    query_t2: np.ndarray
    # Ground-truth needle patch indices (Turn-1 target, Turn-2 target)
    t1_needle_indices: np.ndarray
    t2_needle_indices: np.ndarray
    # Distinct OCR digit group IDs per patch (-1 if not an OCR digit patch)
    ocr_digit_group: np.ndarray
    # Ground-truth softmax temperature for attention computation
    attn_scale: float = 0.12


def _normalize_rows(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, eps)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def _smooth_2d_field(rng: np.random.Generator, h: int, w: int, d: int, passes: int = 3) -> np.ndarray:
    """Generate a spatially smooth 2D background feature field via box-filter passes."""
    field = rng.standard_normal((h, w, d)).astype(np.float32)
    for _ in range(passes):
        padded = np.pad(field, ((1, 1), (1, 1), (0, 0)), mode="edge")
        field = (
            padded[0:h, 0:w] + padded[0:h, 1:w + 1] + padded[0:h, 2:w + 2]
            + padded[1:h + 1, 0:w] + padded[1:h + 1, 1:w + 1] + padded[1:h + 1, 2:w + 2]
            + padded[2:h + 2, 0:w] + padded[2:h + 2, 1:w + 1] + padded[2:h + 2, 2:w + 2]
        ) / 9.0
    return field


def _add_diverse_background_regions(
    grid: np.ndarray,
    cls_logits: np.ndarray,
    rng: np.random.Generator,
    u_regions: np.ndarray,
    smooth_noise: np.ndarray,
    n_regions: int = 6,
) -> None:
    """Paint multiple distinct textured background objects/panels onto the grid."""
    h, w, _ = grid.shape
    for idx in range(n_regions):
        rh = int(rng.integers(max(3, h // 8), max(4, h // 3)))
        rw = int(rng.integers(max(3, w // 8), max(4, w // 3)))
        r0 = int(rng.integers(0, h - rh))
        c0 = int(rng.integers(0, w - rw))
        u_reg = u_regions[idx % len(u_regions)]
        grid[r0:r0 + rh, c0:c0 + rw] = (
            0.72 * u_reg[None, None, :]
            + 0.45 * smooth_noise[r0:r0 + rh, c0:c0 + rw]
        )
        cls_logits[r0:r0 + rh, c0:c0 + rw] += 0.35 + 0.25 * rng.standard_normal((rh, rw))


def generate_scene(
    workload: str,
    grid_size: int,
    seed: int,
    d_feat: int = 64,
) -> PatchGridScene:
    """Generate a deterministic PatchGridScene for the requested workload and grid size."""
    rng = np.random.default_rng(seed)
    h = w = grid_size
    n = h * w

    # Orthonormal semantic subspace basis (24 orthogonal directions in R^d_feat)
    basis_raw = rng.standard_normal((24, d_feat)).astype(np.float32)
    q_mat, _ = np.linalg.qr(basis_raw.T)
    u = q_mat.T  # [24, d_feat]
    u_bg = u[0]
    u_fg = u[1]
    u_fg_2 = u[2]
    u_text_stroke = u[3]
    u_bg_needle = u[4]
    u_digit_dirs = u[5:13]    # 8 distinct digit/character identity directions
    u_bg_regions = u[13:21]   # 8 diverse background object/layout directions
    u_chart_accent = u[21]

    smooth_noise = _smooth_2d_field(rng, h, w, d_feat, passes=3)
    smooth_noise = _normalize_rows(smooth_noise.reshape(n, d_feat)).reshape(h, w, d_feat)
    grid = 0.85 * u_bg[None, None, :] + 0.25 * smooth_noise
    cls_logits = rng.normal(0.0, 0.25, size=(h, w)).astype(np.float32)
    ocr_digit_group = np.full((h, w), -1, dtype=np.int32)

    t1_needles: List[Tuple[int, int]] = []
    t2_needles: List[Tuple[int, int]] = []

    if workload == "dense_ocr":
        # 1. Diverse document/chart layout panels (shaded regions, legends, borders)
        _add_diverse_background_regions(grid, cls_logits, rng, u_bg_regions, smooth_noise, n_regions=5)

        # 2. Large salient chart bars / title block (~18% of image, high global CLS saliency)
        r0, r1 = int(0.12 * h), int(0.52 * h)
        c0, c1 = int(0.10 * w), int(0.55 * w)
        for r in range(r0, r1):
            for c in range(c0, c1):
                grid[r, c] = (
                    0.74 * u_fg
                    + 0.38 * u_fg_2
                    + 0.25 * u_chart_accent
                    + 0.22 * smooth_noise[r, c]
                )
                cls_logits[r, c] += 3.5 + 0.35 * rng.standard_normal()

        # 3. Dense non-target body text block (~16% of image) sharing the font-stroke subspace
        # (models dense paragraphs/headers on a document page that compete with target digits)
        tr0, tr1 = int(0.58 * h), int(0.88 * h)
        tc0, tc1 = int(0.08 * w), int(0.60 * w)
        for r in range(tr0, tr1):
            for c in range(tc0, tc1):
                if (r + c) % 2 == 0:
                    d_body = u_digit_dirs[(r * 3 + c) % len(u_digit_dirs)]
                    grid[r, c] = (
                        0.84 * u_text_stroke
                        + 0.35 * d_body
                        + 0.22 * u_bg
                        + 0.12 * rng.standard_normal(d_feat)
                    )
                    cls_logits[r, c] += 0.6 + 0.2 * rng.standard_normal()

        # 4. Tiny 2-patch target numeric needles (e.g., axis tick values, footnote numbers)
        # placed in crisp white-margin/table cells so they have:
        # - Low global CLS saliency (CLS focuses on the big chart bars)
        # - High local 4-neighbor spatial-frequency contrast (sharp ink on clean cell margin)
        # - Strong shared font-stroke component (0.87 * u_text_stroke + 0.44 * d_digit),
        #   so pairwise cosine between adjacent distinct digits is ~0.77-0.84 -> aggressive ToMe
        #   merges them into a single corrupted token!
        n_clusters = 6 if grid_size == 24 else 10
        margin = 2
        placed = set()
        digit_id = 0
        attempts = 0
        while len(t1_needles) < n_clusters * 2 and attempts < 800:
            attempts += 1
            rr = int(rng.integers(margin, h - margin))
            cc = int(rng.integers(margin, w - margin - 1))
            # Place outside the main chart bar and dense body text block (e.g., right table/axis/footnotes)
            if (r0 - 2 <= rr <= r1 + 2) and (c0 - 2 <= cc <= c1 + 2):
                continue
            if (tr0 - 2 <= rr <= tr1 + 2) and (tc0 - 2 <= cc <= tc1 + 2):
                continue
            if any(abs(rr - pr) <= 2 and abs(cc - pc) <= 2 for pr, pc in placed):
                continue

            # Clean whitespace margin around the tiny 2-patch numeric cell (realistic table/axis padding)
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1, 2):
                    if 0 <= rr + dr < h and 0 <= cc + dc < w:
                        grid[rr + dr, cc + dc] = 0.94 * u_bg + 0.10 * smooth_noise[rr + dr, cc + dc]
                        cls_logits[rr + dr, cc + dc] = -0.5 + 0.1 * rng.standard_normal()

            d_a = u_digit_dirs[digit_id % len(u_digit_dirs)]
            d_b = u_digit_dirs[(digit_id + 1) % len(u_digit_dirs)]
            grid[rr, cc] = 0.87 * u_text_stroke + 0.46 * d_a + 0.08 * rng.standard_normal(d_feat)
            grid[rr, cc + 1] = 0.87 * u_text_stroke + 0.46 * d_b + 0.08 * rng.standard_normal(d_feat)

            cls_logits[rr, cc] = -0.4 + 0.1 * rng.standard_normal()
            cls_logits[rr, cc + 1] = -0.4 + 0.1 * rng.standard_normal()

            ocr_digit_group[rr, cc] = digit_id
            ocr_digit_group[rr, cc + 1] = digit_id + 1
            digit_id += 2

            placed.add((rr, cc))
            placed.add((rr, cc + 1))
            t1_needles.extend([(rr, cc), (rr, cc + 1)])

        # Coarse CLIP-like Turn-1 query ("Read the revenue chart values"):
        # aligns strongly with the chart semantics (u_fg) and moderately with text strokes,
        # while individual tiny digit needles have modest raw query score compared to chart bars!
        query_t1 = _normalize_rows(
            (0.68 * u_fg + 0.48 * u_text_stroke + 0.35 * np.mean(u_digit_dirs[:4], axis=0))[None, :]
        )[0]
        query_t2 = _normalize_rows(
            (0.30 * u_fg + 0.72 * u_text_stroke + 0.55 * np.mean(u_digit_dirs[4:], axis=0))[None, :]
        )[0]
        t2_needles = list(t1_needles)

    elif workload == "multiturn_bg":
        # 1. Cluttered realistic multi-object background (6 diverse textured regions)
        _add_diverse_background_regions(grid, cls_logits, rng, u_bg_regions, smooth_noise, n_regions=6)

        # 2. Prominent foreground subject (~16% of image, high CLS & high Turn-1 alignment)
        r0, r1 = int(0.25 * h), int(0.65 * h)
        c0, c1 = int(0.25 * w), int(0.65 * w)
        for r in range(r0, r1):
            for c in range(c0, c1):
                grid[r, c] = 0.84 * u_fg + 0.25 * smooth_noise[r, c]
                cls_logits[r, c] += 3.8 + 0.3 * rng.standard_normal()

        center_r, center_c = (r0 + r1) // 2, (c0 + c1) // 2
        t1_needles = [
            (r, c)
            for r in range(center_r - 1, center_r + 2)
            for c in range(center_c - 1, center_c + 2)
        ]

        # 3. Small Turn-2 background detail needle (2x2 = 4 patches in peripheral corner)
        # Low CLS saliency, zero alignment with Q1, ordinary residual norm (same scale as other
        # background objects), high alignment with Turn-2 query Q2.
        br = int(rng.integers(2, max(3, int(0.18 * h))))
        bc = int(rng.integers(int(0.75 * w), w - 3))
        for dr in range(2):
            for dc in range(2):
                grid[br + dr, bc + dc] = (
                    0.78 * u_bg_needle
                    + 0.35 * u_bg_regions[0]
                    + 0.20 * u_digit_dirs[(dr * 2 + dc) % len(u_digit_dirs)]
                    + 0.12 * rng.standard_normal(d_feat)
                )
                cls_logits[br + dr, bc + dc] = -0.6 + 0.1 * rng.standard_normal()
                t2_needles.append((br + dr, bc + dc))

        # Turn 1 queries ONLY the prominent foreground subject (slightly negative/zero on bg_needle)
        query_t1 = _normalize_rows((0.94 * u_fg + 0.18 * u_fg_2 - 0.10 * u_bg_needle)[None, :])[0]
        # Turn 2 queries ONLY the small background detail
        query_t2 = _normalize_rows((0.95 * u_bg_needle + 0.20 * np.mean(u_digit_dirs[:4], axis=0))[None, :])[0]

    elif workload == "natural_salient":
        # Control baseline: prominent foreground object aligns with BOTH CLS and Q1/Q2
        _add_diverse_background_regions(grid, cls_logits, rng, u_bg_regions, smooth_noise, n_regions=4)
        r0, r1 = int(0.22 * h), int(0.68 * h)
        c0, c1 = int(0.22 * w), int(0.68 * w)
        for r in range(r0, r1):
            for c in range(c0, c1):
                dist = np.hypot((r - 0.45 * h) / h, (c - 0.45 * w) / w)
                sal = max(0.0, 1.0 - 2.5 * dist)
                grid[r, c] = (0.76 + 0.20 * sal) * u_fg + 0.22 * smooth_noise[r, c]
                cls_logits[r, c] += 2.6 + 2.2 * sal + 0.2 * rng.standard_normal()

        center_r, center_c = int(0.45 * h), int(0.45 * w)
        t1_needles = [
            (r, c)
            for r in range(center_r - 1, center_r + 2)
            for c in range(center_c - 1, center_c + 2)
        ]
        t2_needles = list(t1_needles)
        query_t1 = _normalize_rows((0.95 * u_fg + 0.12 * u_fg_2)[None, :])[0]
        query_t2 = _normalize_rows((0.92 * u_fg + 0.20 * u_fg_2)[None, :])[0]
    else:
        raise ValueError(f"Unknown workload: {workload}")

    patch_feats = _normalize_rows(grid.reshape(n, d_feat)).astype(np.float32)

    v_rot_raw = rng.standard_normal((d_feat, d_feat)).astype(np.float32)
    v_rot, _ = np.linalg.qr(v_rot_raw)
    patch_values = (patch_feats @ v_rot).astype(np.float32)

    cls_attn = _softmax(cls_logits.reshape(n)).astype(np.float32)

    attn_scale = 0.12
    q1_dots = (patch_feats @ query_t1) / attn_scale
    layer_k_logits = 0.60 * cls_logits.reshape(n) + 0.40 * q1_dots
    layer_k_attn_t1 = _softmax(layer_k_logits).astype(np.float32)

    t1_idx = np.array([r * w + c for r, c in t1_needles], dtype=np.int32)
    t2_idx = np.array([r * w + c for r, c in t2_needles], dtype=np.int32)

    return PatchGridScene(
        workload=workload,
        grid_h=h,
        grid_w=w,
        d_feat=d_feat,
        patch_feats=patch_feats,
        patch_values=patch_values,
        cls_attn=cls_attn,
        layer_k_attn_t1=layer_k_attn_t1,
        query_t1=query_t1.astype(np.float32),
        query_t2=query_t2.astype(np.float32),
        t1_needle_indices=t1_idx,
        t2_needle_indices=t2_idx,
        ocr_digit_group=ocr_digit_group.reshape(n),
        attn_scale=attn_scale,
    )
