"""Deterministic multi-frame video and multi-page document VLM stress workloads.

Generates realistic T-frame x 24x24 (576 patches/frame) visual token streams scaling
from 16 frames (9,216 tokens) up to 64 frames (36,864 tokens) across three regimes:

1. `video_transient_ocr`:
   - Static / slowly-drifting multi-region background (~88-92% temporal redundancy).
   - Persistent static UI/watermark/HUD high-contrast icons (10 isolated 1-patch icons
     present on every frame -> saturates spatial-only Loop-1 HF anchors at R=5%, but has
     near-zero temporal surprise Delta_t ~ 0).
   - Prominent moving foreground object (high global CLS saliency, ~6-8% active delta).
   - 1-frame transient OCR / text needle events (2-patch distinct-digit needles)
     appearing ONLY on specific non-uniform frames (t* not divisible by 4 or 8),
     so uniform temporal subsampling misses them completely.
   - Turn-2 orthogonal background detail (3x3 textured region in a distinct frame interval,
     orthogonal to Q1, low CLS, high Q2 alignment) testing cross-frame reversible paging.

2. `video_fast_pan`:
   - Fast horizontal camera pan (shifting spatial coordinates by 2 patches/frame).
   - A tracked target object moves across frames with consistent appearance features
     but distinct spatial coordinates (r, c_t).
   - Exposes naive temporal token merging across frames, which fuses tokens from
     different spatial positions and blurs spatial-temporal localization coordinates.

3. `multipage_doc_stream`:
   - Multi-page slide deck / PDF stream where consecutive pages share a recurring
     slide template (header/footer/bullet-icon markers ~82-88% static overlap), while
     unique numeric table cells appear on individual non-uniform pages.
   - Turn 1 queries transient numeric tables; Turn 2 queries a different page's orthogonal
     chart/diagram detail.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np


@dataclass
class VideoStreamScene:
    """A deterministic multi-frame / multi-page VLM visual + multi-turn query stream."""
    workload: str
    n_frames: int
    grid_h: int
    grid_w: int
    d_feat: int
    # Visual patch embeddings [T, P, d_feat] (L2-normalized, P = H * W)
    frame_feats: np.ndarray
    # Value vectors [T, P, d_feat] for exact attention-output L2 evaluation
    frame_values: np.ndarray
    # Global per-frame CLS attention weights [T, P]
    cls_attn: np.ndarray
    # Turn-1 and Turn-2 cross-modal query vectors [d_feat]
    query_t1: np.ndarray
    query_t2: np.ndarray
    # Flat global token indices (t * P + p) for Turn-1 transient OCR needles
    t1_needle_indices: np.ndarray
    # Frame indices where Turn-1 transient events occur
    t1_event_frames: List[int]
    # Flat global token indices (t * P + p) for Turn-2 cross-frame background needles
    t2_needle_indices: np.ndarray
    # Frame indices where Turn-2 target resides
    t2_event_frames: List[int]
    # Distinct OCR digit group ID per global token (-1 if non-OCR)
    ocr_digit_group: np.ndarray
    # Ground-truth spatial coordinates [N, 2] = (row, col) for each global token
    spatial_coords: np.ndarray
    # Tracked moving object token indices (for fast-pan coordinate localization evaluation)
    tracked_object_indices: np.ndarray
    # Softmax temperature
    attn_scale: float = 0.14


def _normalize_rows(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, eps)


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def _smooth_2d_field(rng: np.random.Generator, h: int, w: int, d: int, passes: int = 2) -> np.ndarray:
    field = rng.standard_normal((h, w, d)).astype(np.float32)
    for _ in range(passes):
        padded = np.pad(field, ((1, 1), (1, 1), (0, 0)), mode="edge")
        field = (
            padded[0:h, 0:w] + padded[0:h, 1:w + 1] + padded[0:h, 2:w + 2]
            + padded[1:h + 1, 0:w] + padded[1:h + 1, 1:w + 1] + padded[1:h + 1, 2:w + 2]
            + padded[2:h + 2, 0:w] + padded[2:h + 2, 1:w + 1] + padded[2:h + 2, 2:w + 2]
        ) / 9.0
    return field


def _add_static_ui_icons(
    frames: np.ndarray,
    u_bg: np.ndarray,
    u_icon: np.ndarray,
    h: int,
    w: int,
) -> None:
    """Place 10 persistent static 1-patch high-contrast UI/HUD icons present on EVERY frame.

    These mimic channel logos, corner timestamps, or slide template bullet markers:
    high 5x5 spatial HF contrast on every frame, but near-zero temporal surprise Delta_t.
    """
    icon_positions = [
        (1, 2), (1, 7), (1, 12), (1, 17), (1, 21),
        (h - 2, 2), (h - 2, 7), (h - 2, 12), (h - 2, 17), (h - 2, 21),
    ]
    for ir, ic in icon_positions:
        if 1 <= ir < h - 1 and 1 <= ic < w - 1:
            frames[:, ir - 1:ir + 2, ic - 1:ic + 2] = 0.94 * u_bg
            frames[:, ir, ic] = 0.96 * u_icon


def generate_video_scene(
    workload: str,
    n_frames: int = 16,
    grid_size: int = 24,
    seed: int = 2026,
    d_feat: int = 32,
) -> VideoStreamScene:
    """Generate a deterministic VideoStreamScene with T frames x grid_size^2 patches."""
    rng = np.random.default_rng(seed)
    h = w = grid_size
    p = h * w
    n_total = n_frames * p

    # Orthonormal semantic basis (24 orthogonal directions in R^d_feat)
    basis_raw = rng.standard_normal((24, d_feat)).astype(np.float32)
    q_mat, _ = np.linalg.qr(basis_raw.T)
    u = q_mat.T  # [24, d_feat]
    u_bg = u[0]
    u_fg = u[1]
    u_fg_2 = u[2]
    u_text_stroke = u[3]
    u_t2_target = u[4]
    u_digit_dirs = u[5:13]    # 8 distinct digit directions
    u_bg_regions = u[13:19]   # 6 static background layout regions
    u_pan_obj = u[19]
    u_page_accent = u[20]
    u_static_icon = u[21]

    # Base static 2D background layout shared across frames (high temporal redundancy)
    smooth_bg = _smooth_2d_field(rng, h, w, d_feat, passes=2)
    smooth_bg = _normalize_rows(smooth_bg.reshape(p, d_feat)).reshape(h, w, d_feat)
    base_grid = 0.88 * u_bg[None, None, :] + 0.22 * smooth_bg
    base_cls = rng.normal(0.0, 0.2, size=(h, w)).astype(np.float32)

    # Paint 4 static textured background regions
    for idx in range(4):
        rh = max(3, h // 5)
        rw = max(3, w // 5)
        r0 = int(rng.integers(3, h - rh - 3))
        c0 = int(rng.integers(2, w - rw - 2))
        base_grid[r0:r0 + rh, c0:c0 + rw] = (
            0.78 * u_bg_regions[idx][None, None, :]
            + 0.35 * smooth_bg[r0:r0 + rh, c0:c0 + rw]
        )
        base_cls[r0:r0 + rh, c0:c0 + rw] += 0.35

    frames = np.broadcast_to(base_grid[None, :, :, :], (n_frames, h, w, d_feat)).copy()
    # Small temporal sensor noise (~0.015 L2) so static patches have cos > 0.998
    frames += rng.normal(0.0, 0.008, size=frames.shape).astype(np.float32)
    cls_logits = np.broadcast_to(base_cls[None, :, :], (n_frames, h, w)).copy()

    ocr_digit_group = np.full((n_frames, h, w), -1, dtype=np.int32)
    t1_needles: List[Tuple[int, int, int]] = []
    t2_needles: List[Tuple[int, int, int]] = []
    t1_event_frames: List[int] = []
    t2_event_frames: List[int] = []
    tracked_obj: List[Tuple[int, int, int]] = []

    if workload == "video_transient_ocr":
        # 0. Persistent static UI/HUD icons (high spatial HF on every frame, ~0 temporal surprise)
        _add_static_ui_icons(frames, u_bg, u_static_icon, h, w)

        # 1. Prominent moving foreground subject (6x6 block, ~6.25% of frame, high CLS saliency)
        #    moves by 1 patch every 2 frames -> realistic ~7-10% active temporal delta
        for t in range(n_frames):
            fr0 = 5 + (t // 6) % 5
            fc0 = 3 + (t // 2) % 9
            frames[t, fr0:fr0 + 6, fc0:fc0 + 6] = (
                0.85 * u_fg + 0.25 * u_fg_2 + 0.15 * smooth_bg[fr0:fr0 + 6, fc0:fc0 + 6]
            )
            cls_logits[t, fr0:fr0 + 6, fc0:fc0 + 6] += 3.6

        # 2. Transient 1-frame OCR events appearing on odd/non-stride-4 frames
        if n_frames <= 16:
            t1_event_frames = [3, 11]
        elif n_frames <= 32:
            t1_event_frames = [3, 13, 25]
        else:
            t1_event_frames = [3, 19, 37, 53]
        t1_event_frames = [t for t in t1_event_frames if t < n_frames]

        digit_id = 0
        for ev_idx, t_ev in enumerate(t1_event_frames):
            rr = 4 + (ev_idx * 4) % (h - 9)
            cc = w - 6 + (ev_idx % 2)
            frames[t_ev, rr - 1:rr + 2, cc - 1:cc + 3] = 0.94 * u_bg
            cls_logits[t_ev, rr - 1:rr + 2, cc - 1:cc + 3] = -0.5

            d_a = u_digit_dirs[digit_id % len(u_digit_dirs)]
            d_b = u_digit_dirs[(digit_id + 1) % len(u_digit_dirs)]
            frames[t_ev, rr, cc] = 0.86 * u_text_stroke + 0.48 * d_a + 0.05 * rng.standard_normal(d_feat)
            frames[t_ev, rr, cc + 1] = 0.86 * u_text_stroke + 0.48 * d_b + 0.05 * rng.standard_normal(d_feat)
            cls_logits[t_ev, rr, cc] = -0.4
            cls_logits[t_ev, rr, cc + 1] = -0.4
            ocr_digit_group[t_ev, rr, cc] = digit_id
            ocr_digit_group[t_ev, rr, cc + 1] = digit_id + 1
            digit_id += 2
            t1_needles.extend([(t_ev, rr, cc), (t_ev, rr, cc + 1)])

        # 3. Turn-2 orthogonal background detail (4x4 smooth region in a distinct frame interval,
        #    low spatial HF, low CLS, negative/zero Q1 alignment, high Q2 alignment)
        t2_start = min(n_frames - 1, max(1, (3 * n_frames) // 4 + 1))
        t2_event_frames = sorted(set([t2_start, min(n_frames - 1, t2_start + 1)]))
        br, bc = h - 8, 2
        for t2 in t2_event_frames:
            for dr in range(4):
                for dc in range(4):
                    frames[t2, br + dr, bc + dc] = (
                        0.82 * u_t2_target
                        + 0.35 * u_bg_regions[1]
                        + 0.15 * smooth_bg[br + dr, bc + dc]
                    )
                    cls_logits[t2, br + dr, bc + dc] = -0.6
            # Track the inner 2x2 core as the Turn-2 needle (smooth interior -> low HF contrast!)
            for dr in (1, 2):
                for dc in (1, 2):
                    t2_needles.append((t2, br + dr, bc + dc))

        query_t1 = _normalize_rows(
            (0.68 * u_fg + 0.48 * u_text_stroke + 0.30 * np.mean(u_digit_dirs[:4], axis=0) - 0.15 * u_t2_target)[None, :]
        )[0]
        query_t2 = _normalize_rows(
            (0.95 * u_t2_target + 0.18 * u_bg_regions[1])[None, :]
        )[0]

    elif workload == "video_fast_pan":
        # Fast horizontal camera pan: background shifts by 2 cols/frame and a distinct
        # 2x2 tracked object moves across columns c_t = 2 + (t * 2) % (w - 5)
        for t in range(n_frames):
            shift = (t * 2) % w
            frames[t] = np.roll(base_grid, shift=shift, axis=1) + rng.normal(
                0.0, 0.008, size=(h, w, d_feat)
            ).astype(np.float32)
            obj_r = h // 2 - 1
            obj_c = 2 + (t * 2) % (w - 5)
            for dr in range(2):
                for dc in range(2):
                    frames[t, obj_r + dr, obj_c + dc] = (
                        0.92 * u_pan_obj + 0.18 * u_fg + 0.04 * rng.standard_normal(d_feat)
                    )
                    cls_logits[t, obj_r + dr, obj_c + dc] += 3.2
                    tracked_obj.append((t, obj_r + dr, obj_c + dc))

        t_ev = min(5, n_frames - 1)
        t1_event_frames = [t_ev]
        rr, cc = 3, w - 6
        frames[t_ev, rr - 1:rr + 2, cc - 1:cc + 3] = 0.94 * u_bg
        frames[t_ev, rr, cc] = 0.86 * u_text_stroke + 0.48 * u_digit_dirs[0]
        frames[t_ev, rr, cc + 1] = 0.86 * u_text_stroke + 0.48 * u_digit_dirs[1]
        ocr_digit_group[t_ev, rr, cc] = 0
        ocr_digit_group[t_ev, rr, cc + 1] = 1
        t1_needles = [(t_ev, rr, cc), (t_ev, rr, cc + 1)]
        t2_event_frames = [max(0, n_frames - 2)]
        t2_needles = [(t2_event_frames[0], h // 2 - 1, 2 + (t2_event_frames[0] * 2) % (w - 5))]

        query_t1 = _normalize_rows((0.75 * u_pan_obj + 0.50 * u_text_stroke)[None, :])[0]
        query_t2 = _normalize_rows((0.90 * u_pan_obj + 0.20 * u_fg)[None, :])[0]

    elif workload == "multipage_doc_stream":
        # Multi-page slide/PDF deck: persistent header + template bullet icons across all pages,
        # ~7% page-specific body chart per page, and 1-page transient target numeric tables.
        _add_static_ui_icons(frames, u_bg, u_static_icon, h, w)
        for t in range(n_frames):
            frames[t, 2:4, 2:w - 2] = 0.85 * u_fg + 0.25 * u_page_accent
            cls_logits[t, 2:4, 2:w - 2] += 2.8
            pr0 = 6 + (t % 3) * 3
            pc0 = 4 + (t % 4) * 3
            frames[t, pr0:pr0 + 5, pc0:pc0 + 5] = (
                0.78 * u_bg_regions[t % len(u_bg_regions)] + 0.30 * u_page_accent
            )
            cls_logits[t, pr0:pr0 + 5, pc0:pc0 + 5] += 1.5

        t1_event_frames = [t for t in [2, 9, 17, 35, 51] if t < n_frames]
        digit_id = 0
        for ev_idx, t_ev in enumerate(t1_event_frames):
            rr = h - 6
            cc = 4 + (ev_idx * 4) % (w - 8)
            frames[t_ev, rr - 1:rr + 2, cc - 1:cc + 3] = 0.94 * u_bg
            frames[t_ev, rr, cc] = 0.86 * u_text_stroke + 0.48 * u_digit_dirs[digit_id % len(u_digit_dirs)]
            frames[t_ev, rr, cc + 1] = 0.86 * u_text_stroke + 0.48 * u_digit_dirs[(digit_id + 1) % len(u_digit_dirs)]
            cls_logits[t_ev, rr, cc] = -0.4
            cls_logits[t_ev, rr, cc + 1] = -0.4
            ocr_digit_group[t_ev, rr, cc] = digit_id
            ocr_digit_group[t_ev, rr, cc + 1] = digit_id + 1
            digit_id += 2
            t1_needles.extend([(t_ev, rr, cc), (t_ev, rr, cc + 1)])

        t2_page = max(1, n_frames - 3)
        t2_event_frames = [t2_page]
        br, bc = 6, w - 6
        for dr in range(4):
            for dc in range(4):
                frames[t2_page, br + dr, bc + dc] = 0.86 * u_t2_target + 0.25 * u_page_accent
                cls_logits[t2_page, br + dr, bc + dc] = -0.5
        for dr in (1, 2):
            for dc in (1, 2):
                t2_needles.append((t2_page, br + dr, bc + dc))

        query_t1 = _normalize_rows(
            (0.62 * u_fg + 0.52 * u_text_stroke + 0.30 * np.mean(u_digit_dirs[:4], axis=0) - 0.15 * u_t2_target)[None, :]
        )[0]
        query_t2 = _normalize_rows((0.94 * u_t2_target + 0.20 * u_page_accent)[None, :])[0]
    else:
        raise ValueError(f"Unknown video workload: {workload}")

    frame_feats = _normalize_rows(frames.reshape(n_frames, p, d_feat)).astype(np.float32)

    v_rot_raw = rng.standard_normal((d_feat, d_feat)).astype(np.float32)
    v_rot, _ = np.linalg.qr(v_rot_raw)
    frame_values = (frame_feats @ v_rot).astype(np.float32)
    cls_attn = _softmax_rows(cls_logits.reshape(n_frames, p)).astype(np.float32)

    rr_grid, cc_grid = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    single_coords = np.stack([rr_grid.reshape(p), cc_grid.reshape(p)], axis=-1)
    spatial_coords = np.tile(single_coords, (n_frames, 1))

    t1_idx = np.array([t * p + r * w + c for t, r, c in t1_needles], dtype=np.int32)
    t2_idx = np.array([t * p + r * w + c for t, r, c in t2_needles], dtype=np.int32)
    tracked_idx = np.array([t * p + r * w + c for t, r, c in tracked_obj], dtype=np.int32)

    return VideoStreamScene(
        workload=workload,
        n_frames=n_frames,
        grid_h=h,
        grid_w=w,
        d_feat=d_feat,
        frame_feats=frame_feats,
        frame_values=frame_values,
        cls_attn=cls_attn,
        query_t1=query_t1.astype(np.float32),
        query_t2=query_t2.astype(np.float32),
        t1_needle_indices=t1_idx,
        t1_event_frames=t1_event_frames,
        t2_needle_indices=t2_idx,
        t2_event_frames=t2_event_frames,
        ocr_digit_group=ocr_digit_group.reshape(n_total),
        spatial_coords=spatial_coords,
        tracked_object_indices=tracked_idx,
    )
