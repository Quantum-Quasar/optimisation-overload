"""Deterministic long-video synthetic workload generator with brief 2-second OCR/object needles."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


@dataclass
class NeedleEvent:
    """Ground-truth brief transient OCR/object event injected into a video stream."""

    needle_id: int
    shot_id: int
    start_frame: int
    end_frame: int          # exclusive
    patch_indices: np.ndarray
    needle_tokens: np.ndarray  # shape (n_needle_patches, D)
    query_tokens: np.ndarray   # shape (L_q, D)


@dataclass
class VideoWorkload:
    """Generated multi-shot video patch stream and evaluation queries."""

    frames: np.ndarray          # shape (F, P, D), float32, L2-normalized per patch
    shot_ids: np.ndarray        # shape (F,), int32
    fps: float
    needles: List[NeedleEvent]
    # Mapping needle_id -> set of frame indices belonging to the 2-second needle event
    needle_frame_sets: Dict[int, set[int]]


def _normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, 1e-8)


def generate_long_video_workload(
    n_frames: int = 3600,
    fps: float = 2.0,
    n_shots: int = 60,
    n_patches: int = 64,
    dim: int = 64,
    n_needles: int = 40,
    needle_duration_sec: float = 2.0,
    n_needle_patches: int = 2,
    n_query_tokens: int = 8,
    bg_jitter_std: float = 0.045,
    seed: int = 2026,
) -> VideoWorkload:
    """Generate a deterministic multi-shot video with brief 2-second small-region OCR needles.

    Design properties:
    - `n_shots` stationary shots (each ~60 frames = 30s at 2 FPS) with realistic low-amplitude
      camera/lighting jitter (`bg_jitter_std`) across frames.
    - `n_needles` brief 2-second OCR/object needles (`needle_frames = int(fps * 2.0) = 4` frames)
      occupying only `n_needle_patches / n_patches` (e.g. 2/64 = 3.125%) of the spatial grid.
    - Each OCR needle has a distinct, high-contrast visual patch signature nearly orthogonal to
      the shot's background patches, representing a brief on-screen error code, slide footnote,
      license plate, or stock ticker.
    - Each query has `n_query_tokens` ColPali-style tokens: 3 fine-grained OCR tokens aligned
      with the needle's patches plus `n_query_tokens - 3` generic/weak background context tokens.
    """
    rng = np.random.default_rng(seed)

    # 1. Generate distinct shot prototypes (each shot has P background patch embeddings)
    # Use a low-rank spatial + shot structure so background patches within a shot are coherent
    # while distinct across shots.
    shot_len = n_frames // n_shots
    shot_ids = np.zeros(n_frames, dtype=np.int32)
    frames = np.zeros((n_frames, n_patches, dim), dtype=np.float32)

    # Shared low-dimensional background subspace (first 24 dims) + shot-specific directions
    for s in range(n_shots):
        start = s * shot_len
        end = n_frames if s == n_shots - 1 else (s + 1) * shot_len
        shot_ids[start:end] = s

        # Base scene prototype for this shot (P, D)
        scene_global = rng.standard_normal((1, dim)).astype(np.float32)
        patch_local = rng.standard_normal((n_patches, dim)).astype(np.float32) * 0.55
        base_frame = _normalize_rows(scene_global + patch_local)

        # Add small temporal drift + per-frame camera/lighting jitter
        n_s = end - start
        jitter = rng.standard_normal((n_s, n_patches, dim)).astype(np.float32) * bg_jitter_std
        # Small global illumination flicker (creates ~0.02-0.03 global cosine noise)
        illum = rng.standard_normal((n_s, 1, dim)).astype(np.float32) * (bg_jitter_std * 0.6)
        shot_frames = _normalize_rows(base_frame[None, :, :] + jitter + illum)
        frames[start:end] = shot_frames

    # 2. Inject brief 2-second OCR/object needles inside shots (strictly away from shot cuts)
    needle_len = max(1, int(round(needle_duration_sec * fps)))
    needles: List[NeedleEvent] = []
    needle_frame_sets: Dict[int, set[int]] = {}

    # Choose `n_needles` distinct shots to host one brief needle each
    chosen_shots = rng.choice(n_shots, size=min(n_needles, n_shots), replace=False)
    chosen_shots.sort()

    for nid, s in enumerate(chosen_shots):
        s_start = int(s * shot_len)
        s_end = n_frames if s == n_shots - 1 else int((s + 1) * shot_len)
        # Place needle strictly inside the shot (at least 6 frames after shot boundary)
        margin = 6
        low = s_start + margin
        high = max(low + 1, s_end - needle_len - margin)
        t_start = int(rng.integers(low, high))
        t_end = t_start + needle_len

        # Pick `n_needle_patches` small-region spatial patch indices
        patch_idx = rng.choice(n_patches, size=n_needle_patches, replace=False)
        patch_idx.sort()

        # Construct high-contrast OCR needle patch vectors orthogonalized against the shot's mean
        shot_mean = np.mean(frames[s_start], axis=0, keepdims=True)
        shot_mean = _normalize_rows(shot_mean)
        raw_ocr = rng.standard_normal((n_needle_patches, dim)).astype(np.float32)
        # Orthogonalize against shot_mean so it is a genuine visual surprise
        raw_ocr = raw_ocr - (raw_ocr @ shot_mean.T) * shot_mean
        needle_vecs = _normalize_rows(raw_ocr)

        # Inject into the `needle_len` frames with slight frame-to-frame noise
        for t in range(t_start, t_end):
            n_noise = rng.standard_normal((n_needle_patches, dim)).astype(np.float32) * 0.03
            frames[t, patch_idx] = _normalize_rows(needle_vecs + n_noise)

        # Build multi-token ColPali query:
        # 3 sharp OCR tokens matching the needle patches + remaining generic scene/noise tokens
        n_ocr_q = min(3, n_query_tokens)
        q_list = []
        for qi in range(n_ocr_q):
            src_vec = needle_vecs[qi % n_needle_patches]
            q_noise = rng.standard_normal(dim).astype(np.float32) * 0.08
            q_list.append(_normalize_rows((src_vec + q_noise)[None, :])[0])
        for _ in range(n_query_tokens - n_ocr_q):
            # Generic query token weakly correlated with background
            g_vec = rng.standard_normal(dim).astype(np.float32) * 0.8 + shot_mean[0] * 0.25
            q_list.append(_normalize_rows(g_vec[None, :])[0])
        query_tokens = np.stack(q_list, axis=0).astype(np.float32)

        needles.append(
            NeedleEvent(
                needle_id=nid,
                shot_id=int(s),
                start_frame=t_start,
                end_frame=t_end,
                patch_indices=patch_idx,
                needle_tokens=needle_vecs,
                query_tokens=query_tokens,
            )
        )
        needle_frame_sets[nid] = set(range(t_start, t_end))

    return VideoWorkload(
        frames=frames,
        shot_ids=shot_ids,
        fps=fps,
        needles=needles,
        needle_frame_sets=needle_frame_sets,
    )
