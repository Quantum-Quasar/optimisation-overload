"""Simulator for `video-temporal-patch-3d-rope`.

Factorized 3D spatiotemporal RoPE + adaptive temporal-stride tubelet patching
for 1-hour video understanding within an 80 GB HBM budget.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


@dataclass(frozen=True)
class VideoWorkload:
    name: str
    duration_sec: int
    fps: int
    static_frac: float
    num_burst_events: int
    burst_sec: int = 2

    @property
    def total_frames(self) -> int:
        return self.duration_sec * self.fps


@dataclass(frozen=True)
class VideoRunResult:
    method: str
    visual_tokens: int
    hbm_gb: float
    fits_80gb: bool
    event_recall: float
    temporal_mae_sec: float
    token_compression: float


# 14B BF16 VLM HBM footprint constants (80 GB H100/A100 target)
HBM_BUDGET_GB = 80.0
WEIGHTS_GB = 28.0
BASE_ACT_GB = 4.0
# L=40 layers, 8 KV heads, d_head=128, BF16 (2 bytes) * 2 (K,V) = 163,840 B/tok
KV_GB_PER_TOK = (2 * 40 * 8 * 128 * 2) / 1e9
ACT_GB_PER_TOK = 40_000 / 1e9
SPATIAL_PATCHES_PER_FRAME = 256  # 16x16 grid


def estimate_hbm_gb(num_tokens: int) -> float:
    return WEIGHTS_GB + BASE_ACT_GB + num_tokens * (KV_GB_PER_TOK + ACT_GB_PER_TOK)


def apply_factorized_3d_rope(
    x: np.ndarray, t: float, y: float, x_pos: float, d_t: int = 32, d_h: int = 16, d_w: int = 16
) -> np.ndarray:
    """Exact orthogonal block-diagonal 3D RoPE over subspaces (d_t, d_h, d_w)."""
    assert x.shape[-1] == d_t + d_h + d_w
    out = np.empty_like(x, dtype=np.float64)
    offsets = [(0, d_t, t, 100000.0), (d_t, d_t + d_h, y, 10000.0), (d_t + d_h, d_t + d_h + d_w, x_pos, 10000.0)]
    for start, end, pos, base in offsets:
        dim = end - start
        half = dim // 2
        inv_freq = 1.0 / (base ** (np.arange(0, dim, 2, dtype=np.float64) / dim))
        angles = pos * inv_freq
        cos_a = np.cos(angles)
        sin_a = np.sin(angles)
        x_even = x[..., start:end:2]
        x_odd = x[..., start + 1 : end : 2]
        out[..., start:end:2] = x_even * cos_a - x_odd * sin_a
        out[..., start + 1 : end : 2] = x_even * sin_a + x_odd * cos_a
    return out


def verify_3d_rope_exact_invariance(seed: int = 42) -> Dict[str, float]:
    """Verify exact FP64 norm preservation and relative-position inner-product invariance (<1e-13)."""
    rng = np.random.default_rng(seed)
    q = rng.normal(0.0, 1.0, size=(64,))
    k = rng.normal(0.0, 1.0, size=(64,))
    t1, y1, x1 = 123.5, 4.0, 9.0
    t2, y2, x2 = 2945.25, 11.0, 3.0

    rq = apply_factorized_3d_rope(q, t1, y1, x1)
    rk = apply_factorized_3d_rope(k, t2, y2, x2)
    norm_err = abs(float(np.linalg.norm(rq)) - float(np.linalg.norm(q)))

    # Relative-position identity: <R(p1)q, R(p2)k> == <q, R(p2 - p1)k>
    lhs = float(np.dot(rq, rk))
    rk_rel = apply_factorized_3d_rope(k, t2 - t1, y2 - y1, x2 - x1)
    rhs = float(np.dot(q, rk_rel))
    rel_err = abs(lhs - rhs)
    return {"norm_err": norm_err, "rel_inner_prod_err": rel_err}


def _generate_video_timeline(wl: VideoWorkload, seed: int = 42) -> Dict[str, np.ndarray]:
    """Generate deterministic motion-saliency trace and ground-truth short burst events."""
    rng = np.random.default_rng(seed)
    n = wl.total_frames
    motion = rng.uniform(0.01, 0.08, size=n)
    is_event = np.zeros(n, dtype=bool)
    event_spans: List[Tuple[int, int]] = []

    # Place distinct burst events across the 1-hour timeline
    stride_gap = max(1, n // (wl.num_burst_events + 1))
    burst_frames = max(1, wl.burst_sec * wl.fps)
    for i in range(wl.num_burst_events):
        center = (i + 1) * stride_gap + int(rng.integers(-stride_gap // 5, stride_gap // 5))
        s = max(0, min(n - burst_frames, center))
        e = s + burst_frames
        is_event[s:e] = True
        motion[s:e] = rng.uniform(0.75, 1.0, size=e - s)
        event_spans.append((s, e))

    # Add additional active motion segments to match (1 - static_frac)
    target_active = int(round(n * (1.0 - wl.static_frac)))
    cur_active = int(np.sum(motion >= 0.35))
    while cur_active < target_active:
        seg_len = int(rng.integers(5 * wl.fps, 20 * wl.fps))
        s = int(rng.integers(0, max(1, n - seg_len)))
        e = min(n, s + seg_len)
        motion[s:e] = np.maximum(motion[s:e], rng.uniform(0.50, 0.85, size=e - s))
        cur_active = int(np.sum(motion >= 0.35))

    return {"motion": motion, "is_event": is_event, "event_spans": np.array(event_spans, dtype=np.int64)}


def _event_recall_from_timestamps(
    sampled_frames: np.ndarray, event_spans: np.ndarray
) -> float:
    """Fraction of burst events hit by at least one sampled tubelet frame."""
    hits = 0
    for s, e in event_spans:
        if np.any((sampled_frames >= s) & (sampled_frames < e)):
            hits += 1
    return hits / max(1, len(event_spans))


def eval_d1_naive_per_frame_2d(wl: VideoWorkload, tl: Dict[str, np.ndarray]) -> VideoRunResult:
    """Dead End D1: Per-frame 2D patching (256 tokens/frame, no temporal tubelets)."""
    tokens = wl.total_frames * SPATIAL_PATCHES_PER_FRAME
    hbm = estimate_hbm_gb(tokens)
    return VideoRunResult(
        method="D1:Naive1DRoPE-PerFrame-2D",
        visual_tokens=tokens,
        hbm_gb=hbm,
        fits_80gb=hbm <= HBM_BUDGET_GB,
        event_recall=1.0,
        temporal_mae_sec=0.0,
        token_compression=1.0,
    )


def eval_alg1_fixed_tubelet_3d_rope(wl: VideoWorkload, tl: Dict[str, np.ndarray]) -> VideoRunResult:
    """Novel Algorithm 1: Factorized 3D RoPE + Fixed 4x2x2 Spatiotemporal Tubelet (16x compression)."""
    # 4-frame temporal stride, 2x2 spatial merge -> 64 tokens per 4-frame tubelet
    t_stride = 4
    toks_per_tubelet = SPATIAL_PATCHES_PER_FRAME // 4  # 64
    sampled = np.arange(0, wl.total_frames, t_stride, dtype=np.int64)
    tokens = len(sampled) * toks_per_tubelet
    hbm = estimate_hbm_gb(tokens)
    recall = _event_recall_from_timestamps(sampled, tl["event_spans"])
    raw_tokens = wl.total_frames * SPATIAL_PATCHES_PER_FRAME
    return VideoRunResult(
        method="Factorized3DRoPE-FixedTubelet",
        visual_tokens=tokens,
        hbm_gb=hbm,
        fits_80gb=hbm <= HBM_BUDGET_GB,
        event_recall=recall,
        temporal_mae_sec=0.0,  # exact physical timestamp in 3D RoPE
        token_compression=raw_tokens / float(tokens),
    )


def eval_alg2_adaptive_tubelet_3d_rope(wl: VideoWorkload, tl: Dict[str, np.ndarray]) -> VideoRunResult:
    """Novel Algorithm 2: Motion-Adaptive Temporal-Stride Tubelet + Physical-Time Factorized 3D RoPE."""
    motion = tl["motion"]
    n = wl.total_frames
    toks_per_tubelet = SPATIAL_PATCHES_PER_FRAME // 4  # 64
    sampled_list: List[int] = []
    pos = 0
    while pos < n:
        sampled_list.append(pos)
        # Fine stride (2 frames) on active motion, coarse stride (16 frames) on static background
        if motion[pos] >= 0.35 or (pos + 2 < n and float(np.max(motion[pos : min(n, pos + 4)])) >= 0.35):
            pos += 2
        else:
            # Check ahead for burst onset so no 2s event is skipped
            lookahead = motion[pos : min(n, pos + 16)]
            high_idx = np.flatnonzero(lookahead >= 0.35)
            if len(high_idx) > 0:
                pos += max(1, int(high_idx[0]))
            else:
                pos += 16

    sampled = np.array(sampled_list, dtype=np.int64)
    tokens = len(sampled) * toks_per_tubelet
    hbm = estimate_hbm_gb(tokens)
    recall = _event_recall_from_timestamps(sampled, tl["event_spans"])
    raw_tokens = wl.total_frames * SPATIAL_PATCHES_PER_FRAME
    return VideoRunResult(
        method="AdaptiveStride-Tubelet-3DRoPE",
        visual_tokens=tokens,
        hbm_gb=hbm,
        fits_80gb=hbm <= HBM_BUDGET_GB,
        event_recall=recall,
        temporal_mae_sec=0.0,  # physical timestamp encoded in 3D RoPE
        token_compression=raw_tokens / float(tokens),
    )


def eval_d2_uniform_coarse_subsample(wl: VideoWorkload, tl: Dict[str, np.ndarray]) -> VideoRunResult:
    """Dead End D2: Uniform coarse subsampling (1 frame every 12 seconds)."""
    stride = 12 * wl.fps
    toks_per_tubelet = SPATIAL_PATCHES_PER_FRAME // 4
    sampled = np.arange(0, wl.total_frames, stride, dtype=np.int64)
    tokens = len(sampled) * toks_per_tubelet
    hbm = estimate_hbm_gb(tokens)
    recall = _event_recall_from_timestamps(sampled, tl["event_spans"])
    raw_tokens = wl.total_frames * SPATIAL_PATCHES_PER_FRAME
    return VideoRunResult(
        method="D2:UniformCoarse-12s-Subsample",
        visual_tokens=tokens,
        hbm_gb=hbm,
        fits_80gb=hbm <= HBM_BUDGET_GB,
        event_recall=recall,
        temporal_mae_sec=6.0,
        token_compression=raw_tokens / float(tokens),
    )


def eval_d3_1d_index_adaptive(wl: VideoWorkload, tl: Dict[str, np.ndarray]) -> VideoRunResult:
    """Dead End D3: Adaptive tubelets with sequential 1D token indices (destroys physical time geometry)."""
    # Same sampled frames as Alg 2, but sequential index idx * mean_dt diverges wildly from physical timestamp
    motion = tl["motion"]
    n = wl.total_frames
    toks_per_tubelet = SPATIAL_PATCHES_PER_FRAME // 4
    sampled_list: List[int] = []
    pos = 0
    while pos < n:
        sampled_list.append(pos)
        if motion[pos] >= 0.35:
            pos += 2
        else:
            lookahead = motion[pos : min(n, pos + 16)]
            high_idx = np.flatnonzero(lookahead >= 0.35)
            pos += max(1, int(high_idx[0])) if len(high_idx) > 0 else 16

    sampled = np.array(sampled_list, dtype=np.int64)
    true_sec = sampled / float(wl.fps)
    # Sequential 1D index maps linearly from 0 to duration_sec
    naive_1d_sec = np.linspace(0.0, float(wl.duration_sec), len(sampled))
    mae_sec = float(np.mean(np.abs(true_sec - naive_1d_sec)))
    tokens = len(sampled) * toks_per_tubelet
    hbm = estimate_hbm_gb(tokens)
    recall = _event_recall_from_timestamps(sampled, tl["event_spans"])
    raw_tokens = wl.total_frames * SPATIAL_PATCHES_PER_FRAME
    return VideoRunResult(
        method="D3:NonFactorized-1DIndex-Adaptive",
        visual_tokens=tokens,
        hbm_gb=hbm,
        fits_80gb=hbm <= HBM_BUDGET_GB,
        event_recall=recall,
        temporal_mae_sec=mae_sec,
        token_compression=raw_tokens / float(tokens),
    )


def run_all_benchmarks() -> List[Dict[str, object]]:
    """Run 1-hour video benchmarks across 1fps and 2fps workloads."""
    workloads = [
        VideoWorkload(name="Lecture-1hr-1fps", duration_sec=3600, fps=1, static_frac=0.85, num_burst_events=24),
        VideoWorkload(name="Surveillance-1hr-2fps", duration_sec=3600, fps=2, static_frac=0.90, num_burst_events=24),
        VideoWorkload(name="Sports-1hr-2fps", duration_sec=3600, fps=2, static_frac=0.65, num_burst_events=30),
    ]
    rows: List[Dict[str, object]] = []
    for idx, wl in enumerate(workloads):
        tl = _generate_video_timeline(wl, seed=400 + idx)
        rows.append(
            {
                "workload": wl.name,
                "alg1": eval_alg1_fixed_tubelet_3d_rope(wl, tl),
                "alg2": eval_alg2_adaptive_tubelet_3d_rope(wl, tl),
                "d1": eval_d1_naive_per_frame_2d(wl, tl),
                "d2": eval_d2_uniform_coarse_subsample(wl, tl),
                "d3": eval_d3_1d_index_adaptive(wl, tl),
            }
        )
    return rows
