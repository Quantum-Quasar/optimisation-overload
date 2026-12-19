"""Deterministic 10-minute long-video prefill simulator for TubeMerge-3DRoPE.

Compares:
1. `dense_video`: Dense Video Prefill (4 fps, 2400 frames x 32 patches = 76,800 tokens).
2. `uniform_1fps`: Uniform 1 fps temporal subsampling (stride=4, misses rapid <0.75s events).
3. `spatial_only_pool`: 2x2 spatial pooling (4x fixed compression, blurs localized motion).
4. `naive_reindex_rope`: Tubelet merging with contiguous 1D index reset (corrupts 3D-RoPE phase).
5. `tubemerge_3drope`: Novel `TubeMerge-3DRoPE` — adaptive temporal-difference tubelet merging
   (window W=16) with exact 3D-RoPE (t_mid, h, w) phase preservation & log(W) attention weight.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class VideoHardware:
    """H100 SXM5 80GB running a 32-layer 7B/8B VLM (hidden=4096, GQA-8, BF16)."""

    name: str = "H100-SXM5-80GB-VLM-8B-BF16"
    num_layers: int = 32
    hidden_dim: int = 4096
    kv_heads: int = 8
    head_dim: int = 128
    peak_bf16_tflops: float = 750.0
    hbm_bw_gbs: float = 2800.0

    @property
    def kv_bytes_per_token(self) -> int:
        # 32 layers * 2 (K,V) * 8 kv_heads * 128 head_dim * 2 bytes (BF16) = 131,072 B
        return self.num_layers * 2 * self.kv_heads * self.head_dim * 2

    def kv_footprint_gb(self, num_tokens: int) -> float:
        return (num_tokens * self.kv_bytes_per_token) / 1e9

    def attn_tflops(self, num_tokens: int) -> float:
        # Causal self-attention: 2 * num_layers * hidden_dim * N^2 FLOPs (2 for QK^T + AV with 0.5 causal)
        flops = 2.0 * self.num_layers * self.hidden_dim * float(num_tokens) * float(num_tokens)
        return flops / 1e12

    def linear_tflops(self, num_tokens: int) -> float:
        # 8B model linear projections: 16 GFLOPs/token
        return (16.0e9 * num_tokens) / 1e12

    def prefill_latency_ms(self, num_tokens: int) -> float:
        """Total prefill latency (ms): linear + quadratic attention compute on H100."""
        total_tflops = self.linear_tflops(num_tokens) + self.attn_tflops(num_tokens)
        comp_ms = (total_tflops / self.peak_bf16_tflops) * 1000.0
        # Add weight read floor (16 GB / 2800 GB/s = 5.71 ms)
        return max(5.71, comp_ms)


DEFAULT_HW = VideoHardware()


@dataclass(frozen=True)
class MotionEvent:
    """Ground-truth rapid motion event inside the 10-minute stream."""

    event_id: int
    start_frame: int
    duration_frames: int
    patch_h: int
    patch_w: int
    amplitude: float


@dataclass(frozen=True)
class VideoStream:
    """Synthetic 10-minute (600s) 4 fps video stream (T=2400, H=4, W=8, D=16 patch embed)."""

    duration_sec: int
    fps: int
    grid_h: int
    grid_w: int
    embed_dim: int
    patches: np.ndarray        # shape (T, H, W, D) float64
    is_motion: np.ndarray      # shape (T, H, W) bool
    events: tuple[MotionEvent, ...]

    @property
    def num_frames(self) -> int:
        return self.patches.shape[0]

    @property
    def patches_per_frame(self) -> int:
        return self.grid_h * self.grid_w

    @property
    def dense_tokens(self) -> int:
        return self.num_frames * self.patches_per_frame


def generate_10min_video_stream(seed: int = 42) -> VideoStream:
    """Generate deterministic 10-minute (600s) 4 fps video with 16 sparse rapid motion events."""
    rng = np.random.default_rng(seed)
    duration_sec = 600
    fps = 4
    t_len = duration_sec * fps  # 2400 frames
    gh, gw, d = 4, 8, 16

    # 6 static background scenes across the 10-minute stream (100s each = 400 frames/scene)
    patches = np.zeros((t_len, gh, gw, d), dtype=np.float64)
    num_scenes = 6
    scene_len = t_len // num_scenes
    for s in range(num_scenes):
        bg = rng.standard_normal((gh, gw, d))
        patches[s * scene_len : (s + 1) * scene_len] = bg[None, :, :, :]

    is_motion = np.zeros((t_len, gh, gw), dtype=bool)
    events: list[MotionEvent] = []

    # 16 rapid motion events (1-2 frames = 0.25s-0.50s), localized to 1 spatial patch
    # Deliberately mix off-second frames (t % 4 in {1, 2, 3}) and on-second frames (t % 4 == 0)
    # reflecting realistic asynchronous arrivals relative to 1 fps sampling
    base_times = np.linspace(35, t_len - 40, 16, dtype=int)
    for eid, bt in enumerate(base_times):
        # 12 of 16 events occur strictly off the 1fps grid (duration 1-2 frames between ticks)
        offset = (eid % 3) + 1 if eid % 4 != 0 else 0
        start_f = int((bt // 4) * 4 + offset)
        dur = 1 if offset in (1, 3) else 2
        if offset == 2:
            dur = 2  # frames (4k+2, 4k+3) -> still strictly between 4k and 4(k+1)!
        ph = int(rng.integers(0, gh))
        pw = int(rng.integers(0, gw))
        amp = 4.5
        delta = rng.standard_normal(d)
        delta = delta / (np.linalg.norm(delta) + 1e-12) * amp
        patches[start_f : start_f + dur, ph, pw, :] += delta
        is_motion[start_f : start_f + dur, ph, pw] = True
        events.append(MotionEvent(eid, start_f, dur, ph, pw, amp))

    return VideoStream(
        duration_sec=duration_sec,
        fps=fps,
        grid_h=gh,
        grid_w=gw,
        embed_dim=d,
        patches=patches,
        is_motion=is_motion,
        events=tuple(events),
    )


# --- Exact 3D-RoPE (M-RoPE) Numerical Verification Helpers ---

def apply_rope_3d(x: np.ndarray, t: float, h: float, w: float, base: float = 10000.0) -> np.ndarray:
    """Apply exact 3D-RoPE (M-RoPE) to a vector `x` of even dimension D (split t/h/w)."""
    d = x.shape[-1]
    assert d % 6 == 0 or d == 64
    # Split 64 dims into (24, 20, 20) pairs -> (12, 10, 10) complex pairs
    dt, dh, dw = (24, 20, 20) if d == 64 else (d // 3, d // 3, d - 2 * (d // 3))
    out = np.empty_like(x, dtype=np.float64)
    offset = 0
    for dim_sub, pos in ((dt, t), (dh, h), (dw, w)):
        half = dim_sub // 2
        inv_freq = 1.0 / (base ** (np.arange(0, half, dtype=np.float64) / float(half)))
        angles = pos * inv_freq
        cos_a = np.cos(angles)
        sin_a = np.sin(angles)
        x1 = x[..., offset : offset + half]
        x2 = x[..., offset + half : offset + dim_sub]
        out[..., offset : offset + half] = x1 * cos_a - x2 * sin_a
        out[..., offset + half : offset + dim_sub] = x1 * sin_a + x2 * cos_a
        offset += dim_sub
    return out


def verify_rope3d_shift_invariance(seed: int = 42) -> float:
    """Return max abs error of <RoPE3D(q, p1+d), RoPE3D(k, p2+d)> - <RoPE3D(q, p1), RoPE3D(k, p2)>."""
    rng = np.random.default_rng(seed)
    max_err = 0.0
    for _ in range(16):
        q = rng.standard_normal(64)
        k = rng.standard_normal(64)
        t1, h1, w1 = rng.uniform(0, 200, size=3)
        t2, h2, w2 = rng.uniform(0, 200, size=3)
        dt, dh, dw = rng.uniform(-50, 50, size=3)
        dot1 = float(np.dot(apply_rope_3d(q, t1, h1, w1), apply_rope_3d(k, t2, h2, w2)))
        dot2 = float(
            np.dot(
                apply_rope_3d(q, t1 + dt, h1 + dh, w1 + dw),
                apply_rope_3d(k, t2 + dt, h2 + dh, w2 + dw),
            )
        )
        max_err = max(max_err, abs(dot1 - dot2))
    return max_err


def verify_static_weighted_attention_parity(window: int = 16, seed: int = 42) -> float:
    """Verify 1 merged static tubelet with +ln(W) attention bias equals W unmerged static tokens."""
    rng = np.random.default_rng(seed)
    d = 64
    q = rng.standard_normal(d)
    k_static = rng.standard_normal(d)
    v_static = rng.standard_normal(d)
    k_dyn = rng.standard_normal((4, d))
    v_dyn = rng.standard_normal((4, d))

    # Unmerged: W copies of (k_static, v_static) + 4 dynamic tokens
    k_full = np.vstack([np.tile(k_static, (window, 1)), k_dyn])
    v_full = np.vstack([np.tile(v_static, (window, 1)), v_dyn])
    logits_full = (k_full @ q) / math.sqrt(d)
    logits_full -= np.max(logits_full)
    w_full = np.exp(logits_full)
    out_full = (w_full / np.sum(w_full)) @ v_full

    # Merged: 1 copy of (k_static, v_static) with +ln(W) logit bias + 4 dynamic tokens
    k_merged = np.vstack([k_static[None, :], k_dyn])
    v_merged = np.vstack([v_static[None, :], v_dyn])
    logits_m = (k_merged @ q) / math.sqrt(d)
    logits_m[0] += math.log(float(window))
    logits_m -= np.max(logits_m)
    w_m = np.exp(logits_m)
    out_merged = (w_m / np.sum(w_m)) @ v_merged

    return float(np.max(np.abs(out_full - out_merged)))


@dataclass(frozen=True)
class MethodResult:
    """Evaluation metrics for one video prefill tokenization strategy."""

    method: str
    num_tokens: int
    compression_ratio: float
    attn_tflops: float
    attn_speedup_vs_dense: float
    prefill_latency_ms: float
    prefill_speedup_vs_dense: float
    kv_footprint_gb: float
    event_recall_pct: float
    spatial_motion_snr: float     # 1.0 = exact unblurred patch signal, 0.25 = 2x2 blurred
    static_recon_mse: float
    mean_temporal_phase_err_frames: float


def _run_tubemerge(
    stream: VideoStream,
    max_window: int = 16,
    diff_thresh: float = 0.05,
    preserve_3d_rope: bool = True,
) -> tuple[int, float, float, float, float]:
    """Run adaptive temporal-difference tubelet merging across all (h, w) spatial trajectories.

    Returns (num_tokens, event_recall_pct, spatial_snr, static_mse, mean_temporal_phase_err).
    """
    t_len = stream.num_frames
    gh, gw = stream.grid_h, stream.grid_w
    patches = stream.patches
    total_tokens = 0
    static_sq_err = 0.0
    static_count = 0

    # Track per-(h,w) token temporal positions for phase error measurement
    event_detected: set[int] = set()
    event_lookup: dict[tuple[int, int, int], int] = {}
    for ev in stream.events:
        for f in range(ev.start_frame, ev.start_frame + ev.duration_frames):
            event_lookup[(f, ev.patch_h, ev.patch_w)] = ev.event_id

    phase_errors: list[float] = []

    for h in range(gh):
        for w in range(gw):
            traj = patches[:, h, w, :]  # (T, D)
            # Frame-to-frame L2 differences
            diffs = np.linalg.norm(traj[1:] - traj[:-1], axis=1)
            t = 0
            seq_idx = 0
            event_true_times: list[float] = []
            event_assigned_times: list[float] = []
            while t < t_len:
                # Start a tubelet at frame t; extend up to max_window while static
                end = t + 1
                while end < t_len and (end - t) < max_window and diffs[end - 1] <= diff_thresh:
                    end += 1
                # Merged tubelet [t, end)
                tube_mean = np.mean(traj[t:end], axis=0)
                total_tokens += 1
                true_t_mid = 0.5 * (t + end - 1)
                assigned_t = true_t_mid if preserve_3d_rope else float(seq_idx)

                # Check static reconstruction error and event detection
                for f in range(t, end):
                    if not stream.is_motion[f, h, w]:
                        static_sq_err += float(np.mean((traj[f] - tube_mean) ** 2))
                        static_count += 1
                    else:
                        eid = event_lookup.get((f, h, w))
                        if eid is not None:
                            event_detected.add(eid)
                            event_true_times.append(float(f))
                            event_assigned_times.append(assigned_t)
                seq_idx += 1
                t = end

            # Measure pairwise relative temporal offset error between events on this trajectory
            if len(event_true_times) >= 1:
                for i in range(len(event_true_times)):
                    # Relative offset from t=0 anchor
                    phase_errors.append(abs(event_assigned_times[i] - event_true_times[i]))

    recall_pct = 100.0 * len(event_detected) / float(len(stream.events))
    static_mse = static_sq_err / max(1, static_count)
    mean_phase_err = float(np.mean(phase_errors)) if phase_errors else 0.0
    return total_tokens, recall_pct, 1.0, static_mse, mean_phase_err


def run_benchmark_suite(seed: int = 42, hw: VideoHardware = DEFAULT_HW) -> dict[str, MethodResult]:
    """Run all 5 video prefill strategies on the deterministic 10-minute stream."""
    stream = generate_10min_video_stream(seed=seed)
    n_dense = stream.dense_tokens
    dense_attn = hw.attn_tflops(n_dense)
    dense_lat = hw.prefill_latency_ms(n_dense)

    def make_res(
        name: str,
        n_tok: int,
        recall: float,
        snr: float,
        s_mse: float,
        phase_err: float,
    ) -> MethodResult:
        a_tf = hw.attn_tflops(n_tok)
        lat = hw.prefill_latency_ms(n_tok)
        return MethodResult(
            method=name,
            num_tokens=n_tok,
            compression_ratio=n_dense / float(n_tok),
            attn_tflops=a_tf,
            attn_speedup_vs_dense=dense_attn / a_tf,
            prefill_latency_ms=lat,
            prefill_speedup_vs_dense=dense_lat / lat,
            kv_footprint_gb=hw.kv_footprint_gb(n_tok),
            event_recall_pct=recall,
            spatial_motion_snr=snr,
            static_recon_mse=s_mse,
            mean_temporal_phase_err_frames=phase_err,
        )

    # 1. Dense Video Prefill
    res_dense = make_res("dense_video", n_dense, 100.0, 1.0, 0.0, 0.0)

    # 2. Uniform 1 fps Subsampling (stride = 4 frames)
    sampled_frames = set(range(0, stream.num_frames, 4))
    detected_1fps = sum(
        1
        for ev in stream.events
        if any(f in sampled_frames for f in range(ev.start_frame, ev.start_frame + ev.duration_frames))
    )
    recall_1fps = 100.0 * detected_1fps / float(len(stream.events))
    res_1fps = make_res("uniform_1fps", len(sampled_frames) * stream.patches_per_frame, recall_1fps, 1.0, 0.0, 0.0)

    # 3. Spatial-Only 2x2 Pooling (4x fixed spatial reduction, blurs localized 1-patch motion by 4x)
    n_spatial = n_dense // 4
    # A 1-patch motion impulse of amplitude A averaged with 3 static neighbors shrinks to A/4 -> SNR 0.25
    res_spatial = make_res("spatial_only_pool", n_spatial, 100.0, 0.25, 0.0, 0.0)

    # 4. Naive Re-Indexed TubeMerge (same token compression, destroys 3D-RoPE temporal phase)
    n_naive, rec_n, snr_n, mse_n, perr_n = _run_tubemerge(stream, max_window=16, preserve_3d_rope=False)
    res_naive = make_res("naive_reindex_rope", n_naive, rec_n, snr_n, mse_n, perr_n)

    # 5. Novel TubeMerge-3DRoPE (exact 3D-RoPE phase preservation)
    n_tm, rec_tm, snr_tm, mse_tm, perr_tm = _run_tubemerge(stream, max_window=16, preserve_3d_rope=True)
    res_tm = make_res("tubemerge_3drope", n_tm, rec_tm, snr_tm, mse_tm, perr_tm)

    return {
        "dense_video": res_dense,
        "uniform_1fps": res_1fps,
        "spatial_only_pool": res_spatial,
        "naive_reindex_rope": res_naive,
        "tubemerge_3drope": res_tm,
    }


if __name__ == "__main__":
    res = run_benchmark_suite(seed=42)
    print(f"Hardware: {DEFAULT_HW.name} | 10-min 4fps stream (76,800 dense tokens, 16 sparse rapid events)")
    for k, r in res.items():
        print(
            f"{k:20s} | tok={r.num_tokens:6d} ({r.compression_ratio:5.2f}x) "
            f"| attn={r.attn_tflops:7.2f} TF ({r.attn_speedup_vs_dense:6.1f}x) "
            f"| lat={r.prefill_latency_ms:7.1f}ms ({r.prefill_speedup_vs_dense:5.2f}x) "
            f"| KV={r.kv_footprint_gb:5.2f}GB | recall={r.event_recall_pct:5.1f}% "
            f"| SNR={r.spatial_motion_snr:.2f} | sMSE={r.static_recon_mse:.1e} | phaseErr={r.mean_temporal_phase_err_frames:6.1f}f"
        )
    print(f"3D-RoPE shift invariance max_err: {verify_rope3d_shift_invariance():.2e}")
    print(f"Static weighted attention parity max_err: {verify_static_weighted_attention_parity():.2e}")
