"""
world_model_rollout_sim.py

Autoregressive vs Diffusion Video World-Model Long-Horizon Rollout Simulator:
KV/Latent Memory, Loop-Closure Object Permanence, Exposure-Bias Drift Bounds,
and B200/H100 Real-Time 30 FPS Roofline Modeling.

Novel Methods:
  1. AnchorLoop-WorldKV: Bounded sliding window (W=16 full FP8 frames) +
     topological pose-indexed spatial-keyframe anchor bank (K_max=64, 2x2
     spatially pooled FP8 keyframes) with diversity-gated insertion and
     room-preserving eviction -> O(1) 2.00 GiB HBM, >=98% loop-closure recall.
  2. DF-Anchor: 4-step distilled noise-augmented Diffusion Forcing (contractive
     spectral radius gamma < 1) + AnchorLoop-WorldKV spectral anchor re-grounding
     -> >=30 FPS on B200, globally bounded L2 drift across 1,000-1,800+ frames.

Falsified Dead Ends:
  1. Pure Sliding-Window KV (W=32): 0.0% loop-closure recall on revisits >32 frames.
  2. Full Unpruned 3D Spatiotemporal Attention: OOMs H100 at T=385, B200 at T=1281,
     >120 GiB past T=960, collapses below 5 FPS past T=300.
  3. Un-noised Teacher-Forced AR Rollout: Exponential exposure-bias drift
     proportional to (1 + eps)^T, diverging past L2=1.0 by T~95 frames.
  4. Naive 50-Step DDPM Per-Frame: Misses 30 FPS on B200 by >18x (BF16).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np


# ============================================================================
# 1. Hardware & World-Model Architecture Specifications
# ============================================================================

@dataclass(frozen=True)
class WorldModelArch:
    """Genie / Oasis / Cosmos-class 3.22B DiT video world model."""
    name: str = "Cosmos-Genie-3.2B-DiT"
    num_layers: int = 32
    d_model: int = 3072
    num_heads: int = 24
    num_kv_heads: int = 8           # GQA-3
    head_dim: int = 128
    mlp_hidden: int = 8192          # SwiGLU (3 matrices)
    tokens_per_frame: int = 1024    # 32x32 latent patches (720p-class 3D VAE)
    anchor_spatial_pool: int = 4    # 2x2 spatial pooling for topological anchors

    @property
    def params_count(self) -> int:
        qkv = self.d_model * (self.num_heads + 2 * self.num_kv_heads) * self.head_dim
        o_proj = self.d_model * self.d_model
        mlp = 3 * self.d_model * self.mlp_hidden
        return self.num_layers * (qkv + o_proj + mlp)

    def kv_bytes_per_frame(self, dtype_bytes: int = 2) -> int:
        """Bytes of KV cache for 1 full-resolution frame."""
        return (
            self.num_layers
            * 2  # K and V
            * self.num_kv_heads
            * self.head_dim
            * self.tokens_per_frame
            * dtype_bytes
        )

    def kv_mib_per_frame(self, dtype_bytes: int = 2) -> float:
        return self.kv_bytes_per_frame(dtype_bytes) / (1024.0 ** 2)

    def kv_mib_per_anchor(self, dtype_bytes: int = 1) -> float:
        return self.kv_mib_per_frame(dtype_bytes) / float(self.anchor_spatial_pool)

    def linear_tflops_per_nfe(self) -> float:
        """FLOPs (in TFLOPs) for QKV, O, and SwiGLU projections for 1 frame."""
        return (2.0 * self.params_count * self.tokens_per_frame) / 1e12

    def attn_tflops_per_nfe(self, effective_ctx_frames: float) -> float:
        """FLOPs (in TFLOPs) for causal cross/self-attention over effective_ctx_frames."""
        # 4 * L * N_q * N_kv * d_model (QK^T + AV)
        n_q = self.tokens_per_frame
        n_kv = effective_ctx_frames * self.tokens_per_frame
        return (4.0 * self.num_layers * n_q * n_kv * self.d_model) / 1e12


@dataclass(frozen=True)
class GPUHardwareSpec:
    """Roofline hardware specification for NVIDIA B200 and H100 SXM."""
    name: str
    hbm_total_gib: float
    non_kv_overhead_gib: float
    hbm_bw_tb_s: float
    hbm_bw_eff: float
    bf16_tflops_peak: float
    fp8_tflops_peak: float
    mfu: float
    vae_decode_ms: float
    action_overhead_ms: float

    @property
    def kv_budget_gib(self) -> float:
        return self.hbm_total_gib - self.non_kv_overhead_gib

    @property
    def kv_budget_mib(self) -> float:
        return self.kv_budget_gib * 1024.0

    def eff_tflops(self, dtype_bytes: int) -> float:
        peak = self.fp8_tflops_peak if dtype_bytes == 1 else self.bf16_tflops_peak
        return peak * self.mfu

    def eff_bw_gb_s(self) -> float:
        return self.hbm_bw_tb_s * 1000.0 * self.hbm_bw_eff


B200_SPEC = GPUHardwareSpec(
    name="NVIDIA B200 (192GB HBM3e)",
    hbm_total_gib=192.0,
    non_kv_overhead_gib=32.0,
    hbm_bw_tb_s=8.0,
    hbm_bw_eff=0.80,
    bf16_tflops_peak=2250.0,
    fp8_tflops_peak=4500.0,
    mfu=0.50,
    vae_decode_ms=1.20,
    action_overhead_ms=0.50,
)

H100_SPEC = GPUHardwareSpec(
    name="NVIDIA H100 SXM (80GB HBM3)",
    hbm_total_gib=80.0,
    non_kv_overhead_gib=32.0,
    hbm_bw_tb_s=3.35,
    hbm_bw_eff=0.80,
    bf16_tflops_peak=989.0,
    fp8_tflops_peak=1979.0,
    mfu=0.50,
    vae_decode_ms=2.40,
    action_overhead_ms=0.80,
)


def estimate_frame_latency_ms(
    arch: WorldModelArch,
    hw: GPUHardwareSpec,
    effective_ctx_frames: float,
    num_nfes: int,
    dtype_bytes: int = 1,
    kv_read_frames: Optional[float] = None,
) -> Dict[str, float]:
    """Roofline latency model for generating 1 video frame with `num_nfes` denoising steps."""
    if kv_read_frames is None:
        kv_read_frames = effective_ctx_frames

    # Compute time per NFE
    tflops_nfe = arch.linear_tflops_per_nfe() + arch.attn_tflops_per_nfe(effective_ctx_frames)
    compute_ms = (tflops_nfe / hw.eff_tflops(dtype_bytes)) * 1000.0

    # HBM traffic per NFE (weights + active KV read)
    weight_gb = (arch.params_count * dtype_bytes) / 1e9
    kv_read_gb = (kv_read_frames * arch.kv_bytes_per_frame(dtype_bytes)) / 1e9
    hbm_ms = ((weight_gb + kv_read_gb) / hw.eff_bw_gb_s()) * 1000.0

    # Roofline step time per NFE (compute vs HBM bound + 0.15ms kernel launch)
    nfe_ms = max(compute_ms, hbm_ms) + 0.15
    total_ms = num_nfes * nfe_ms + hw.vae_decode_ms + hw.action_overhead_ms
    fps = 1000.0 / total_ms
    return {
        "nfe_compute_ms": compute_ms,
        "nfe_hbm_ms": hbm_ms,
        "nfe_ms": nfe_ms,
        "total_ms": total_ms,
        "fps": fps,
        "tflops_per_nfe": tflops_nfe,
    }


def full_attention_oom_frame(arch: WorldModelArch, hw: GPUHardwareSpec, dtype_bytes: int = 2) -> int:
    """First frame T at which full unpruned KV strictly exceeds GPU KV HBM budget."""
    per_frame_mib = arch.kv_mib_per_frame(dtype_bytes)
    return int(math.floor(hw.kv_budget_mib / per_frame_mib)) + 1


# ============================================================================
# 2. Multi-Room Topological 3D World & Trajectory Generator
# ============================================================================

@dataclass
class FrameEvent:
    t: int
    room_id: int
    viewpoint_id: int
    pose: np.ndarray            # (x, y, yaw)
    gt_latent: np.ndarray       # Ground-truth latent state z_t in R^D
    is_revisit: bool            # True iff room was previously visited > W_ref frames ago
    revisit_gap: int            # Frames since last visit to this room (0 if first visit)


class MultiRoomWorld:
    """
    Deterministic multi-room 3D environment with persistent room/viewpoint objects.
    Agents traverse rooms in long loops so revisits occur after 80-400+ frames,
    strictly exceeding short sliding-window lengths (W=16 or W=32).
    """

    def __init__(
        self,
        num_rooms: int = 8,
        viewpoints_per_room: int = 4,
        latent_dim: int = 64,
        seed: int = 42,
    ):
        self.num_rooms = num_rooms
        self.viewpoints_per_room = viewpoints_per_room
        self.latent_dim = latent_dim
        self.rng = np.random.default_rng(seed)

        # Room centers arranged on a ring of radius 10m
        angles = np.linspace(0.0, 2.0 * np.pi, num_rooms, endpoint=False)
        self.room_centers = np.stack([10.0 * np.cos(angles), 10.0 * np.sin(angles)], axis=1)

        # Persistent ground-truth latent vectors per (room, viewpoint)
        raw = self.rng.standard_normal((num_rooms, viewpoints_per_room, latent_dim))
        self.viewpoint_latents = raw / np.linalg.norm(raw, axis=-1, keepdims=True)

    def generate_trajectory(
        self,
        num_frames: int = 1200,
        dwell_frames: int = 24,
        revisit_gap_threshold: int = 32,
        seed: int = 42,
    ) -> List[FrameEvent]:
        """
        Generate a deterministic exploration + loop-closure trajectory visiting all rooms
        multiple times. Each room visit lasts `dwell_frames` frames (~0.8s at 30 FPS),
        so completing a loop of R=8 rooms takes 192 frames (~6.4s) before revisiting Room 0.
        """
        rng = np.random.default_rng(seed + 101)
        events: List[FrameEvent] = []
        last_seen_room: Dict[int, int] = {}

        # Build room schedule: cycle through rooms forward, then reverse, then figure-8
        num_visits = (num_frames + dwell_frames - 1) // dwell_frames
        room_order: List[int] = []
        for v in range(num_visits):
            cycle = v // self.num_rooms
            idx = v % self.num_rooms
            if cycle % 2 == 0:
                room_order.append(idx)
            else:
                room_order.append(self.num_rooms - 1 - idx)

        for t in range(num_frames):
            visit_idx = t // dwell_frames
            local_step = t % dwell_frames
            room_id = room_order[visit_idx]
            vp_id = (local_step * self.viewpoints_per_room) // dwell_frames

            # Pose (x, y, yaw)
            cx, cy = self.room_centers[room_id]
            yaw = (2.0 * np.pi * vp_id) / self.viewpoints_per_room
            jitter = rng.normal(0.0, 0.08, size=3)
            pose = np.array([cx + 1.2 * math.cos(yaw), cy + 1.2 * math.sin(yaw), yaw]) + jitter

            # Ground-truth latent with smooth temporal variation
            base_z = self.viewpoint_latents[room_id, vp_id]
            micro_motion = 0.02 * math.sin(0.25 * t) * np.roll(base_z, 1)
            gt_z = base_z + micro_motion
            gt_z = gt_z / np.linalg.norm(gt_z)

            prev_t = last_seen_room.get(room_id, None)
            if prev_t is not None and (t - prev_t) > revisit_gap_threshold:
                is_revisit = True
                revisit_gap = t - prev_t
            else:
                is_revisit = False
                revisit_gap = 0 if prev_t is None else (t - prev_t)

            # Update last_seen only at end of dwell or continuously
            last_seen_room[room_id] = t
            events.append(
                FrameEvent(
                    t=t,
                    room_id=room_id,
                    viewpoint_id=vp_id,
                    pose=pose,
                    gt_latent=gt_z,
                    is_revisit=is_revisit,
                    revisit_gap=revisit_gap,
                )
            )
        return events


# ============================================================================
# 3. KV Memory Policies (AnchorLoop-WorldKV vs Baselines & Dead Ends)
# ============================================================================

@dataclass
class AnchorEntry:
    t: int
    room_id: int
    viewpoint_id: int
    pose: np.ndarray
    latent: np.ndarray
    last_used_t: int


class AnchorLoopWorldKV:
    """
    Novel Method 1: AnchorLoop-WorldKV
    Combines:
      - Bounded short-horizon sliding window of W full-resolution FP8 frames
      - Bounded topological anchor bank of K_max spatially-pooled (2x2) FP8 keyframes
      - Diversity-gated delta-net insertion (pose + viewpoint novelty)
      - Room-preserving redundancy eviction (never drops the sole anchor of a
        visited room while K_max >= num_visited_rooms)
      - Top-k pose/frustum retrieval for O(1) attention context
    """

    def __init__(
        self,
        window_size: int = 16,
        anchor_capacity: int = 64,
        top_k_retrieve: int = 8,
        pose_radius: float = 0.85,
        dtype_bytes: int = 1,
    ):
        self.window_size = window_size
        self.anchor_capacity = anchor_capacity
        self.top_k_retrieve = top_k_retrieve
        self.pose_radius = pose_radius
        self.dtype_bytes = dtype_bytes

        self.window: List[Tuple[int, int, int, np.ndarray]] = []  # (t, room, vp, latent)
        self.anchors: List[AnchorEntry] = []

    def _pose_dist(self, p1: np.ndarray, p2: np.ndarray) -> float:
        xy = float(np.linalg.norm(p1[:2] - p2[:2]))
        dyaw = abs(math.atan2(math.sin(p1[2] - p2[2]), math.cos(p1[2] - p2[2])))
        return xy + 0.6 * dyaw

    def retrieve(self, event: FrameEvent) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Check whether current (room, viewpoint) is recalled by either the active
        sliding window OR the top-k retrieved topological anchors.
        Returns (recalled, anchor_latent_if_recalled).
        """
        # 1. Check sliding window
        for _, r, vp, lat in reversed(self.window):
            if r == event.room_id and vp == event.viewpoint_id:
                return True, lat

        # 2. Retrieve top-k closest anchors by pose distance
        if not self.anchors:
            return False, None

        scored = [(self._pose_dist(a.pose, event.pose), idx, a) for idx, a in enumerate(self.anchors)]
        scored.sort(key=lambda x: x[0])
        top_k = scored[: self.top_k_retrieve]

        for dist, _, anc in top_k:
            if anc.room_id == event.room_id and (anc.viewpoint_id == event.viewpoint_id or dist <= 2.2):
                anc.last_used_t = event.t
                return True, anc.latent
        return False, None

    def update(self, event: FrameEvent, pred_latent: np.ndarray) -> None:
        """Update sliding window and diversity-gated topological anchor bank."""
        # Update bounded sliding window
        self.window.append((event.t, event.room_id, event.viewpoint_id, pred_latent.copy()))
        if len(self.window) > self.window_size:
            self.window.pop(0)

        # Diversity-gated anchor insertion
        if not self.anchors:
            self.anchors.append(
                AnchorEntry(event.t, event.room_id, event.viewpoint_id, event.pose.copy(), pred_latent.copy(), event.t)
            )
            return

        # Check if an anchor already covers this exact viewpoint within pose_radius
        min_dist = min(self._pose_dist(a.pose, event.pose) for a in self.anchors)
        same_rvp = [
            a for a in self.anchors if a.room_id == event.room_id and a.viewpoint_id == event.viewpoint_id
        ]
        if same_rvp:
            # Refresh last_used_t without duplicating slot (prevents anchor bloat)
            same_rvp[0].last_used_t = event.t
            return

        if min_dist > self.pose_radius:
            new_entry = AnchorEntry(
                event.t, event.room_id, event.viewpoint_id, event.pose.copy(), pred_latent.copy(), event.t
            )
            if len(self.anchors) < self.anchor_capacity:
                self.anchors.append(new_entry)
            else:
                # Room-preserving redundancy eviction:
                # Prefer evicting from rooms that have >1 anchor, choosing the oldest-used
                room_counts: Dict[int, int] = {}
                for a in self.anchors:
                    room_counts[a.room_id] = room_counts.get(a.room_id, 0) + 1
                redundant_idxs = [i for i, a in enumerate(self.anchors) if room_counts[a.room_id] > 1]
                candidates = redundant_idxs if redundant_idxs else list(range(len(self.anchors)))
                evict_idx = min(candidates, key=lambda i: self.anchors[i].last_used_t)
                self.anchors[evict_idx] = new_entry

    def hbm_gib(self, arch: WorldModelArch) -> float:
        win_mib = len(self.window) * arch.kv_mib_per_frame(self.dtype_bytes)
        anc_mib = len(self.anchors) * arch.kv_mib_per_anchor(self.dtype_bytes)
        return (win_mib + anc_mib) / 1024.0

    def max_hbm_gib(self, arch: WorldModelArch) -> float:
        win_mib = self.window_size * arch.kv_mib_per_frame(self.dtype_bytes)
        anc_mib = self.anchor_capacity * arch.kv_mib_per_anchor(self.dtype_bytes)
        return (win_mib + anc_mib) / 1024.0

    def effective_ctx_frames(self, arch: WorldModelArch) -> float:
        k_act = min(len(self.anchors), self.top_k_retrieve)
        return float(len(self.window)) + float(k_act) / float(arch.anchor_spatial_pool)


class SlidingWindowKV:
    """Dead End #1: Pure sliding-window KV eviction (W=32)."""

    def __init__(self, window_size: int = 32, dtype_bytes: int = 1):
        self.window_size = window_size
        self.dtype_bytes = dtype_bytes
        self.window: List[Tuple[int, int, int, np.ndarray]] = []

    def retrieve(self, event: FrameEvent) -> Tuple[bool, Optional[np.ndarray]]:
        for _, r, vp, lat in reversed(self.window):
            if r == event.room_id and vp == event.viewpoint_id:
                return True, lat
        return False, None

    def update(self, event: FrameEvent, pred_latent: np.ndarray) -> None:
        self.window.append((event.t, event.room_id, event.viewpoint_id, pred_latent.copy()))
        if len(self.window) > self.window_size:
            self.window.pop(0)

    def hbm_gib(self, arch: WorldModelArch) -> float:
        return (len(self.window) * arch.kv_mib_per_frame(self.dtype_bytes)) / 1024.0

    def effective_ctx_frames(self, arch: WorldModelArch) -> float:
        return float(len(self.window))


class SinkWindowKV:
    """Strong Baseline: StreamingLLM-style 4 initial sink frames + 28 recent sliding frames."""

    def __init__(self, sink_size: int = 4, recent_size: int = 28, dtype_bytes: int = 1):
        self.sink_size = sink_size
        self.recent_size = recent_size
        self.dtype_bytes = dtype_bytes
        self.sinks: List[Tuple[int, int, int, np.ndarray]] = []
        self.recent: List[Tuple[int, int, int, np.ndarray]] = []

    def retrieve(self, event: FrameEvent) -> Tuple[bool, Optional[np.ndarray]]:
        for _, r, vp, lat in reversed(self.recent):
            if r == event.room_id and vp == event.viewpoint_id:
                return True, lat
        for _, r, vp, lat in self.sinks:
            if r == event.room_id and vp == event.viewpoint_id:
                return True, lat
        return False, None

    def update(self, event: FrameEvent, pred_latent: np.ndarray) -> None:
        entry = (event.t, event.room_id, event.viewpoint_id, pred_latent.copy())
        if len(self.sinks) < self.sink_size:
            self.sinks.append(entry)
        else:
            self.recent.append(entry)
            if len(self.recent) > self.recent_size:
                self.recent.pop(0)

    def hbm_gib(self, arch: WorldModelArch) -> float:
        return ((len(self.sinks) + len(self.recent)) * arch.kv_mib_per_frame(self.dtype_bytes)) / 1024.0

    def effective_ctx_frames(self, arch: WorldModelArch) -> float:
        return float(len(self.sinks) + len(self.recent))


class FullAttentionKV:
    """Dead End #2: Full unpruned 3D spatiotemporal KV attention."""

    def __init__(self, dtype_bytes: int = 2):
        self.dtype_bytes = dtype_bytes
        self.history: List[Tuple[int, int, int, np.ndarray]] = []

    def retrieve(self, event: FrameEvent) -> Tuple[bool, Optional[np.ndarray]]:
        for _, r, vp, lat in reversed(self.history):
            if r == event.room_id and vp == event.viewpoint_id:
                return True, lat
        return False, None

    def update(self, event: FrameEvent, pred_latent: np.ndarray) -> None:
        self.history.append((event.t, event.room_id, event.viewpoint_id, pred_latent.copy()))

    def hbm_gib(self, arch: WorldModelArch) -> float:
        return (len(self.history) * arch.kv_mib_per_frame(self.dtype_bytes)) / 1024.0

    def effective_ctx_frames(self, arch: WorldModelArch) -> float:
        return float(len(self.history))


# ============================================================================
# 4. Long-Horizon Rollout & Exposure-Bias Drift Simulator
# ============================================================================

@dataclass
class RolloutResult:
    policy_name: str
    num_frames: int
    peak_hbm_gib: float
    oom_frame: Optional[int]
    loop_closure_recall_pct: float
    revisit_events: int
    revisit_hits: int
    mean_l2_drift: float
    max_l2_drift: float
    final_l2_drift: float
    divergence_frame: Optional[int]    # First frame where L2 drift > 1.0
    avg_latency_ms: float
    p99_latency_ms: float
    steady_fps: float
    drift_trace: List[float] = field(default_factory=list)


def run_rollout(
    policy_name: str,
    events: List[FrameEvent],
    kv_policy,
    arch: WorldModelArch,
    hw: GPUHardwareSpec,
    num_nfes: int,
    dtype_bytes: int,
    spectral_radius: float,
    step_innovation: float,
    anchor_reground_beta: float = 1.0,
    seed: int = 42,
) -> RolloutResult:
    """
    Simulate a long-horizon video world-model rollout with coupled:
      - KV memory capacity & OOM tracking
      - Loop-closure spatial recall on room revisits
      - Latent exposure-bias drift dynamics:
          d_{t+1} = rho * d_t + eta_t   (when ungrounded)
          d_{t+1} = beta * (rho * d_t) + eta_anc  (when re-grounded by retrieved anchor)
      - Per-frame B200/H100 roofline latency & FPS
    """
    rng = np.random.default_rng(seed + 7)
    d = events[0].gt_latent.shape[0]
    err_vec = rng.normal(0.0, 1.0, size=d)
    err_vec = err_vec / np.linalg.norm(err_vec) * 0.035  # Initial frame-0 VAE/denoising error

    revisit_events = 0
    revisit_hits = 0
    peak_hbm = 0.0
    oom_frame: Optional[int] = None
    divergence_frame: Optional[int] = None
    drift_trace: List[float] = []
    latencies: List[float] = []

    for ev in events:
        recalled, anc_lat = kv_policy.retrieve(ev)

        if ev.is_revisit:
            revisit_events += 1
            if recalled:
                revisit_hits += 1

        # Innovation perturbation (fixed L2 norm = step_innovation)
        noise = rng.normal(0.0, 1.0, size=d)
        noise = noise / np.linalg.norm(noise) * step_innovation

        # Drift update
        if ev.is_revisit and not recalled:
            # Amnesia penalty: hallucinated room geometry adds structural L2 jump
            halluc = rng.normal(0.0, 1.0, size=d)
            halluc = halluc / np.linalg.norm(halluc) * 0.45
            err_vec = spectral_radius * err_vec + noise + halluc
        elif recalled and anc_lat is not None and anchor_reground_beta < 1.0:
            # Spectral anchor re-grounding pulls drift back toward the anchored scene manifold
            anc_err = anc_lat - ev.gt_latent
            err_vec = anchor_reground_beta * (spectral_radius * err_vec) + (1.0 - anchor_reground_beta) * anc_err + 0.5 * noise
        else:
            err_vec = spectral_radius * err_vec + noise

        # Cap catastrophic float overflow for reporting while preserving divergence signal
        l2_err = float(np.linalg.norm(err_vec))
        if l2_err > 50.0:
            err_vec = err_vec * (50.0 / l2_err)
            l2_err = 50.0

        if divergence_frame is None and l2_err > 1.0:
            divergence_frame = ev.t
        drift_trace.append(l2_err)

        pred_latent = ev.gt_latent + err_vec
        kv_policy.update(ev, pred_latent)

        # Memory & OOM check
        cur_hbm = kv_policy.hbm_gib(arch)
        if cur_hbm > peak_hbm:
            peak_hbm = cur_hbm
        if oom_frame is None and cur_hbm > hw.kv_budget_gib:
            oom_frame = ev.t

        # Per-frame latency
        eff_ctx = max(1.0, kv_policy.effective_ctx_frames(arch))
        lat_info = estimate_frame_latency_ms(
            arch=arch,
            hw=hw,
            effective_ctx_frames=eff_ctx,
            num_nfes=num_nfes,
            dtype_bytes=dtype_bytes,
        )
        latencies.append(lat_info["total_ms"])

    recall_pct = (100.0 * revisit_hits / revisit_events) if revisit_events > 0 else 100.0
    avg_lat = float(np.mean(latencies))
    p99_lat = float(np.percentile(latencies, 99))
    steady_fps = 1000.0 / float(np.mean(latencies[-100:]))

    return RolloutResult(
        policy_name=policy_name,
        num_frames=len(events),
        peak_hbm_gib=peak_hbm,
        oom_frame=oom_frame,
        loop_closure_recall_pct=recall_pct,
        revisit_events=revisit_events,
        revisit_hits=revisit_hits,
        mean_l2_drift=float(np.mean(drift_trace)),
        max_l2_drift=float(np.max(drift_trace)),
        final_l2_drift=float(drift_trace[-1]),
        divergence_frame=divergence_frame,
        avg_latency_ms=avg_lat,
        p99_latency_ms=p99_lat,
        steady_fps=steady_fps,
        drift_trace=drift_trace,
    )


def run_benchmark_suite(num_frames: int = 1500, seed: int = 42) -> Dict[str, RolloutResult]:
    """Run all 2 novel methods, 1 strong baseline, and 4 falsified dead ends on B200."""
    arch = WorldModelArch()
    world = MultiRoomWorld(num_rooms=8, viewpoints_per_room=4, latent_dim=64, seed=seed)
    events = world.generate_trajectory(num_frames=num_frames, dwell_frames=24, revisit_gap_threshold=32, seed=seed)

    results: Dict[str, RolloutResult] = {}

    # 1. Novel Method 1 + 2 combined: DF-Anchor + AnchorLoop-WorldKV (4-step FP8)
    results["DF-Anchor + AnchorLoop-WorldKV (4-step FP8)"] = run_rollout(
        policy_name="DF-Anchor + AnchorLoop-WorldKV (4-step FP8)",
        events=events,
        kv_policy=AnchorLoopWorldKV(window_size=16, anchor_capacity=64, top_k_retrieve=8, dtype_bytes=1),
        arch=arch,
        hw=B200_SPEC,
        num_nfes=4,
        dtype_bytes=1,
        spectral_radius=0.95,
        step_innovation=0.008,
        anchor_reground_beta=0.65,
        seed=seed,
    )

    # 2. Novel Method 1 alone: AnchorLoop-WorldKV + 4-step DF (no anchor re-grounding)
    results["AnchorLoop-WorldKV + 4-step DF (no re-ground)"] = run_rollout(
        policy_name="AnchorLoop-WorldKV + 4-step DF (no re-ground)",
        events=events,
        kv_policy=AnchorLoopWorldKV(window_size=16, anchor_capacity=64, top_k_retrieve=8, dtype_bytes=1),
        arch=arch,
        hw=B200_SPEC,
        num_nfes=4,
        dtype_bytes=1,
        spectral_radius=0.95,
        step_innovation=0.008,
        anchor_reground_beta=1.0,
        seed=seed,
    )

    # 3. Strong Baseline: StreamingLLM Sink+Window (4 sinks + 28 recent) + 4-step DF
    results["Strong Baseline: Sink+Window (W=32) + 4-step DF"] = run_rollout(
        policy_name="Strong Baseline: Sink+Window (W=32) + 4-step DF",
        events=events,
        kv_policy=SinkWindowKV(sink_size=4, recent_size=28, dtype_bytes=1),
        arch=arch,
        hw=B200_SPEC,
        num_nfes=4,
        dtype_bytes=1,
        spectral_radius=0.95,
        step_innovation=0.008,
        anchor_reground_beta=1.0,
        seed=seed,
    )

    # 4. Dead End #1: Pure Sliding-Window KV (W=32) + 4-step DF
    results["Dead End 1: Pure Sliding-Window KV (W=32)"] = run_rollout(
        policy_name="Dead End 1: Pure Sliding-Window KV (W=32)",
        events=events,
        kv_policy=SlidingWindowKV(window_size=32, dtype_bytes=1),
        arch=arch,
        hw=B200_SPEC,
        num_nfes=4,
        dtype_bytes=1,
        spectral_radius=0.95,
        step_innovation=0.008,
        anchor_reground_beta=1.0,
        seed=seed,
    )

    # 5. Dead End #2: Full Unpruned 3D Attention (BF16, 4-step DF)
    results["Dead End 2: Full Unpruned 3D Attention (BF16)"] = run_rollout(
        policy_name="Dead End 2: Full Unpruned 3D Attention (BF16)",
        events=events,
        kv_policy=FullAttentionKV(dtype_bytes=2),
        arch=arch,
        hw=B200_SPEC,
        num_nfes=4,
        dtype_bytes=2,
        spectral_radius=0.95,
        step_innovation=0.008,
        anchor_reground_beta=0.65,
        seed=seed,
    )

    # 6. Dead End #3: Un-noised Teacher-Forced AR Rollout (rho=1.035)
    results["Dead End 3: Un-noised Teacher-Forced AR (rho=1.035)"] = run_rollout(
        policy_name="Dead End 3: Un-noised Teacher-Forced AR (rho=1.035)",
        events=events,
        kv_policy=AnchorLoopWorldKV(window_size=16, anchor_capacity=64, top_k_retrieve=8, dtype_bytes=1),
        arch=arch,
        hw=B200_SPEC,
        num_nfes=4,
        dtype_bytes=1,
        spectral_radius=1.035,
        step_innovation=0.008,
        anchor_reground_beta=1.0,
        seed=seed,
    )

    # 7. Dead End #4: Naive 50-Step DDPM Per-Frame (BF16, W=16+8)
    results["Dead End 4: Naive 50-Step DDPM (BF16)"] = run_rollout(
        policy_name="Dead End 4: Naive 50-Step DDPM (BF16)",
        events=events,
        kv_policy=AnchorLoopWorldKV(window_size=16, anchor_capacity=64, top_k_retrieve=8, dtype_bytes=2),
        arch=arch,
        hw=B200_SPEC,
        num_nfes=50,
        dtype_bytes=2,
        spectral_radius=0.95,
        step_innovation=0.008,
        anchor_reground_beta=0.65,
        seed=seed,
    )

    return results


def run_room_capacity_stress_sweep(
    room_counts: Tuple[int, ...] = (4, 8, 12, 16, 24, 32),
    anchor_capacity: int = 64,
    viewpoints_per_room: int = 4,
    num_frames: int = 1600,
    seed: int = 42,
) -> List[Dict[str, float]]:
    """Probe the exact `breaks_at` boundary of AnchorLoop-WorldKV as R * m_view exceeds K_max."""
    arch = WorldModelArch()
    rows: List[Dict[str, float]] = []
    for r_cnt in room_counts:
        world = MultiRoomWorld(num_rooms=r_cnt, viewpoints_per_room=viewpoints_per_room, latent_dim=64, seed=seed)
        events = world.generate_trajectory(num_frames=num_frames, dwell_frames=16, revisit_gap_threshold=32, seed=seed)
        res = run_rollout(
            policy_name=f"AnchorLoop_R{r_cnt}",
            events=events,
            kv_policy=AnchorLoopWorldKV(window_size=16, anchor_capacity=anchor_capacity, top_k_retrieve=8, dtype_bytes=1),
            arch=arch,
            hw=B200_SPEC,
            num_nfes=4,
            dtype_bytes=1,
            spectral_radius=0.95,
            step_innovation=0.008,
            anchor_reground_beta=0.65,
            seed=seed,
        )
        rows.append({
            "num_rooms": r_cnt,
            "total_viewpoints": r_cnt * viewpoints_per_room,
            "anchor_capacity": anchor_capacity,
            "recall_pct": res.loop_closure_recall_pct,
            "peak_hbm_gib": res.peak_hbm_gib,
            "mean_l2_drift": res.mean_l2_drift,
        })
    return rows


if __name__ == "__main__":
    arch = WorldModelArch()
    print(f"Architecture: {arch.name} ({arch.params_count/1e9:.2f}B params)")
    print(f"  Full KV/frame: BF16={arch.kv_mib_per_frame(2):.1f} MiB, FP8={arch.kv_mib_per_frame(1):.1f} MiB")
    print(f"  Pooled Anchor/frame (2x2): FP8={arch.kv_mib_per_anchor(1):.1f} MiB")
    print(f"  Full-Attn OOM frame: H100={full_attention_oom_frame(arch, H100_SPEC, 2)}, B200={full_attention_oom_frame(arch, B200_SPEC, 2)}")
    print()

    res_map = run_benchmark_suite(num_frames=1500, seed=42)
    header = f"{'Policy':<48} | {'HBM(GiB)':>8} | {'OOM':>5} | {'Recall%':>7} | {'MeanL2':>7} | {'MaxL2':>7} | {'ms/fr':>7} | {'FPS':>6}"
    print(header)
    print("-" * len(header))
    for name, r in res_map.items():
        oom_s = str(r.oom_frame) if r.oom_frame is not None else "None"
        print(
            f"{name:<48} | {r.peak_hbm_gib:8.2f} | {oom_s:>5} | "
            f"{r.loop_closure_recall_pct:7.2f} | {r.mean_l2_drift:7.4f} | "
            f"{r.max_l2_drift:7.4f} | {r.avg_latency_ms:7.2f} | {r.steady_fps:6.2f}"
        )

    print("\nAnchor Bank Saturation Stress Sweep (K_max=64, 4 viewpoints/room):")
    for row in run_room_capacity_stress_sweep():
        print(
            f"  R={int(row['num_rooms']):2d} ({int(row['total_viewpoints']):3d} viewpoints) -> "
            f"Recall={row['recall_pct']:6.2f}%, PeakHBM={row['peak_hbm_gib']:.2f} GiB, MeanL2={row['mean_l2_drift']:.4f}"
        )
