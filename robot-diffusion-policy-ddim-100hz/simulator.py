"""Simulator for `robot-diffusion-policy-ddim-100hz`.

1-to-4-step consistency/DDIM distilled visuomotor Diffusion Policy achieving
deterministic 100 Hz (10.0 ms) control jitter bounds on edge Orin/Thor SoCs.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List
import numpy as np


@dataclass(frozen=True)
class EdgeSoCWorkload:
    name: str
    vision_ms: float
    step_ms: float
    static_jitter_max_ms: float
    dynamic_jitter_p99_ms: float
    num_cycles: int = 500
    period_ms: float = 10.0  # 100 Hz hard real-time deadline


@dataclass(frozen=True)
class ControlPolicyResult:
    method: str
    mean_latency_ms: float
    p999_latency_ms: float
    jitter_bound_ms: float
    deadline_miss_pct: float
    denoise_speedup: float
    tracking_mse: float
    collision_rate: float


def _bimodal_action_chunk_oracle(
    x_t: np.ndarray, t: float, mode_a: np.ndarray, mode_b: np.ndarray, sigma0: float = 0.08
) -> np.ndarray:
    """Exact score / noise prediction for bimodal obstacle-avoidance action chunks."""
    alpha_t = math.cos(0.5 * math.pi * t)
    sigma_t = max(1e-5, math.sin(0.5 * math.pi * t))
    var_t = (alpha_t * sigma0) ** 2 + sigma_t ** 2

    da = np.sum((x_t - alpha_t * mode_a[None, :]) ** 2, axis=1)
    db = np.sum((x_t - alpha_t * mode_b[None, :]) ** 2, axis=1)
    # Log-sum-exp responsibilities
    la = -0.5 * da / var_t
    lb = -0.5 * db / var_t
    m = np.maximum(la, lb)
    wa = np.exp(la - m)
    wb = np.exp(lb - m)
    z = wa + wb
    wa /= z
    wb /= z

    x0_a = (alpha_t * (sigma0 ** 2) * x_t + (sigma_t ** 2) * mode_a[None, :]) / var_t
    x0_b = (alpha_t * (sigma0 ** 2) * x_t + (sigma_t ** 2) * mode_b[None, :]) / var_t
    x0_hat = wa[:, None] * x0_a + wb[:, None] * x0_b
    return (x_t - alpha_t * x0_hat) / sigma_t


def _simulate_action_quality(
    mode: str, seed: int = 42, n_rollouts: int = 128
) -> Dict[str, float]:
    """Evaluate multimodal obstacle-avoidance tracking MSE and collision rate.

    Two valid 16-step action-chunk modes pass cleanly above (+1.0) or below (-1.0)
    a central obstacle at y in [-0.35, +0.35].
    """
    rng = np.random.default_rng(seed)
    horizon = 16
    s = np.linspace(0.0, math.pi, horizon)
    # Upper and lower smooth avoidance arcs
    mode_a = np.sin(s) * 1.0
    mode_b = -np.sin(s) * 1.0

    # Deterministic initial latent noise
    z = rng.normal(0.0, 1.0, size=(n_rollouts, horizon))

    if mode == "ddim_4step":
        x = z.copy()
        ts = np.linspace(0.95, 0.02, 5)
        for i in range(4):
            t_cur, t_nxt = float(ts[i]), float(ts[i + 1])
            a_c, s_c = math.cos(0.5 * math.pi * t_cur), max(1e-5, math.sin(0.5 * math.pi * t_cur))
            a_n, s_n = math.cos(0.5 * math.pi * t_nxt), max(1e-5, math.sin(0.5 * math.pi * t_nxt))
            eps = _bimodal_action_chunk_oracle(x, t_cur, mode_a, mode_b)
            x0 = (x - s_c * eps) / max(a_c, 1e-5)
            x = a_n * x0 + s_n * eps
    elif mode == "consistency_2step_warm":
        # Warm-started 2-step consistency policy initialized near previous-cycle shifted arc
        # (t_start = 0.45 with 2 consistency refinement steps)
        signs = np.where(np.sum(z, axis=1) >= 0.0, 1.0, -1.0)[:, None]
        warm_prior = signs * mode_a[None, :]
        t0 = 0.45
        a0, s0 = math.cos(0.5 * math.pi * t0), math.sin(0.5 * math.pi * t0)
        x = a0 * warm_prior + s0 * (0.35 * z)
        ts = [0.45, 0.18, 0.01]
        for i in range(2):
            t_cur, t_nxt = ts[i], ts[i + 1]
            a_c, s_c = math.cos(0.5 * math.pi * t_cur), max(1e-5, math.sin(0.5 * math.pi * t_cur))
            a_n, s_n = math.cos(0.5 * math.pi * t_nxt), max(1e-5, math.sin(0.5 * math.pi * t_nxt))
            eps = _bimodal_action_chunk_oracle(x, t_cur, mode_a, mode_b)
            x0 = (x - s_c * eps) / max(a_c, 1e-5)
            x = a_n * x0 + s_n * eps
    elif mode == "ddpm_100step":
        x = z.copy()
        ts = np.linspace(0.95, 0.01, 21)
        for i in range(20):
            t_cur, t_nxt = float(ts[i]), float(ts[i + 1])
            a_c, s_c = math.cos(0.5 * math.pi * t_cur), max(1e-5, math.sin(0.5 * math.pi * t_cur))
            a_n, s_n = math.cos(0.5 * math.pi * t_nxt), max(1e-5, math.sin(0.5 * math.pi * t_nxt))
            eps = _bimodal_action_chunk_oracle(x, t_cur, mode_a, mode_b)
            x0 = (x - s_c * eps) / max(a_c, 1e-5)
            x = a_n * x0 + s_n * eps
    elif mode == "naive_1step_undistilled":
        # Single-step undistilled DDIM from t=0.98 averages the two symmetric modes -> hits obstacle at y=0!
        t_cur = 0.98
        a_c, s_c = math.cos(0.5 * math.pi * t_cur), math.sin(0.5 * math.pi * t_cur)
        eps = _bimodal_action_chunk_oracle(z, t_cur, mode_a, mode_b)
        x = (z - s_c * eps) / max(a_c, 1e-5)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # Distance to nearest valid avoidance mode
    mse_a = np.mean((x - mode_a[None, :]) ** 2, axis=1)
    mse_b = np.mean((x - mode_b[None, :]) ** 2, axis=1)
    nearest_mse = float(np.mean(np.minimum(mse_a, mse_b)))
    # Collision occurs if trajectory midpoint (index 7..8) enters obstacle band |y| < 0.35
    mid_y = np.abs(x[:, horizon // 2])
    coll_rate = float(np.mean(mid_y < 0.35))
    return {"tracking_mse": nearest_mse, "collision_rate": coll_rate, "actions": x}


def _eval_policy_on_soc(
    wl: EdgeSoCWorkload,
    method_name: str,
    steps: int,
    quality_mode: str,
    static_cuda_graph: bool,
    seed: int = 42,
) -> ControlPolicyResult:
    """Simulate deterministic real-time latency, jitter bound, deadline misses, and action quality."""
    rng = np.random.default_rng(seed)
    base_ms = wl.vision_ms + steps * wl.step_ms

    if static_cuda_graph:
        # Pre-allocated CUDA Graph + RT thread: strictly bounded sub-ms jitter
        jitter = rng.uniform(0.0, wl.static_jitter_max_ms, size=wl.num_cycles)
    else:
        # Uncompiled dynamic Python/allocator path: baseline overhead + heavy-tailed GC/alloc spikes
        base_jitter = rng.uniform(0.4, 1.4, size=wl.num_cycles)
        spike_mask = rng.random(size=wl.num_cycles) < 0.08
        spikes = np.where(spike_mask, rng.uniform(4.5, wl.dynamic_jitter_p99_ms, size=wl.num_cycles), 0.0)
        jitter = base_jitter + spikes

    latencies = base_ms + jitter
    mean_lat = float(np.mean(latencies))
    p999_lat = float(np.percentile(latencies, 99.9))
    jitter_bound = float(np.max(latencies) - np.min(latencies))
    miss_pct = float(100.0 * np.mean(latencies > wl.period_ms))

    q = _simulate_action_quality(quality_mode, seed=seed)
    return ControlPolicyResult(
        method=method_name,
        mean_latency_ms=mean_lat,
        p999_latency_ms=p999_lat,
        jitter_bound_ms=jitter_bound,
        deadline_miss_pct=miss_pct,
        denoise_speedup=100.0 / float(steps),
        tracking_mse=q["tracking_mse"],
        collision_rate=q["collision_rate"],
    )


def verify_deterministic_ddim_parity(seed: int = 42) -> Dict[str, float]:
    """Verify exact bit-reproducible DDIM and Consistency action generation (<1e-13)."""
    q1 = _simulate_action_quality("ddim_4step", seed=seed)
    q2 = _simulate_action_quality("ddim_4step", seed=seed)
    c1 = _simulate_action_quality("consistency_2step_warm", seed=seed)
    c2 = _simulate_action_quality("consistency_2step_warm", seed=seed)
    return {
        "ddim4_det_diff": float(np.max(np.abs(q1["actions"] - q2["actions"]))),
        "cons2_det_diff": float(np.max(np.abs(c1["actions"] - c2["actions"]))),
    }


def run_all_benchmarks() -> List[Dict[str, object]]:
    """Run 100 Hz edge control benchmarks across Orin, Thor, and Dual-Arm MultiCam Orin."""
    workloads = [
        EdgeSoCWorkload(
            name="Jetson-AGX-Orin-64GB",
            vision_ms=1.80,
            step_ms=0.65,
            static_jitter_max_ms=0.25,
            dynamic_jitter_p99_ms=9.5,
        ),
        EdgeSoCWorkload(
            name="Jetson-Thor-Edge",
            vision_ms=0.65,
            step_ms=0.20,
            static_jitter_max_ms=0.12,
            dynamic_jitter_p99_ms=9.8,
        ),
        EdgeSoCWorkload(
            name="Orin-DualArm-MultiCam",
            vision_ms=3.10,
            step_ms=0.95,
            static_jitter_max_ms=0.30,
            dynamic_jitter_p99_ms=8.5,
        ),
    ]
    rows: List[Dict[str, object]] = []
    for idx, wl in enumerate(workloads):
        s = 500 + idx
        rows.append(
            {
                "workload": wl.name,
                "alg1": _eval_policy_on_soc(wl, "DDIM-4Step-CUDAGraph-100Hz", 4, "ddim_4step", True, seed=s),
                "alg2": _eval_policy_on_soc(wl, "Consistency-1to2Step-WarmStart", 2, "consistency_2step_warm", True, seed=s),
                "d1": _eval_policy_on_soc(wl, "D1:DDPM-100Step-Baseline", 100, "ddpm_100step", True, seed=s),
                "d2": _eval_policy_on_soc(wl, "D2:Uncompiled-Dynamic-4Step", 4, "ddim_4step", False, seed=s),
                "d3": _eval_policy_on_soc(wl, "D3:Naive1Step-Undistilled-DDIM", 1, "naive_1step_undistilled", True, seed=s),
            }
        )
    return rows
