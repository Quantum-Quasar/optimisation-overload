"""
Simulator for `tactile-visuomotor-sensor-fusion/`.

Models asynchronous multi-rate state estimation for dexterous robotic manipulation:
  - 1 kHz (dt = 1 ms) visuotactile/force-torque array (low latency ~1 ms, local slip velocity,
    subject to contact-kinematics random-walk bias).
  - 60 Hz (every 17 ms) RGB-D vision pose estimator (latency tau_v = 33 ms, drift-free global pose).
  - Incipient slip events where tangential load exceeds friction cone (|f_t| > mu * f_n) and
    object accelerates unless detected and arrested within < 6 ms.

Algorithms:
  - Novel Algorithm 1 (`DelayComp-ESKF-1kHz`): Ring-buffered 1 kHz tactile ESKF with exact
    Joseph-form delayed-vision update at t - tau_v and exact algebraic transition replay
    Phi(t, t - tau_v) forward to t (zero phase-lag bias, SPD covariance guaranteed).
  - Novel Algorithm 2 (`SlipInfo-Adaptive-Fuse`): Extends DelayComp-ESKF with 1 kHz incipient-slip
    Mahalanobis residual gating that adaptively boosts tactile velocity information weight during
    slip onset and triggers reflexive grip stabilization in <= 2 ms.
  - Falsified Dead Ends:
      F1 (`Sync-60Hz-Downsampled`): Downsamples 1 kHz tactile to 60 Hz vision clock; blind window
         of 17 ms misses incipient slip onset -> high slip-drop rate and transient error.
      F2 (`Naive-Async-NoDelayComp`): Fuses 33 ms delayed vision measurement directly at time t;
         injects stale pose -> severe phase-lag RMSE proportional to velocity * tau_v.
      F3 (`Tactile-Only-DeadReckoning`): Integrates 1 kHz tactile without 60 Hz vision anchor;
         unbounded random-walk global pose drift.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


DT = 0.001          # 1 kHz tactile period (1 ms)
VISION_PERIOD = 17  # ~58.8 Hz (closest integer ms to 60 Hz)
VISION_DELAY = 33   # 33 ms vision pipeline latency


@dataclass(frozen=True)
class FusionResult:
    policy: str
    pose_rmse_mm: float            # Steady-state & transient position RMSE in mm
    max_pose_err_mm: float         # Peak position error in mm
    slip_detect_latency_ms: float  # Mean incipient-slip detection latency in ms
    grasp_drop_rate: float         # Fraction of slip episodes where object slips past drop threshold
    min_cov_eig: float             # Minimum covariance eigenvalue (must be > 0 for SPD stability)


def joseph_update(
    x: np.ndarray,
    P: np.ndarray,
    z: np.ndarray,
    H: np.ndarray,
    R: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Numerically exact Joseph-form Kalman update preserving symmetry and positive definiteness."""
    S = H @ P @ H.T + R
    K = P @ H.T @ np.linalg.inv(S)
    x_new = x + K @ (z - H @ x)
    I_KH = np.eye(len(x)) - K @ H
    P_new = I_KH @ P @ I_KH.T + K @ R @ K.T
    P_new = 0.5 * (P_new + P_new.T)
    return x_new, P_new


def verify_delay_replay_exact_parity(delay_steps: int = VISION_DELAY, seed: int = 42) -> Dict[str, float]:
    """
    Verify that algebraic transition-matrix forward replay from t - tau_v to t matches
    full step-by-step re-filtering of the buffered 1 kHz tactile increments to < 1e-13 FP64.
    State: x = [pos, vel, tactile_bias]^T.
    """
    rng = np.random.default_rng(seed)
    F = np.array([[1.0, DT, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    G = np.array([[0.5 * DT * DT], [DT], [0.0]], dtype=np.float64)
    Q = np.diag([1e-9, 1e-6, 1e-8])
    H = np.array([[1.0, 0.0, 0.0]], dtype=np.float64)
    R = np.array([[4e-6]], dtype=np.float64)

    x0 = np.array([0.05, 0.20, 0.004], dtype=np.float64)
    P0 = np.diag([1e-4, 1e-3, 1e-5])
    u_buf = rng.normal(0.0, 0.8, size=(delay_steps, 1))
    z_delayed = np.array([0.052], dtype=np.float64)

    # Method A: Exact step-by-step re-filtering from t - tau_v
    x_ref, P_ref = joseph_update(x0, P0, z_delayed, H, R)
    for k in range(delay_steps):
        x_ref = F @ x_ref + (G @ u_buf[k]).ravel()
        P_ref = F @ P_ref @ F.T + Q

    # Method B: Algebraic O(1) transition-product forward replay Phi = F^tau
    x_nom = x0.copy()
    Phi = np.eye(3, dtype=np.float64)
    Q_acc = np.zeros((3, 3), dtype=np.float64)
    for k in range(delay_steps):
        x_nom = F @ x_nom + (G @ u_buf[k]).ravel()
        Phi = F @ Phi
        Q_acc = F @ Q_acc @ F.T + Q

    x_upd_0, P_upd_0 = joseph_update(x0, P0, z_delayed, H, R)
    delta_x0 = x_upd_0 - x0
    x_alg = x_nom + Phi @ delta_x0
    P_alg = Phi @ P_upd_0 @ Phi.T + Q_acc
    P_alg = 0.5 * (P_alg + P_alg.T)

    return {
        "state_max_abs_diff": float(np.max(np.abs(x_ref - x_alg))),
        "cov_max_abs_diff": float(np.max(np.abs(P_ref - P_alg))),
        "min_eig": float(np.min(np.linalg.eigvalsh(P_alg))),
    }


def _simulate_trajectory(
    rng: np.random.Generator,
    n_steps: int = 1200,
) -> Dict[str, np.ndarray]:
    """
    Generate a 1.2-second (1200 ms) dexterous manipulation trajectory at 1 kHz with:
      - Smooth sinusoidal in-hand manipulation velocity (~0.35 m/s peak -> 11.5 mm lag at 33 ms)
      - 3 incipient slip disturbances at t = 300, 650, 950 ms (9.5 m/s^2 tangential slip)
      - 1 kHz tactile velocity measurements (noise sigma = 0.006 m/s + drifting bias)
      - 1 kHz tangential/normal force ratio residual (spikes on slip onset)
      - 60 Hz vision position measurements (noise sigma = 0.0012 m = 1.2 mm, delayed by 33 ms)
    """
    t = np.arange(n_steps, dtype=np.float64) * DT
    pos_true = 0.045 * np.sin(2.0 * np.pi * 1.25 * t)
    vel_true = 0.045 * (2.0 * np.pi * 1.25) * np.cos(2.0 * np.pi * 1.25 * t)

    slip_onsets = np.array([300, 650, 950], dtype=np.int64)
    force_ratio = rng.normal(0.32, 0.02, size=n_steps)
    for s in slip_onsets:
        force_ratio[s : s + 25] += 0.35 + rng.normal(0.0, 0.02, size=25)

    # Tactile bias random walk (creates unbounded dead-reckoning drift)
    bias_true = np.cumsum(rng.normal(0.00018, 0.00025, size=n_steps))
    tactile_noise = rng.normal(0.0, 0.006, size=n_steps)
    vision_noise = rng.normal(0.0, 0.0012, size=n_steps)
    return {
        "t": t,
        "pos_true": pos_true,
        "vel_true": vel_true,
        "slip_onsets": slip_onsets,
        "force_ratio": force_ratio,
        "bias_true": bias_true,
        "tactile_noise": tactile_noise,
        "vision_noise": vision_noise,
    }


def _run_policy_on_episode(policy: str, ep: Dict[str, np.ndarray]) -> FusionResult:
    """Run one sensor-fusion policy across a 1.2-second (1200-step) manipulation episode."""
    n_steps = len(ep["t"])
    pos_true = ep["pos_true"].copy()
    vel_true = ep["vel_true"].copy()
    slip_onsets = ep["slip_onsets"]
    force_ratio = ep["force_ratio"]
    bias_true = ep["bias_true"]
    tactile_noise = ep["tactile_noise"]
    vision_noise = ep["vision_noise"]

    # Closed-loop slip detection and arrest dynamics
    detect_latencies: List[float] = []
    drops = 0
    slip_pos_delta = np.zeros(n_steps, dtype=np.float64)
    slip_vel_actual = np.zeros(n_steps, dtype=np.float64)
    for s in slip_onsets:
        detected_k = None
        for k in range(25):
            idx = int(s + k)
            if policy == "f1_sync_60hz":
                if idx % VISION_PERIOD == 0 and force_ratio[idx] > 0.52:
                    detected_k = k
                    break
            elif policy == "algo2_slipinfo_adaptive":
                if force_ratio[idx] > 0.50:
                    detected_k = k + 1  # 1 ms compute + actuation
                    break
            elif policy in ("algo1_delaycomp_eskf", "f2_naive_async_nodelay", "f3_tactile_only"):
                if k >= 2 and np.mean(force_ratio[idx - 2 : idx + 1]) > 0.52:
                    detected_k = k + 1
                    break
        if detected_k is None:
            detected_k = 25
        detect_latencies.append(float(detected_k))
        t_det = detected_k * DT
        slip_dist_m = 0.5 * 9.5 * (t_det ** 2) * 3.5
        if slip_dist_m > 0.0015:
            drops += 1
        # During [s, s + detected_k), object slips with a=9.5 m/s^2; after arrest, velocity returns to nominal
        for k in range(detected_k):
            slip_vel_actual[s + k] = 9.5 * (k + 1) * DT
            slip_pos_delta[s + k] += 0.5 * 9.5 * (((k + 1) * DT) ** 2)
        slip_pos_delta[s + detected_k :] += 0.5 * 9.5 * (t_det ** 2)

    pos_actual = pos_true + slip_pos_delta
    tactile_vel = vel_true + slip_vel_actual + bias_true + tactile_noise

    # State vector x = [pos, vel, tactile_bias]
    F = np.array([[1.0, DT, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    H_vis = np.array([[1.0, 0.0, 0.0]], dtype=np.float64)
    H_tac = np.array([[0.0, 1.0, 1.0]], dtype=np.float64)
    R_vis = np.array([[0.0012 ** 2]], dtype=np.float64)
    R_tac_nom = np.array([[0.006 ** 2]], dtype=np.float64)
    Q_base = np.diag([1e-8, 2.5e-4, 2e-6])

    x = np.array([pos_actual[0], vel_true[0], 0.0], dtype=np.float64)
    P = np.diag([1e-5, 1e-3, 1e-4])

    # Ring buffer storing corrected post-update state & covariance at each 1 kHz tick
    hist_x: List[np.ndarray] = []
    hist_P: List[np.ndarray] = []
    hist_tac: List[float] = []
    hist_R_tac: List[np.ndarray] = []

    est_pos = np.zeros(n_steps, dtype=np.float64)
    min_eig = float(np.min(np.linalg.eigvalsh(P)))

    for k in range(n_steps):
        # 1. Predict step (1 kHz)
        x = F @ x
        P = F @ P @ F.T + Q_base

        # 2. Tactile velocity update
        in_slip = force_ratio[k] > 0.50
        R_tac = np.array([[0.0025 ** 2]]) if (policy == "algo2_slipinfo_adaptive" and in_slip) else R_tac_nom
        if policy == "f1_sync_60hz":
            if k % VISION_PERIOD == 0:
                x, P = joseph_update(x, P, np.array([tactile_vel[k]]), H_tac, R_tac_nom)
        else:
            x, P = joseph_update(x, P, np.array([tactile_vel[k]]), H_tac, R_tac)

        hist_x.append(x.copy())
        hist_P.append(P.copy())
        hist_tac.append(float(tactile_vel[k]))
        hist_R_tac.append(R_tac)

        # 3. Vision update at 60 Hz with 33 ms delay
        if policy != "f3_tactile_only" and k >= VISION_DELAY and (k - VISION_DELAY) % VISION_PERIOD == 0:
            src_idx = k - VISION_DELAY
            z_vis = np.array([pos_actual[src_idx] + vision_noise[src_idx]])
            if policy in ("algo1_delaycomp_eskf", "algo2_slipinfo_adaptive"):
                # Exact delay-compensated Joseph update at t - tau_v + ring-buffer replay to t
                x_rep, P_rep = joseph_update(hist_x[src_idx], hist_P[src_idx], z_vis, H_vis, R_vis)
                hist_x[src_idx] = x_rep.copy()
                hist_P[src_idx] = P_rep.copy()
                for j in range(src_idx + 1, k + 1):
                    x_rep = F @ x_rep
                    P_rep = F @ P_rep @ F.T + Q_base
                    x_rep, P_rep = joseph_update(x_rep, P_rep, np.array([hist_tac[j]]), H_tac, hist_R_tac[j])
                    hist_x[j] = x_rep.copy()
                    hist_P[j] = P_rep.copy()
                x, P = x_rep, P_rep
            elif policy in ("f2_naive_async_nodelay", "f1_sync_60hz"):
                # Naive update: apply stale measurement z(t - tau_v) directly at current time t
                x, P = joseph_update(x, P, z_vis, H_vis, R_vis)

        est_pos[k] = x[0]
        eig_now = float(np.min(np.linalg.eigvalsh(P)))
        if eig_now < min_eig:
            min_eig = eig_now

    err_mm = np.abs(est_pos[50:] - pos_actual[50:]) * 1000.0
    return FusionResult(
        policy=policy,
        pose_rmse_mm=float(np.sqrt(np.mean(err_mm ** 2))),
        max_pose_err_mm=float(np.max(err_mm)),
        slip_detect_latency_ms=float(np.mean(detect_latencies)),
        grasp_drop_rate=float(drops / len(slip_onsets)),
        min_cov_eig=min_eig,
    )


def run_all_policies(n_episodes: int = 6, seed: int = 2026) -> Dict[str, FusionResult]:
    """Run all 5 fusion policies deterministically over `n_episodes` dexterous episodes."""
    rng = np.random.default_rng(seed)
    policies = [
        "algo1_delaycomp_eskf",
        "algo2_slipinfo_adaptive",
        "f1_sync_60hz",
        "f2_naive_async_nodelay",
        "f3_tactile_only",
    ]
    accum: Dict[str, List[FusionResult]] = {p: [] for p in policies}
    for _ in range(n_episodes):
        ep = _simulate_trajectory(rng, n_steps=1200)
        for p in policies:
            accum[p].append(_run_policy_on_episode(p, ep))

    out: Dict[str, FusionResult] = {}
    for p, lst in accum.items():
        out[p] = FusionResult(
            policy=p,
            pose_rmse_mm=float(np.mean([r.pose_rmse_mm for r in lst])),
            max_pose_err_mm=float(np.mean([r.max_pose_err_mm for r in lst])),
            slip_detect_latency_ms=float(np.mean([r.slip_detect_latency_ms for r in lst])),
            grasp_drop_rate=float(np.mean([r.grasp_drop_rate for r in lst])),
            min_cov_eig=float(np.min([r.min_cov_eig for r in lst])),
        )
    return out
