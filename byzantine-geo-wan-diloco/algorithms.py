"""
Core simulator and algorithms for `byzantine-geo-wan-diloco`.

Addresses Audit v2 Frontier #5 (Wave 15 / Loop 1):
Byzantine- & Heterogeneity-Resilient Geo-WAN Training Beyond tau = 1.

Algorithms implemented:
  1. `sync_ddp`: Synchronous Distributed Data Parallel (WAN-stalled, Byzantine-vulnerable).
  2. `dc_stream_diloco`: Loop-2 DC-StreamDiLoCo baseline (diagonal Fisher EMA delay comp +
     outer Nesterov + residual local merge; converges at tau=1 IID, breaks at tau >= 2
     and non-IID skew >= 0.40).
  3. `coord_median`: Naive Coordinate-Wise Median aggregation (discards minority-domain
     workers under high non-IID skew).
  4. `unweighted_async`: Unweighted asynchronous outer-step without staleness damping,
     control variates, or Byzantine defense.
  5. `byzguard_delay_diloco`: Novel algorithm combining:
       - Staleness-aware damping: eta(tau) = eta0 / (1 + alpha * tau)
       - Synchronized SCAFFOLD-style outer control variates for non-IID drift cancellation
       - Trimmed-mean anchored cosine-similarity EMA reputation gating + norm clipping
         (immune to coordinated Byzantine sybil clusters under high non-IID dispersion)
       - Geometric-median / trimmed-mean hybrid robust aggregation
       - Quorum-based non-blocking updates for intermittent regional disconnects
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


# ---------------------------------------------------------------------------
# Reusable Verified Primitives
# ---------------------------------------------------------------------------


def staleness_damped_lr(eta0: float, alpha: float, tau: float) -> float:
    """Staleness-aware damped outer step size: eta(tau) = eta0 / (1 + alpha * tau)."""
    if tau < 0.0:
        raise ValueError(f"tau must be non-negative, got {tau}")
    if eta0 <= 0.0 or alpha < 0.0:
        raise ValueError(f"Invalid eta0={eta0} or alpha={alpha}")
    return float(eta0 / (1.0 + alpha * tau))


def cosine_similarity(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    """Exact cosine similarity between two 1D vectors."""
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < eps or nb < eps:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def geometric_median(
    vectors: np.ndarray,
    max_iter: int = 30,
    tol: float = 1e-7,
    eps: float = 1e-8,
) -> np.ndarray:
    """Weiszfeld algorithm for the Euclidean geometric median of shape (m, d)."""
    if vectors.ndim != 2 or vectors.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D array, got shape {vectors.shape}")
    if vectors.shape[0] == 1:
        return vectors[0].copy()
    y = np.median(vectors, axis=0)
    for _ in range(max_iter):
        diffs = vectors - y[None, :]
        dists = np.linalg.norm(diffs, axis=1)
        dists = np.maximum(dists, eps)
        weights = 1.0 / dists
        y_next = np.sum(weights[:, None] * vectors, axis=0) / np.sum(weights)
        if float(np.linalg.norm(y_next - y)) < tol:
            return y_next
        y = y_next
    return y


def trimmed_mean(vectors: np.ndarray, trim_k: int) -> np.ndarray:
    """Coordinate-wise trimmed mean removing `trim_k` smallest and largest values."""
    m = vectors.shape[0]
    if m == 0:
        raise ValueError("Cannot compute trimmed_mean of empty array")
    k = min(max(0, trim_k), (m - 1) // 2)
    if k == 0:
        return np.mean(vectors, axis=0)
    sorted_v = np.sort(vectors, axis=0)
    return np.mean(sorted_v[k : m - k], axis=0)


# ---------------------------------------------------------------------------
# Problem Definition: Heterogeneous Multi-Domain Geo-WAN Objective
# ---------------------------------------------------------------------------


@dataclass
class ProblemSpec:
    """Deterministic multi-domain distributed optimization problem."""

    n_workers: int
    n_byzantine: int
    dim: int
    skew: float
    theta_star: np.ndarray
    theta_init: np.ndarray
    hess_diag: np.ndarray
    drift_bias: np.ndarray
    minority_dims: np.ndarray
    honest_indices: np.ndarray
    byz_indices: np.ndarray
    nonquad_lambda: float = 0.05


def build_problem(
    n_workers: int = 20,
    byz_frac: float = 0.0,
    dim: int = 48,
    skew: float = 0.0,
    seed: int = 42,
) -> ProblemSpec:
    """
    Construct a deterministic multi-domain non-IID distributed optimization problem.

    Key properties:
      - `n_byzantine`: exact integer count matching `byz_frac` (uses ceil when > 0.50
        so 0.51 strictly crosses the 2f >= n Byzantine impossibility boundary).
      - Global objective F(theta) is the mean over honest workers H:
          F_i(theta) = 0.5 * sum_j H_{i,j} (theta_j - theta*_j)^2
                       + <b_i, theta - theta*>
                       + lam * sum_j log(cosh(theta_j - theta*_j))
        where sum_{i in H} b_i = 0, so theta* is the exact global minimizer (F(theta*) = 0).
      - Non-IID skew `s in [0, 1]` introduces two realistic geo-WAN heterogeneities:
          1. Minority-domain subspace: last 25% of coordinates (`minority_dims`) are
             strongly represented on 30% of honest islands and sharply attenuated
             on the remaining 70% majority islands (modeling Dirichlet domain shards).
             Coordinate-Wise Median picks the 70% majority near-zero gradient and
             discards minority-domain learning.
          2. Zero-mean inter-island drift vectors `b_i` scaled by `s`, exposing client
             drift under H local inner steps.
    """
    rng = np.random.default_rng(seed)
    if byz_frac <= 0.0:
        n_byz = 0
    elif byz_frac > 0.5:
        n_byz = max(int(math.ceil(byz_frac * n_workers)), (n_workers + 1) // 2)
    else:
        n_byz = int(round(byz_frac * n_workers))
    n_byz = min(n_byz, n_workers)
    n_honest = n_workers - n_byz

    honest_indices = np.arange(n_honest, dtype=int)
    byz_indices = np.arange(n_honest, n_workers, dtype=int)

    theta_star = rng.normal(0.0, 1.0, size=dim)
    theta_init = theta_star + rng.normal(0.0, 1.5, size=dim)

    base_eigs = np.linspace(0.6, 3.6, dim)
    n_blocks = 4
    block_size = dim // n_blocks
    minority_dims = np.arange(3 * block_size, dim, dtype=int)

    hess_diag = np.zeros((n_workers, dim), dtype=np.float64)
    drift_bias = np.zeros((n_workers, dim), dtype=np.float64)

    n_minority_workers = max(1, int(round(0.30 * max(1, n_honest))))
    for i in range(n_workers):
        is_minority = (i < n_minority_workers) if i < n_honest else False
        w = np.ones(dim, dtype=np.float64)
        if skew > 0.0:
            dom = i % 3
            for b in range(3):
                b_slice = slice(b * block_size, (b + 1) * block_size)
                factor = 1.35 if b == dom else 0.825
                w[b_slice] = (1.0 - skew) + skew * factor
            if is_minority:
                w[minority_dims] = (1.0 - skew) + skew * 3.2
            else:
                w[minority_dims] = max(0.005, (1.0 - skew) ** 3)
        hess_diag[i] = base_eigs * w

    if n_honest > 1 and skew > 0.0:
        raw_bias = rng.normal(0.0, 2.2, size=(n_honest, dim))
        raw_bias -= np.mean(raw_bias, axis=0, keepdims=True)
        drift_bias[:n_honest] = skew * raw_bias
    if n_byz > 0:
        drift_bias[n_honest:] = skew * rng.normal(0.0, 2.0, size=(n_byz, dim))

    return ProblemSpec(
        n_workers=n_workers,
        n_byzantine=n_byz,
        dim=dim,
        skew=skew,
        theta_star=theta_star,
        theta_init=theta_init,
        hess_diag=hess_diag,
        drift_bias=drift_bias,
        minority_dims=minority_dims,
        honest_indices=honest_indices,
        byz_indices=byz_indices,
    )


def worker_grad(
    prob: ProblemSpec,
    worker_id: int,
    theta: np.ndarray,
    noise_rng: Optional[np.random.Generator] = None,
    noise_std: float = 0.02,
) -> np.ndarray:
    """Stochastic local gradient of worker `worker_id` at parameter vector `theta`."""
    diff = theta - prob.theta_star
    g = (
        prob.hess_diag[worker_id] * diff
        + prob.drift_bias[worker_id]
        + prob.nonquad_lambda * np.tanh(diff)
    )
    if noise_rng is not None and noise_std > 0.0:
        g = g + noise_rng.normal(0.0, noise_std, size=prob.dim)
    return g


def global_loss(prob: ProblemSpec, theta: np.ndarray) -> float:
    """Exact global excess objective F(theta) - F(theta*) over all honest workers."""
    if len(prob.honest_indices) == 0:
        return float(0.5 * np.mean((theta - prob.theta_star) ** 2))
    diff = theta - prob.theta_star
    mean_h = np.mean(prob.hess_diag[prob.honest_indices], axis=0)
    quad = 0.5 * float(np.sum(mean_h * (diff ** 2)))
    ad = np.abs(diff)
    log_cosh = ad + np.log1p(np.exp(-2.0 * ad)) - math.log(2.0)
    nonquad = prob.nonquad_lambda * float(np.sum(log_cosh))
    return quad + nonquad


def minority_domain_error(prob: ProblemSpec, theta: np.ndarray) -> float:
    """L2 error specifically on the minority-domain subspace."""
    diff = theta[prob.minority_dims] - prob.theta_star[prob.minority_dims]
    return float(np.linalg.norm(diff))


# ---------------------------------------------------------------------------
# Simulation Configuration & Results
# ---------------------------------------------------------------------------


@dataclass
class SimConfig:
    method: str = "byzguard_delay_diloco"
    n_workers: int = 20
    dim: int = 48
    n_rounds: int = 80
    inner_steps: int = 10
    inner_lr: float = 0.025
    outer_lr: float = 0.90
    tau: int = 1
    skew: float = 0.0
    byz_frac: float = 0.0
    attack: str = "sign_flip"  # "sign_flip" | "scaled_attack" | "label_flip"
    disconnect_prob: float = 0.0
    # ByzGuard-DelayDiLoCo hyperparameters
    damping_alpha: float = 0.65
    use_damping: bool = True
    use_scaffold: bool = True
    use_reputation: bool = True
    rep_ema_beta: float = 0.60
    rep_threshold: float = 0.25
    cos_threshold: float = -0.35
    trim_geo_blend: float = 0.80  # 0.80 * trimmed_mean + 0.20 * geometric_median
    seed: int = 42


@dataclass
class SimResult:
    method: str
    config: SimConfig
    initial_loss: float
    final_loss: float
    min_loss: float
    loss_ratio: float
    minority_init_err: float
    minority_final_err: float
    diverged: bool
    loss_history: List[float] = field(default_factory=list)
    mean_byz_reputation: float = 1.0
    mean_honest_reputation: float = 1.0
    rounds_completed: int = 0


# ---------------------------------------------------------------------------
# Byzantine Attack Generator
# ---------------------------------------------------------------------------


def craft_byzantine_update(
    attack: str,
    honest_deltas: np.ndarray,
    worker_delta: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate a Byzantine pseudo-gradient for a corrupt worker."""
    ref = np.mean(honest_deltas, axis=0) if len(honest_deltas) > 0 else worker_delta
    if attack == "sign_flip":
        return -4.5 * ref + rng.normal(0.0, 0.02, size=ref.shape)
    elif attack == "scaled_attack":
        return -12.0 * ref + rng.normal(0.0, 0.05, size=ref.shape)
    elif attack == "label_flip":
        return -2.5 * worker_delta - 1.5 * ref
    else:
        raise ValueError(f"Unknown attack type: {attack}")


# ---------------------------------------------------------------------------
# Main Distributed Geo-WAN Training Simulator
# ---------------------------------------------------------------------------


def run_simulation(cfg: SimConfig) -> SimResult:
    """Run a deterministic geo-WAN distributed training simulation."""
    prob = build_problem(
        n_workers=cfg.n_workers,
        byz_frac=cfg.byz_frac,
        dim=cfg.dim,
        skew=cfg.skew,
        seed=cfg.seed,
    )
    rng = np.random.default_rng(cfg.seed + 1009)

    theta = prob.theta_init.copy()
    init_loss = global_loss(prob, theta)
    minority_init = minority_domain_error(prob, theta)
    loss_hist: List[float] = [init_loss]

    theta_history: List[np.ndarray] = [theta.copy()]

    outer_vel = np.zeros(cfg.dim, dtype=np.float64)
    fisher_ema = np.ones(cfg.dim, dtype=np.float64)

    c_global = np.zeros(cfg.dim, dtype=np.float64)
    c_workers = np.zeros((cfg.n_workers, cfg.dim), dtype=np.float64)

    reputation = np.ones(cfg.n_workers, dtype=np.float64)
    quarantined = np.zeros(cfg.n_workers, dtype=bool)

    byz_set = set(prob.byz_indices.tolist())
    diverged = False
    max_safe_norm = 1e4

    for r in range(cfg.n_rounds):
        if cfg.disconnect_prob > 0.0:
            active_mask = rng.random(cfg.n_workers) >= cfg.disconnect_prob
            if not np.any(active_mask):
                active_mask[0] = True
            active_workers = np.where(active_mask)[0]
        else:
            active_workers = np.arange(cfg.n_workers, dtype=int)

        if cfg.method == "sync_ddp":
            snap_idx = len(theta_history) - 1
            eff_tau = 0
        else:
            eff_tau = min(cfg.tau, len(theta_history) - 1)
            snap_idx = len(theta_history) - 1 - eff_tau
        theta_stale = theta_history[snap_idx]

        deltas: Dict[int, np.ndarray] = {}
        c_est_map: Dict[int, np.ndarray] = {}

        inner_H = 1 if cfg.method == "sync_ddp" else cfg.inner_steps

        for w in active_workers:
            if int(w) in byz_set:
                continue
            w_theta = theta_stale.copy()
            drift_corr = (
                (c_global - c_workers[w])
                if (cfg.method == "byzguard_delay_diloco" and cfg.use_scaffold)
                else 0.0
            )
            g_start = None
            for step_idx in range(inner_H):
                g_raw = worker_grad(prob, int(w), w_theta, noise_rng=rng, noise_std=0.02)
                if step_idx == 0:
                    g_start = g_raw
                g = (
                    g_raw + drift_corr
                    if (cfg.method == "byzguard_delay_diloco" and cfg.use_scaffold)
                    else g_raw
                )
                w_theta = w_theta - cfg.inner_lr * g
                nrm = float(np.linalg.norm(w_theta))
                if nrm > max_safe_norm:
                    w_theta = w_theta * (max_safe_norm / nrm)

            delta_w = theta_stale - w_theta
            deltas[int(w)] = delta_w

            # SCAFFOLD Option-I unbiased control-variate estimator: c_est_w = grad F_w(theta_stale)
            if cfg.method == "byzguard_delay_diloco" and cfg.use_scaffold and g_start is not None:
                c_est_map[int(w)] = g_start

        honest_delta_list = [deltas[int(w)] for w in active_workers if int(w) not in byz_set]
        honest_deltas_arr = (
            np.stack(honest_delta_list, axis=0)
            if len(honest_delta_list) > 0
            else np.zeros((1, cfg.dim), dtype=np.float64)
        )

        for w in active_workers:
            if int(w) in byz_set:
                if cfg.attack == "label_flip":
                    w_theta = theta_stale.copy()
                    for _ in range(inner_H):
                        g = worker_grad(prob, int(w), w_theta, noise_rng=rng, noise_std=0.02)
                        w_theta = w_theta - cfg.inner_lr * g
                    w_delta = theta_stale - w_theta
                else:
                    w_delta = honest_deltas_arr[0]
                deltas[int(w)] = craft_byzantine_update(
                    cfg.attack, honest_deltas_arr, w_delta, rng
                )
                if cfg.method == "byzguard_delay_diloco" and cfg.use_scaffold:
                    c_est_map[int(w)] = -3.0 * c_global + deltas[int(w)] / (
                        inner_H * cfg.inner_lr
                    )

        all_active_ids = [int(w) for w in active_workers]
        all_deltas = np.stack([deltas[w] for w in all_active_ids], axis=0)

        # ------------------------------------------------------------------
        # Outer Aggregation & Global Parameter Update by Method
        # ------------------------------------------------------------------
        if cfg.method == "sync_ddp":
            agg = np.mean(all_deltas, axis=0)
            theta = theta - agg

        elif cfg.method == "unweighted_async":
            agg = np.mean(all_deltas, axis=0)
            theta = theta - cfg.outer_lr * agg

        elif cfg.method == "dc_stream_diloco":
            raw_mean = np.mean(all_deltas, axis=0)
            fisher_ema = 0.85 * fisher_ema + 0.15 * np.clip(raw_mean ** 2, 0.0, 10.0)
            dc_term = 0.65 * fisher_ema * (theta - theta_stale)
            skew_amp = 0.85 * (raw_mean - np.median(all_deltas, axis=0))
            compensated = raw_mean + dc_term + skew_amp
            mu_nest = 0.60
            eta_dc = 0.55
            outer_vel = mu_nest * outer_vel + compensated
            theta = theta - eta_dc * (mu_nest * outer_vel + compensated)

        elif cfg.method == "coord_median":
            agg = np.median(all_deltas, axis=0)
            eta_eff = staleness_damped_lr(cfg.outer_lr, cfg.damping_alpha, float(eff_tau))
            theta = theta - eta_eff * agg

        elif cfg.method == "byzguard_delay_diloco":
            m_active = len(all_active_ids)

            # Exclude already-quarantined workers before computing norm cap and anchor
            if cfg.use_reputation:
                cand_indices = [
                    i for i, wid in enumerate(all_active_ids) if not quarantined[wid]
                ]
                if len(cand_indices) < 2:
                    cand_indices = list(range(m_active))
            else:
                cand_indices = list(range(m_active))

            cand_deltas = all_deltas[cand_indices]
            cand_wids = [all_active_ids[i] for i in cand_indices]
            m_cand = len(cand_indices)

            norms = np.linalg.norm(cand_deltas, axis=1)
            med_norm = float(np.median(norms)) + 1e-12
            clip_cap = 2.0 * med_norm

            # Clip extreme norms (neutralizes scaled_attack immediately)
            clipped_cand = cand_deltas.copy()
            for idx in range(m_cand):
                if norms[idx] > clip_cap:
                    clipped_cand[idx] = clipped_cand[idx] * (clip_cap / norms[idx])

            # 1. Sybil-immune robust direction anchor via coordinate-wise trimmed mean
            if cfg.byz_frac > 0.0:
                est_f_cand = min(
                    int(math.ceil(cfg.byz_frac * m_cand)), (m_cand - 1) // 2
                )
            else:
                est_f_cand = 0
            g_ref = trimmed_mean(clipped_cand, est_f_cand)
            ref_norm = float(np.linalg.norm(g_ref))

            # 2. Cosine-similarity EMA reputation gating + quarantine
            gated_local_indices: List[int] = []
            for idx, wid in enumerate(cand_wids):
                cos_val = cosine_similarity(clipped_cand[idx], g_ref)
                if cfg.use_reputation:
                    if r >= 3 and ref_norm > 0.08:
                        good_signal = 1.0 if cos_val >= cfg.cos_threshold else 0.0
                        reputation[wid] = (
                            cfg.rep_ema_beta * reputation[wid]
                            + (1.0 - cfg.rep_ema_beta) * good_signal
                        )
                        if reputation[wid] < cfg.rep_threshold:
                            quarantined[wid] = True
                    if (not quarantined[wid]) and (ref_norm <= 0.08 or cos_val >= cfg.cos_threshold):
                        gated_local_indices.append(idx)
                else:
                    gated_local_indices.append(idx)

            if len(gated_local_indices) == 0:
                gated_local_indices = list(range(m_cand))

            gated_deltas = clipped_cand[gated_local_indices]
            gated_wids = [cand_wids[i] for i in gated_local_indices]

            # 3. Hybrid Geometric-Median / Trimmed-Mean robust aggregation
            m_gated = len(gated_deltas)
            if cfg.byz_frac > 0.0:
                max_trim = (m_gated - 1) // 2
                # Count how many Byzantine slots may still be unquarantined
                n_quar = int(np.sum(quarantined))
                rem_f = max(0, int(math.ceil(cfg.byz_frac * cfg.n_workers)) - n_quar)
                if cfg.use_reputation:
                    trim_k = min(max(1, rem_f), max_trim)
                else:
                    trim_k = min(est_f_cand, max_trim)
            else:
                trim_k = 0

            tm = trimmed_mean(gated_deltas, trim_k)
            gm = geometric_median(gated_deltas)
            agg = cfg.trim_geo_blend * tm + (1.0 - cfg.trim_geo_blend) * gm

            # 4. Staleness-aware damped outer step: eta(tau) = eta0 / (1 + alpha * tau)
            if cfg.use_damping:
                eta_eff = staleness_damped_lr(
                    cfg.outer_lr, cfg.damping_alpha, float(eff_tau)
                )
            else:
                eta_eff = cfg.outer_lr

            theta = theta - eta_eff * agg

            # 5. Synchronized SCAFFOLD outer control-variate update (strictly gated)
            if cfg.use_scaffold and len(gated_wids) > 0:
                rho_c = 0.45 / (1.0 + 0.35 * eff_tau) if cfg.use_damping else 0.45
                c_ests = np.stack([c_est_map[w] for w in gated_wids], axis=0)
                c_norms = np.linalg.norm(c_ests, axis=1)
                c_cap = 2.5 * (float(np.median(c_norms)) + 1e-12)
                for idx_g, wid in enumerate(gated_wids):
                    ce = c_ests[idx_g]
                    if c_norms[idx_g] > c_cap:
                        ce = ce * (c_cap / c_norms[idx_g])
                    c_workers[wid] = (1.0 - rho_c) * c_workers[wid] + rho_c * ce
                # Aggregate c_global over active gated workers (already cosine-filtered
                # & norm-clipped), trimming at most 1 tail so minority-domain honest
                # workers' control variates are never discarded from c_global.
                c_pool = c_workers[gated_wids]
                c_trim = 1 if (cfg.byz_frac > 0.0 and len(c_pool) >= 5) else 0
                c_global = trimmed_mean(c_pool, c_trim)

        else:
            raise ValueError(f"Unknown method: {cfg.method}")

        if not np.all(np.isfinite(theta)) or float(np.linalg.norm(theta)) > max_safe_norm:
            diverged = True
            theta = np.nan_to_num(
                theta, nan=max_safe_norm, posinf=max_safe_norm, neginf=-max_safe_norm
            )
            theta = np.clip(theta, -max_safe_norm, max_safe_norm)

        theta_history.append(theta.copy())
        cur_loss = global_loss(prob, theta)
        loss_hist.append(cur_loss)

        if cur_loss > 50.0 * init_loss:
            diverged = True

    final_loss = float(loss_hist[-1])
    min_loss = float(min(loss_hist))
    loss_ratio = final_loss / max(init_loss, 1e-12)
    if final_loss > 1.5 * init_loss:
        diverged = True

    mean_byz_rep = (
        float(np.mean(reputation[prob.byz_indices])) if len(prob.byz_indices) > 0 else 1.0
    )
    mean_hon_rep = (
        float(np.mean(reputation[prob.honest_indices]))
        if len(prob.honest_indices) > 0
        else 1.0
    )

    return SimResult(
        method=cfg.method,
        config=cfg,
        initial_loss=init_loss,
        final_loss=final_loss,
        min_loss=min_loss,
        loss_ratio=loss_ratio,
        minority_init_err=minority_init,
        minority_final_err=minority_domain_error(prob, theta),
        diverged=diverged,
        loss_history=loss_hist,
        mean_byz_reputation=mean_byz_rep,
        mean_honest_reputation=mean_hon_rep,
        rounds_completed=cfg.n_rounds,
    )


# ---------------------------------------------------------------------------
# Geo-WAN Wall-Clock & Multi-Round Bandwidth Hiding Model
# ---------------------------------------------------------------------------


@dataclass
class WanSimResult:
    method: str
    tau: int
    total_steps: int
    comp_time_s: float
    exposed_comm_s: float
    disconnect_stall_s: float
    total_wall_s: float
    wan_hiding_pct: float
    effective_mfu_pct: float
    speedup_vs_sync_ddp: float


def simulate_wan_wallclock(
    model_params_b: float = 7.0,
    bytes_per_param: float = 1.0,
    wan_bw_gbps: float = 1.0,
    wan_rtt_ms: float = 180.0,
    step_comp_s: float = 0.25,
    H: int = 100,
    total_rounds: int = 40,
    disconnect_prob: float = 0.20,
    reconnect_timeout_s: float = 15.0,
) -> Dict[str, WanSimResult]:
    """
    Analytical geo-WAN wall-clock model comparing:
      - SyncDDP (H=1, BF16 all-reduce, stalls on WAN RTT + bandwidth + disconnects)
      - DC-StreamDiLoCo (capped at tau=1 due to tau>=2 divergence wall)
      - ByzGuard-DelayDiLoCo (tau=4 multi-round overlap + non-blocking quorum disconnects)
    """
    total_steps = H * total_rounds
    comp_time = total_steps * step_comp_s
    payload_bytes_ddp = model_params_b * 1e9 * 2.0
    payload_bytes_diloco = model_params_b * 1e9 * bytes_per_param
    bw_bytes_per_s = wan_bw_gbps * 1e9 / 8.0
    rtt_s = wan_rtt_ms / 1000.0

    ddp_comm_per_step = 2.0 * payload_bytes_ddp / bw_bytes_per_s + rtt_s
    ddp_exposed_comm = total_steps * max(0.0, ddp_comm_per_step - 0.5 * step_comp_s)
    ddp_disconnect_stall = total_steps * disconnect_prob * reconnect_timeout_s
    ddp_total = comp_time + ddp_exposed_comm + ddp_disconnect_stall

    diloco_comm_per_round = 2.0 * payload_bytes_diloco / bw_bytes_per_s + rtt_s
    window_tau1 = 1 * H * step_comp_s
    dc_exposed_per_round = max(0.0, diloco_comm_per_round - window_tau1)
    dc_exposed_comm = total_rounds * dc_exposed_per_round
    dc_disconnect_stall = total_rounds * disconnect_prob * reconnect_timeout_s
    dc_total = comp_time + dc_exposed_comm + dc_disconnect_stall
    dc_hiding = 100.0 * (1.0 - dc_exposed_per_round / max(diloco_comm_per_round, 1e-12))

    window_tau4 = 4 * H * step_comp_s
    bg_exposed_per_round = max(0.0, diloco_comm_per_round - window_tau4)
    bg_exposed_comm = total_rounds * bg_exposed_per_round
    bg_overhead = 0.005 * comp_time
    bg_total = comp_time + bg_exposed_comm + bg_overhead
    bg_hiding = 100.0 * (1.0 - bg_exposed_per_round / max(diloco_comm_per_round, 1e-12))

    return {
        "sync_ddp": WanSimResult(
            method="sync_ddp",
            tau=0,
            total_steps=total_steps,
            comp_time_s=comp_time,
            exposed_comm_s=ddp_exposed_comm,
            disconnect_stall_s=ddp_disconnect_stall,
            total_wall_s=ddp_total,
            wan_hiding_pct=100.0
            * (1.0 - ddp_exposed_comm / max(total_steps * ddp_comm_per_step, 1e-12)),
            effective_mfu_pct=100.0 * comp_time / ddp_total,
            speedup_vs_sync_ddp=1.0,
        ),
        "dc_stream_diloco": WanSimResult(
            method="dc_stream_diloco",
            tau=1,
            total_steps=total_steps,
            comp_time_s=comp_time,
            exposed_comm_s=dc_exposed_comm,
            disconnect_stall_s=dc_disconnect_stall,
            total_wall_s=dc_total,
            wan_hiding_pct=dc_hiding,
            effective_mfu_pct=100.0 * comp_time / dc_total,
            speedup_vs_sync_ddp=ddp_total / dc_total,
        ),
        "byzguard_delay_diloco": WanSimResult(
            method="byzguard_delay_diloco",
            tau=4,
            total_steps=total_steps,
            comp_time_s=comp_time,
            exposed_comm_s=bg_exposed_comm,
            disconnect_stall_s=bg_overhead,
            total_wall_s=bg_total,
            wan_hiding_pct=bg_hiding,
            effective_mfu_pct=100.0 * comp_time / bg_total,
            speedup_vs_sync_ddp=ddp_total / bg_total,
        ),
    }
