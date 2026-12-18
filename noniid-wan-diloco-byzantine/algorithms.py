"""
algorithms.py — Multi-Region Geo-WAN DiLoCo Algorithms & Byzantine/Non-IID Stress Harness.

Uses genuine DiLoCo inner AdamW optimizer + outer Nesterov / staleness-damped momentum.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from model import ModelConfig, MultiDomainDataset, ResidualLM
from primitives import (
    coord_median,
    coord_trimmed_mean,
    make_wht_signs,
    raw_int4_quantize,
    staleness_damped_trdc,
    weiszfeld_geometric_median,
    wht_int4_quantize_ef,
    wht_rotate,
    wht_unrotate,
)


@dataclass(frozen=True)
class RunConfig:
    algorithm: str = "byzguard_scaffold_diloco"
    n_regions: int = 8
    n_rounds: int = 24
    inner_steps: int = 12          # H inner AdamW steps per outer round
    batch_size: int = 64
    inner_lr: float = 0.025        # Inner AdamW learning rate
    outer_lr: float = 1.00
    outer_momentum: float = 0.70
    tau: int = 2                   # Outer round staleness (0=sync, 1..4=delayed rounds)
    skew: float = 0.75             # Non-IID regional skew in [0, 1]
    disconnect_rate: float = 0.15  # Per-region per-round intermittent disconnect prob
    asymmetric_disconnect: bool = False  # If True, domain-0 regions suffer chronic outages
    n_byzantine: int = 2           # Number of Byzantine regions (3f < n)
    byz_attack: str = "sign_flip_100x"   # "sign_flip_100x" | "alie" | "gaussian_100x"
    f_trim: Optional[int] = None
    block_size: int = 64
    seed: int = 101


@dataclass
class RunResult:
    algorithm: str
    final_global_loss: float
    best_global_loss: float
    worst_domain_loss: float
    domain_spread: float
    mean_gradient_drift: float
    diverged: bool
    comm_reduction_vs_syncddp: float
    loss_trajectory: List[float]
    worst_domain_trajectory: List[float]


def _apply_byzantine_attack(
    honest_vecs: List[np.ndarray],
    attack: str,
    rng: np.random.Generator,
) -> np.ndarray:
    mat = np.stack(honest_vecs, axis=0)
    honest_mean = np.mean(mat, axis=0)
    if attack == "sign_flip_100x":
        return -100.0 * honest_mean
    if attack == "alie":
        honest_std = np.std(mat, axis=0) + 1e-6
        return honest_mean - 3.5 * honest_std
    if attack == "gaussian_100x":
        scale = max(float(np.linalg.norm(honest_mean)) / np.sqrt(honest_mean.size), 1e-3)
        return rng.normal(0.0, 100.0 * scale, size=honest_mean.shape)
    raise ValueError(f"Unknown Byzantine attack: {attack}")


def _run_sync_ddp(
    model: ResidualLM,
    dataset: MultiDomainDataset,
    cfg: RunConfig,
) -> RunResult:
    """Gold-standard synchronous AdamW all-reduce across all regions every inner step."""
    rng = np.random.default_rng(cfg.seed)
    theta = model.init_theta.copy()
    m_adam = np.zeros_like(theta)
    v_adam = np.zeros_like(theta)
    step = 0
    loss_traj: List[float] = []
    worst_traj: List[float] = []

    for _ in range(cfg.n_rounds):
        for _ in range(cfg.inner_steps):
            step += 1
            g_sum = np.zeros_like(theta)
            for m in range(cfg.n_regions):
                x, y = dataset.sample_region_batch(m, cfg.n_regions, cfg.skew, cfg.batch_size, rng)
                _, g = model.loss_and_grad(theta, x, y)
                g_sum += g
            g_avg = g_sum / float(cfg.n_regions)
            m_adam = 0.9 * m_adam + 0.1 * g_avg
            v_adam = 0.99 * v_adam + 0.01 * (g_avg * g_avg)
            m_hat = m_adam / (1.0 - 0.9 ** step)
            v_hat = v_adam / (1.0 - 0.99 ** step)
            theta = theta - cfg.inner_lr * m_hat / (np.sqrt(v_hat) + 1e-8)

        metrics = model.eval_all_domains(theta, dataset)
        loss_traj.append(metrics["global_loss"])
        worst_traj.append(metrics["worst_domain_loss"])

    return RunResult(
        algorithm="sync_ddp",
        final_global_loss=loss_traj[-1],
        best_global_loss=float(min(loss_traj)),
        worst_domain_loss=worst_traj[-1],
        domain_spread=model.eval_all_domains(theta, dataset)["domain_spread"],
        mean_gradient_drift=0.0,
        diverged=bool(not np.isfinite(loss_traj[-1]) or loss_traj[-1] > 10.0),
        comm_reduction_vs_syncddp=1.0,
        loss_trajectory=loss_traj,
        worst_domain_trajectory=worst_traj,
    )


def run_experiment(
    cfg: RunConfig,
    model: Optional[ResidualLM] = None,
    dataset: Optional[MultiDomainDataset] = None,
) -> RunResult:
    mcfg = ModelConfig()
    if model is None:
        model = ResidualLM(mcfg, seed=7)
    if dataset is None:
        dataset = MultiDomainDataset(mcfg, seed=42)

    if cfg.algorithm == "sync_ddp":
        return _run_sync_ddp(model, dataset, cfg)

    rng = np.random.default_rng(cfg.seed)
    N = cfg.n_regions
    d = model.n_params
    H = cfg.inner_steps
    tau = max(0, cfg.tau)

    n_byz = min(cfg.n_byzantine, N)
    honest_ids = list(range(N - n_byz))
    byz_ids = list(range(N - n_byz, N))
    f_trim = cfg.f_trim if cfg.f_trim is not None else n_byz

    is_novel = cfg.algorithm in ("byzguard_scaffold_diloco", "geomed_hadamard_diloco")
    use_scaffold = is_novel
    use_wht_ef = is_novel
    use_sd_trdc = is_novel
    use_cached_disconnect = is_novel
    use_raw_int4 = cfg.algorithm == "unrotated_int4_median"
    use_unclipped_dc = cfg.algorithm == "dc_stream_diloco"

    theta = model.init_theta.copy()
    theta_history: List[np.ndarray] = [theta.copy()]

    outer_vel = np.zeros(d, dtype=np.float64)
    diag_fisher = np.zeros(d, dtype=np.float64)

    # Persistent inner AdamW states per region (standard DiLoCo)
    adam_m = [np.zeros(d, dtype=np.float64) for _ in range(N)]
    adam_v = [np.zeros(d, dtype=np.float64) for _ in range(N)]
    adam_step = [0 for _ in range(N)]

    # SCAFFOLD regional & global control variates (in pseudo-gradient space)
    c_local = [np.zeros(d, dtype=np.float64) for _ in range(N)]
    c_global = np.zeros(d, dtype=np.float64)

    # WHT-INT4-EF state
    signs = make_wht_signs(d, block_size=cfg.block_size, seed=12345)
    ef_bufs = [np.zeros(d, dtype=np.float64) for _ in range(N)]

    # Cached regional updates for disconnect resilience (WHT space)
    cached_rot: List[Optional[np.ndarray]] = [None for _ in range(N)]
    cache_age = [999 for _ in range(N)]

    inflight: Dict[int, List[tuple]] = {}

    loss_traj: List[float] = []
    worst_traj: List[float] = []
    drift_history: List[float] = []
    diverged = False
    quant_ratio = 1.0

    for r in range(cfg.n_rounds):
        # 1. Online/disconnect mask
        online_flags = [True] * N
        if cfg.disconnect_rate > 0.0:
            for m in honest_ids:
                p_drop = cfg.disconnect_rate
                if cfg.asymmetric_disconnect:
                    # Domain-0 regions suffer severe intermittent outages (e.g. 75% drop rate)
                    p_drop = min(0.80, cfg.disconnect_rate * 3.0) if (m % mcfg.n_domains == 0) else 0.0
                if rng.random() < p_drop:
                    online_flags[m] = False
            if sum(online_flags[m] for m in honest_ids) == 0:
                online_flags[honest_ids[0]] = True

        # 2. Online honest regions run H inner AdamW steps
        round_honest_deltas: Dict[int, np.ndarray] = {}
        round_c_updates: Dict[int, np.ndarray] = {}
        round_drifts: List[float] = []

        gamma_cv = 0.55 * min(1.0, r / 2.0) if use_scaffold else 0.0

        for m in honest_ids:
            if not online_flags[m]:
                continue
            theta_local = theta.copy()
            drift_vec = c_local[m] - c_global if use_scaffold else None

            for _ in range(H):
                adam_step[m] += 1
                x, y = dataset.sample_region_batch(m, N, cfg.skew, cfg.batch_size, rng)
                _, g = model.loss_and_grad(theta_local, x, y)
                adam_m[m] = 0.9 * adam_m[m] + 0.1 * g
                adam_v[m] = 0.99 * adam_v[m] + 0.01 * (g * g)
                m_hat = adam_m[m] / (1.0 - 0.9 ** adam_step[m])
                v_hat = adam_v[m] / (1.0 - 0.99 ** adam_step[m])
                step_dir = m_hat / (np.sqrt(v_hat) + 1e-8)

                if use_scaffold and drift_vec is not None and gamma_cv > 0.0:
                    s_norm = float(np.linalg.norm(step_dir))
                    d_norm = float(np.linalg.norm(drift_vec))
                    corr = drift_vec
                    if d_norm > 0.65 * s_norm and d_norm > 1e-12:
                        corr = drift_vec * (0.65 * s_norm / d_norm)
                    step_dir = step_dir - gamma_cv * corr

                theta_local = theta_local - cfg.inner_lr * step_dir

            delta_m = theta - theta_local
            round_honest_deltas[m] = delta_m
            round_drifts.append(float(np.linalg.norm(delta_m)))

            if use_scaffold:
                c_est = delta_m / float(H * cfg.inner_lr)
                round_c_updates[m] = 0.5 * c_local[m] + 0.5 * c_est

        if round_drifts:
            drift_history.append(float(np.mean(round_drifts)))

        # 3. Byzantine payloads
        honest_delta_list = list(round_honest_deltas.values())
        round_all_deltas: Dict[int, np.ndarray] = dict(round_honest_deltas)
        if n_byz > 0 and honest_delta_list:
            for b_id in byz_ids:
                round_all_deltas[b_id] = _apply_byzantine_attack(honest_delta_list, cfg.byz_attack, rng)
                if use_scaffold:
                    round_c_updates[b_id] = round_all_deltas[b_id] / float(H * cfg.inner_lr)

        # 4. Compress & enqueue to arrive at r + tau
        arrive_r = r + tau
        if arrive_r not in inflight:
            inflight[arrive_r] = []

        for m, delta_m in round_all_deltas.items():
            if use_wht_ef:
                if m in honest_ids:
                    rot_q, new_ef, quant_ratio = wht_int4_quantize_ef(
                        delta_m, ef_bufs[m], signs, block_size=cfg.block_size, return_rotated=True
                    )
                    ef_bufs[m] = new_ef
                    payload = rot_q
                else:
                    payload = wht_rotate(delta_m, signs, block_size=cfg.block_size)
            elif use_raw_int4:
                deq, quant_ratio = raw_int4_quantize(delta_m, block_size=cfg.block_size)
                payload = deq
            else:
                quant_ratio = 1.0
                payload = delta_m

            c_upd = round_c_updates.get(m, None)
            inflight[arrive_r].append((m, r, payload, c_upd))

        # 5. Server processes arrived packets for round `r`
        arrived = inflight.pop(r, [])
        if not arrived:
            metrics = model.eval_all_domains(theta, dataset)
            loss_traj.append(metrics["global_loss"])
            worst_traj.append(metrics["worst_domain_loss"])
            theta_history.append(theta.copy())
            continue

        for m in range(N):
            cache_age[m] += 1

        arrived_map = {item[0]: item for item in arrived}
        agg_inputs: List[np.ndarray] = []
        c_inputs: List[np.ndarray] = []

        for m, base_r, payload, c_upd in arrived:
            theta_stale = theta_history[base_r]
            actual_tau = r - base_r

            if use_wht_ef:
                if use_sd_trdc and actual_tau > 0:
                    pg_orig = wht_unrotate(payload, signs, d, block_size=cfg.block_size)
                    pg_dc = staleness_damped_trdc(
                        pg_orig, theta, theta_stale, diag_fisher, actual_tau,
                        lambda_dc=0.25, trust_region_ratio=0.30,
                    )
                    vec_for_agg = wht_rotate(pg_dc, signs, block_size=cfg.block_size)
                else:
                    vec_for_agg = payload

                agg_inputs.append(vec_for_agg)
                cached_rot[m] = vec_for_agg.copy()
                cache_age[m] = 0
                if use_scaffold and c_upd is not None:
                    c_local[m] = c_upd
                    c_inputs.append(c_upd)
            else:
                pg = payload
                if use_unclipped_dc and actual_tau > 0:
                    pg = pg + 1.0 * diag_fisher * (theta - theta_stale)
                agg_inputs.append(pg)

        # Cached-disconnect resilience: retain missing regions' domain signal up to age 6
        if use_cached_disconnect:
            for m in range(N):
                if m not in arrived_map and cached_rot[m] is not None and cache_age[m] <= 6:
                    decay = float(np.exp(-0.20 * cache_age[m]))
                    agg_inputs.append(decay * cached_rot[m])
                    if use_scaffold:
                        c_inputs.append(c_local[m])

        # 6. Aggregate pseudo-gradients
        if cfg.algorithm == "byzguard_scaffold_diloco":
            agg_rot = coord_trimmed_mean(agg_inputs, f_trim=f_trim)
            agg_delta = wht_unrotate(agg_rot, signs, d, block_size=cfg.block_size)
            if use_scaffold and c_inputs:
                c_global = coord_trimmed_mean(c_inputs, f_trim=f_trim)
        elif cfg.algorithm == "geomed_hadamard_diloco":
            agg_rot = weiszfeld_geometric_median(agg_inputs, max_iter=12, eps=1e-6)
            agg_delta = wht_unrotate(agg_rot, signs, d, block_size=cfg.block_size)
            if use_scaffold and c_inputs:
                c_global = weiszfeld_geometric_median(c_inputs, max_iter=10, eps=1e-6)
        elif cfg.algorithm == "unrotated_int4_median":
            agg_delta = coord_median(agg_inputs)
        elif cfg.algorithm == "drop_disconnect_diloco":
            agg_delta = coord_trimmed_mean(agg_inputs, f_trim=f_trim) if f_trim > 0 else np.mean(np.stack(agg_inputs, axis=0), axis=0)
        else:
            agg_delta = np.mean(np.stack(agg_inputs, axis=0), axis=0)

        pg_sq = np.clip(agg_delta * agg_delta, 0.0, 1e4)
        diag_fisher = 0.85 * diag_fisher + 0.15 * pg_sq

        # 7. Outer update
        if use_sd_trdc:
            eff_outer_lr = cfg.outer_lr / float(1 + tau)
            eff_beta = cfg.outer_momentum / float(1 + tau)
            outer_vel = eff_beta * outer_vel + agg_delta
            step_vec = eff_outer_lr * (eff_beta * outer_vel + agg_delta)
        elif cfg.algorithm in ("dc_stream_diloco", "naive_mean_async"):
            # Prior Loop-2 undamped outer Nesterov (beta=0.90)
            beta = 0.90
            outer_vel = beta * outer_vel + agg_delta
            step_vec = cfg.outer_lr * (beta * outer_vel + agg_delta)
        else:
            eff_outer_lr = cfg.outer_lr / float(1 + tau)
            eff_beta = cfg.outer_momentum / float(1 + tau)
            outer_vel = eff_beta * outer_vel + agg_delta
            step_vec = eff_outer_lr * (eff_beta * outer_vel + agg_delta)

        theta = theta - step_vec

        if not np.all(np.isfinite(theta)) or float(np.linalg.norm(theta)) > 1e4:
            diverged = True
            loss_traj.append(50.0)
            worst_traj.append(50.0)
            theta_history.append(theta.copy())
            break

        metrics = model.eval_all_domains(theta, dataset)
        loss_traj.append(metrics["global_loss"])
        worst_traj.append(metrics["worst_domain_loss"])
        theta_history.append(theta.copy())

    while len(loss_traj) < cfg.n_rounds:
        loss_traj.append(loss_traj[-1])
        worst_traj.append(worst_traj[-1])

    final_metrics = (
        {"global_loss": 50.0, "worst_domain_loss": 50.0, "domain_spread": 0.0}
        if diverged
        else model.eval_all_domains(theta, dataset)
    )
    comm_red = float(H) * quant_ratio

    return RunResult(
        algorithm=cfg.algorithm,
        final_global_loss=final_metrics["global_loss"],
        best_global_loss=float(min(loss_traj)),
        worst_domain_loss=final_metrics["worst_domain_loss"],
        domain_spread=final_metrics["domain_spread"],
        mean_gradient_drift=float(np.mean(drift_history)) if drift_history else 0.0,
        diverged=bool(diverged or final_metrics["global_loss"] > 10.0),
        comm_reduction_vs_syncddp=comm_red,
        loss_trajectory=loss_traj,
        worst_domain_trajectory=worst_traj,
    )
