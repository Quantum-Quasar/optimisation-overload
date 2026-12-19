"""Deterministic 50-step DiT denoising ODE simulator for `TeaCache-DiTBound` (Wave 29).

Compares four inference caching policies across low, standard, and high CFG scales
(CFG = 3.0, 7.5, 12.0):
1. `full_50step`      : Exact 50-step DiT reference (1.00x).
2. `fixed_every2`     : Uniform every-2nd-step cache (skips high-curvature boundary steps).
3. `naive_aggressive` : Uncalibrated aggressive threshold without CFG scaling or endpoint pinning.
4. `teacache_ditbound`: Novel `TeaCache-DiTBound` (polynomial-rescaled timestep-embedding delta
                        estimator + CFG-aware cumulative error-budget gating + endpoint pinning).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.linalg import sqrtm

CFG_SCALES: Tuple[float, ...] = (3.0, 7.5, 12.0)
TOTAL_STEPS: int = 50
DIT_STEP_MS: float = 20.0  # H100-SXM5 DiT-XL/2 (512x512 / 1024x1024) per-step latency
EST_STEP_MS: float = 0.08  # Modulated timestep-embedding + poly estimator (0.4% of DiT step)


@dataclass
class DiTModel:
    """Deterministic DiT velocity field with realistic U-shaped ODE curvature."""

    latent_dim: int
    emb_dim: int
    w_base: np.ndarray  # (D, D)
    w_early: np.ndarray  # (D, D)
    w_late: np.ndarray  # (D, D)
    w_cond: np.ndarray  # (D, D)
    emb_freqs: np.ndarray  # (emb_dim // 2,)
    emb_proj: np.ndarray  # (emb_dim, emb_dim)

    def mod_embedding(self, t: float) -> np.ndarray:
        """AdaLN-Zero modulated timestep embedding whose rate of change tracks ODE curvature."""
        # Non-linear warp concentrates embedding gradient near t -> 1 (early) and t -> 0 (late)
        u_warp = 0.25 * t + 0.85 * math.exp(-8.0 * (1.0 - t)) - 0.85 * math.exp(-8.0 * t)
        angles = u_warp * self.emb_freqs
        raw = np.concatenate([np.sin(angles), np.cos(angles)])
        return np.tanh(raw @ self.emb_proj)

    def velocity(self, x_t: np.ndarray, t: float, cond: np.ndarray, is_cond: bool) -> np.ndarray:
        """Compute conditional or unconditional DiT velocity v_theta(x_t, t, c)."""
        # Early structure-formation transient (high curvature near t=1)
        alpha_early = math.exp(-8.0 * (1.0 - t))
        # Late fine-detail transient (high curvature near t=0)
        alpha_late = math.exp(-8.0 * t)
        # Smooth linear flow core in middle steps (t in [0.2, 0.8])
        core = -0.55 * (x_t @ self.w_base)
        early_term = 1.65 * alpha_early * np.tanh(x_t @ self.w_early + 0.5 * cond * float(is_cond))
        late_term = 1.55 * alpha_late * np.tanh(x_t @ self.w_late + 0.6 * cond * float(is_cond))
        cond_drift = (0.45 * (cond @ self.w_cond)) if is_cond else 0.0
        return core + early_term + late_term + cond_drift


def build_dit_model(latent_dim: int = 48, emb_dim: int = 32, seed: int = 42) -> DiTModel:
    """Build deterministic DiT velocity field with well-conditioned orthogonal spectra."""
    rng = np.random.default_rng(seed)
    q1, _ = np.linalg.qr(rng.standard_normal((latent_dim, latent_dim)))
    q2, _ = np.linalg.qr(rng.standard_normal((latent_dim, latent_dim)))
    q3, _ = np.linalg.qr(rng.standard_normal((latent_dim, latent_dim)))
    q4, _ = np.linalg.qr(rng.standard_normal((latent_dim, latent_dim)))
    freqs = np.geomspace(1.0, 12.0, emb_dim // 2)
    emb_proj = rng.standard_normal((emb_dim, emb_dim)) / math.sqrt(emb_dim)
    return DiTModel(
        latent_dim=latent_dim,
        emb_dim=emb_dim,
        w_base=0.6 * np.eye(latent_dim) + 0.25 * q1,
        w_early=q2,
        w_late=q3,
        w_cond=q4,
        emb_freqs=freqs,
        emb_proj=emb_proj,
    )


def fit_poly_delta_estimator(
    model: DiTModel, total_steps: int = TOTAL_STEPS, seed: int = 42
) -> Tuple[np.ndarray, float]:
    """Calibrate degree-3 polynomial P_3(delta_emb) -> relative DiT velocity delta.

    Returns `(poly_coeffs, r2_score)`.
    """
    rng = np.random.default_rng(seed + 100)
    x_deltas: List[float] = []
    y_deltas: List[float] = []
    dt = 1.0 / total_steps

    for _ in range(4):
        x = rng.standard_normal(model.latent_dim)
        cond = rng.standard_normal(model.latent_dim) * 0.8
        prev_emb = None
        prev_v = None
        for k in range(total_steps):
            t = 1.0 - k * dt
            emb = model.mod_embedding(t)
            v_c = model.velocity(x, t, cond, True)
            v_u = model.velocity(x, t, cond, False)
            v_cfg = v_u + 7.5 * (v_c - v_u)
            if prev_emb is not None and prev_v is not None:
                d_emb = float(np.sum(np.abs(emb - prev_emb)) / (np.sum(np.abs(prev_emb)) + 1e-12))
                d_v = float(np.linalg.norm(v_c - prev_v) / (np.linalg.norm(prev_v) + 1e-12))
                x_deltas.append(d_emb)
                y_deltas.append(d_v)
            prev_emb = emb
            prev_v = v_c
            x = x + dt * v_cfg

    xs = np.array(x_deltas, dtype=np.float64)
    ys = np.array(y_deltas, dtype=np.float64)
    coeffs = np.polyfit(xs, ys, deg=3)
    preds = np.polyval(coeffs, xs)
    ss_res = float(np.sum((ys - preds) ** 2))
    ss_tot = float(np.sum((ys - np.mean(ys)) ** 2)) + 1e-12
    r2 = 1.0 - ss_res / ss_tot
    return coeffs, r2


def eval_poly_delta(coeffs: np.ndarray, d_emb: float) -> float:
    """Evaluate calibrated polynomial delta estimator with non-negative floor."""
    return max(0.0, float(np.polyval(coeffs, d_emb)))


def frechet_distance_gaussians(x_ref: np.ndarray, x_gen: np.ndarray) -> float:
    """Exact Fréchet distance (FID proxy) between reference and generated latent distributions."""
    mu1 = np.mean(x_ref, axis=0)
    mu2 = np.mean(x_gen, axis=0)
    cov1 = np.cov(x_ref, rowvar=False) + 1e-5 * np.eye(x_ref.shape[1])
    cov2 = np.cov(x_gen, rowvar=False) + 1e-5 * np.eye(x_gen.shape[1])
    diff = mu1 - mu2
    covmean = sqrtm(cov1 @ cov2)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = float(diff @ diff + np.trace(cov1 + cov2 - 2.0 * covmean))
    return max(0.0, fid)


def denoise_trajectory(
    model: DiTModel,
    x_init: np.ndarray,
    cond: np.ndarray,
    policy: str,
    cfg_scale: float,
    poly_coeffs: np.ndarray,
    total_steps: int = TOTAL_STEPS,
    tau_safe: float = 0.125,
    tau_aggressive: float = 0.45,
) -> Tuple[np.ndarray, int, List[int]]:
    """Run one 50-step DiT denoising trajectory under `policy`.

    Returns `(x_final, executed_steps, executed_step_indices)`.
    """
    dt = 1.0 / total_steps
    x = x_init.copy()
    cached_vc: np.ndarray | None = None
    cached_vu: np.ndarray | None = None
    prev_emb: np.ndarray | None = None
    acc_err = 0.0
    exec_indices: List[int] = []

    # CFG-aware budget scaling: higher CFG amplifies residual velocity error
    cfg_weight = (cfg_scale / 7.5) ** 0.22

    for k in range(total_steps):
        t = 1.0 - k * dt
        emb = model.mod_embedding(t)

        if policy == "full_50step":
            should_compute = True
        elif policy == "fixed_every2":
            # Uniform every-2nd-step cache: compute even steps (25/50)
            should_compute = (k % 2 == 0)
        elif policy == "naive_aggressive":
            # Aggressive threshold without CFG scaling or endpoint pinning
            if k == 0 or prev_emb is None:
                should_compute = True
            else:
                d_emb = float(np.sum(np.abs(emb - prev_emb)) / (np.sum(np.abs(prev_emb)) + 1e-12))
                acc_err += eval_poly_delta(poly_coeffs, d_emb)
                should_compute = acc_err >= tau_aggressive
        elif policy == "teacache_ditbound":
            # Endpoint pinning (first step + last 2 steps) + CFG-aware cumulative error-budget gate
            if k == 0 or k >= total_steps - 2 or prev_emb is None:
                should_compute = True
            else:
                d_emb = float(np.sum(np.abs(emb - prev_emb)) / (np.sum(np.abs(prev_emb)) + 1e-12))
                acc_err += cfg_weight * eval_poly_delta(poly_coeffs, d_emb)
                should_compute = acc_err >= tau_safe
        else:
            raise ValueError(f"Unknown policy: {policy}")

        if should_compute:
            cached_vc = model.velocity(x, t, cond, True)
            cached_vu = model.velocity(x, t, cond, False)
            acc_err = 0.0
            exec_indices.append(k)

        prev_emb = emb
        assert cached_vc is not None and cached_vu is not None
        v_cfg = cached_vu + cfg_scale * (cached_vc - cached_vu)
        x = x + dt * v_cfg

    return x, len(exec_indices), exec_indices


@dataclass
class PolicyEvalResult:
    policy: str
    cfg_scale: float
    total_steps: int
    mean_exec_steps: float
    mean_skip_steps: float
    e2e_latency_ms: float
    e2e_speedup: float
    rel_l2_error: float
    psnr_db: float
    fid_proxy: float
    early_exec_ratio: float  # Fraction of early boundary steps [0..7] computed
    late_exec_ratio: float  # Fraction of late boundary steps [42..49] computed


def run_cfg_sweep(
    cfg_scales: Tuple[float, ...] = CFG_SCALES,
    num_samples: int = 32,
    total_steps: int = TOTAL_STEPS,
    seed: int = 42,
) -> Tuple[Dict[float, Dict[str, PolicyEvalResult]], float]:
    """Run deterministic evaluation across CFG scales and all 4 caching policies."""
    model = build_dit_model(seed=seed)
    poly_coeffs, poly_r2 = fit_poly_delta_estimator(model, total_steps=total_steps, seed=seed)

    rng = np.random.default_rng(seed + 777)
    x_inits = rng.standard_normal((num_samples, model.latent_dim))
    conds = rng.standard_normal((num_samples, model.latent_dim)) * 0.8

    policies = ("full_50step", "fixed_every2", "naive_aggressive", "teacache_ditbound")
    full_lat_ms = total_steps * DIT_STEP_MS

    results: Dict[float, Dict[str, PolicyEvalResult]] = {}
    for cfg in cfg_scales:
        # Compute exact 50-step reference first
        ref_finals = np.zeros_like(x_inits)
        for i in range(num_samples):
            xf, _, _ = denoise_trajectory(
                model, x_inits[i], conds[i], "full_50step", cfg, poly_coeffs, total_steps
            )
            ref_finals[i] = xf

        results[cfg] = {}
        for pol in policies:
            finals = np.zeros_like(x_inits)
            exec_counts: List[int] = []
            early_ratios: List[float] = []
            late_ratios: List[float] = []

            for i in range(num_samples):
                xf, n_exec, idxs = denoise_trajectory(
                    model, x_inits[i], conds[i], pol, cfg, poly_coeffs, total_steps
                )
                finals[i] = xf
                exec_counts.append(n_exec)
                idx_set = set(idxs)
                early_ratios.append(len(idx_set & set(range(0, 8))) / 8.0)
                late_ratios.append(len(idx_set & set(range(total_steps - 8, total_steps))) / 8.0)

            mean_exec = float(np.mean(exec_counts))
            mean_skip = total_steps - mean_exec
            est_overhead = 0.0 if pol in ("full_50step", "fixed_every2") else total_steps * EST_STEP_MS
            lat_ms = mean_exec * DIT_STEP_MS + est_overhead
            speedup = full_lat_ms / lat_ms

            if pol == "full_50step":
                rel_l2 = 0.0
                psnr = float("inf")
                fid = 0.0
            else:
                ref_norms = np.linalg.norm(ref_finals, axis=1) + 1e-12
                err_norms = np.linalg.norm(finals - ref_finals, axis=1)
                rel_l2 = float(np.mean(err_norms / ref_norms))
                mse = float(np.mean((finals - ref_finals) ** 2))
                sig_power = float(np.mean(ref_finals**2)) + 1e-12
                psnr = 10.0 * math.log10(sig_power / max(mse, 1e-15))
                fid = frechet_distance_gaussians(ref_finals, finals)

            results[cfg][pol] = PolicyEvalResult(
                policy=pol,
                cfg_scale=cfg,
                total_steps=total_steps,
                mean_exec_steps=mean_exec,
                mean_skip_steps=mean_skip,
                e2e_latency_ms=lat_ms,
                e2e_speedup=speedup,
                rel_l2_error=rel_l2,
                psnr_db=psnr,
                fid_proxy=fid,
                early_exec_ratio=float(np.mean(early_ratios)),
                late_exec_ratio=float(np.mean(late_ratios)),
            )

    return results, poly_r2


def run_threshold_sweep(
    taus: Tuple[float, ...] = (0.06, 0.10, 0.125, 0.145, 0.25, 0.35, 0.45),
    cfg_scale: float = 7.5,
    num_samples: int = 32,
    total_steps: int = TOTAL_STEPS,
    seed: int = 42,
) -> Dict[float, PolicyEvalResult]:
    """Sweep cumulative threshold `tau` at CFG=7.5 to pinpoint iso-step dominance and collapse cliff."""
    model = build_dit_model(seed=seed)
    poly_coeffs, _ = fit_poly_delta_estimator(model, total_steps=total_steps, seed=seed)
    rng = np.random.default_rng(seed + 777)
    x_inits = rng.standard_normal((num_samples, model.latent_dim))
    conds = rng.standard_normal((num_samples, model.latent_dim)) * 0.8

    ref_finals = np.zeros_like(x_inits)
    for i in range(num_samples):
        xf, _, _ = denoise_trajectory(
            model, x_inits[i], conds[i], "full_50step", cfg_scale, poly_coeffs, total_steps
        )
        ref_finals[i] = xf

    full_lat_ms = total_steps * DIT_STEP_MS
    out: Dict[float, PolicyEvalResult] = {}
    for tau in taus:
        finals = np.zeros_like(x_inits)
        exec_counts: List[int] = []
        early_ratios: List[float] = []
        late_ratios: List[float] = []
        for i in range(num_samples):
            xf, n_exec, idxs = denoise_trajectory(
                model,
                x_inits[i],
                conds[i],
                "teacache_ditbound",
                cfg_scale,
                poly_coeffs,
                total_steps,
                tau_safe=tau,
            )
            finals[i] = xf
            exec_counts.append(n_exec)
            idx_set = set(idxs)
            early_ratios.append(len(idx_set & set(range(0, 8))) / 8.0)
            late_ratios.append(len(idx_set & set(range(total_steps - 8, total_steps))) / 8.0)

        mean_exec = float(np.mean(exec_counts))
        lat_ms = mean_exec * DIT_STEP_MS + total_steps * EST_STEP_MS
        ref_norms = np.linalg.norm(ref_finals, axis=1) + 1e-12
        rel_l2 = float(np.mean(np.linalg.norm(finals - ref_finals, axis=1) / ref_norms))
        mse = float(np.mean((finals - ref_finals) ** 2))
        sig_power = float(np.mean(ref_finals**2)) + 1e-12
        psnr = 10.0 * math.log10(sig_power / max(mse, 1e-15))
        fid = frechet_distance_gaussians(ref_finals, finals)
        out[tau] = PolicyEvalResult(
            policy=f"tau_{tau:.3f}",
            cfg_scale=cfg_scale,
            total_steps=total_steps,
            mean_exec_steps=mean_exec,
            mean_skip_steps=total_steps - mean_exec,
            e2e_latency_ms=lat_ms,
            e2e_speedup=full_lat_ms / lat_ms,
            rel_l2_error=rel_l2,
            psnr_db=psnr,
            fid_proxy=fid,
            early_exec_ratio=float(np.mean(early_ratios)),
            late_exec_ratio=float(np.mean(late_ratios)),
        )
    return out
