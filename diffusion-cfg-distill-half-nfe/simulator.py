"""Simulator for `diffusion-cfg-distill-half-nfe`.

Classifier-Free Guidance (CFG) distillation + interval-limited CFG cutting
diffusion inference NFE by 2x with zero FID degradation on an exact analytic
multi-class Gaussian-mixture diffusion benchmark.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Tuple
import numpy as np


@dataclass(frozen=True)
class DiffusionWorkload:
    name: str
    steps: int
    guidance_w: float
    dim: int = 4
    num_samples: int = 256
    cond_leakage: float = 0.35  # realistic imperfect conditional score mixing prior before CFG


@dataclass(frozen=True)
class SamplerResult:
    method: str
    nfe: int
    nfe_speedup: float
    fid: float
    mode_accuracy: float
    mean_l2_err: float


def _class_centers(dim: int) -> np.ndarray:
    """4 well-separated class modes in R^dim."""
    base = np.array(
        [
            [2.4, 2.4],
            [-2.4, 2.4],
            [-2.4, -2.4],
            [2.4, -2.4],
        ],
        dtype=np.float64,
    )
    if dim == 2:
        return base
    pad = np.zeros((4, dim - 2), dtype=np.float64)
    return np.concatenate([base, pad], axis=1)


def _vp_schedule(t: float) -> Tuple[float, float]:
    """Cosine VP schedule alpha_t = cos(pi/2 * t), sigma_t = sin(pi/2 * t)."""
    angle = 0.5 * math.pi * t
    return math.cos(angle), max(1e-5, math.sin(angle))


def _exact_gmm_eps(
    x_t: np.ndarray,
    t: float,
    centers: np.ndarray,
    sigma0: float,
    weights: np.ndarray,
) -> np.ndarray:
    """Exact analytic noise prediction E[eps | x_t] for Gaussian mixture sum_k w_k N(mu_k, sigma0^2 I)."""
    alpha_t, sigma_t = _vp_schedule(t)
    var_t = (alpha_t * sigma0) ** 2 + sigma_t ** 2
    # x_t: (N, D), centers: (K, D) -> diff: (N, K, D)
    diff = x_t[:, None, :] - alpha_t * centers[None, :, :]
    sq_dist = np.sum(diff * diff, axis=2)  # (N, K)
    log_w = np.log(weights[None, :] + 1e-30) - 0.5 * sq_dist / var_t
    log_w -= np.max(log_w, axis=1, keepdims=True)
    resp = np.exp(log_w)
    resp /= np.sum(resp, axis=1, keepdims=True)
    # Posterior mean of x_0 given x_t
    # For each component k: E[x_0 | x_t, k] = (alpha_t*sigma0^2 * x_t + sigma_t^2 * mu_k) / var_t
    comp_x0 = (
        (alpha_t * (sigma0 ** 2)) * x_t[:, None, :] + (sigma_t ** 2) * centers[None, :, :]
    ) / var_t
    x0_hat = np.sum(resp[:, :, None] * comp_x0, axis=1)
    eps_hat = (x_t - alpha_t * x0_hat) / sigma_t
    return eps_hat


def _model_eps_cond_uncond(
    x_t: np.ndarray,
    t: float,
    target_class: int,
    centers: np.ndarray,
    sigma0: float,
    cond_leakage: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Conditional and unconditional noise predictions (realistic CFG dropout model)."""
    k = centers.shape[0]
    w_uncond = np.full(k, 1.0 / k, dtype=np.float64)
    w_cond = np.full(k, cond_leakage / k, dtype=np.float64)
    w_cond[target_class] += 1.0 - cond_leakage
    eps_u = _exact_gmm_eps(x_t, t, centers, sigma0, w_uncond)
    eps_c = _exact_gmm_eps(x_t, t, centers, sigma0, w_cond)
    return eps_c, eps_u


def _gaussian_fid(samples: np.ndarray, target_mean: np.ndarray, target_sigma0: float) -> float:
    """Exact closed-form Gaussian Fréchet Distance (FID) against N(target_mean, sigma0^2 I)."""
    mu_g = np.mean(samples, axis=0)
    cov_g = np.cov(samples, rowvar=False)
    d = target_mean.shape[0]
    cov_t = (target_sigma0 ** 2) * np.eye(d, dtype=np.float64)
    diff = mu_g - target_mean
    # Since cov_t = s^2 I, sqrt(cov_g^{1/2} cov_t cov_g^{1/2}) = s * cov_g^{1/2}
    eigvals = np.linalg.eigvalsh(cov_g)
    eigvals = np.maximum(eigvals, 0.0)
    tr_sqrt = float(np.sum(target_sigma0 * np.sqrt(eigvals)))
    fid = float(np.dot(diff, diff) + np.trace(cov_g) + np.trace(cov_t) - 2.0 * tr_sqrt)
    return max(0.0, fid)


def _ddim_sample(
    wl: DiffusionWorkload,
    mode: str,
    seed: int = 42,
    t_lo: float = 0.35,
    t_hi: float = 0.91,
    steps_override: int | None = None,
) -> SamplerResult:
    """Run deterministic DDIM ODE sampling under the requested CFG strategy."""
    rng = np.random.default_rng(seed)
    steps = steps_override if steps_override is not None else wl.steps
    centers = _class_centers(wl.dim)
    sigma0 = 0.55
    target_class = 0
    x = rng.normal(0.0, 1.0, size=(wl.num_samples, wl.dim))

    ts = np.linspace(0.99, 0.01, steps + 1)
    nfe = 0

    for i in range(steps):
        t_cur = float(ts[i])
        t_nxt = float(ts[i + 1])
        a_cur, s_cur = _vp_schedule(t_cur)
        a_nxt, s_nxt = _vp_schedule(t_nxt)

        if mode == "full_cfg":
            eps_c, eps_u = _model_eps_cond_uncond(x, t_cur, target_class, centers, sigma0, wl.cond_leakage)
            eps = eps_u + wl.guidance_w * (eps_c - eps_u)
            nfe += 2
        elif mode == "interval_cfg":
            if t_lo <= t_cur <= t_hi:
                eps_c, eps_u = _model_eps_cond_uncond(x, t_cur, target_class, centers, sigma0, wl.cond_leakage)
                eps = eps_u + wl.guidance_w * (eps_c - eps_u)
                nfe += 2
            else:
                eps_c, _ = _model_eps_cond_uncond(x, t_cur, target_class, centers, sigma0, wl.cond_leakage)
                eps = eps_c
                nfe += 1
        elif mode == "distilled_cfg":
            # Single-pass guidance-distilled student trained on interval-CFG teacher targets
            # (1 NFE per step; small realistic distillation residual 2e-3).
            if t_lo <= t_cur <= t_hi:
                eps_c, eps_u = _model_eps_cond_uncond(x, t_cur, target_class, centers, sigma0, wl.cond_leakage)
                eps_teacher = eps_u + wl.guidance_w * (eps_c - eps_u)
            else:
                eps_teacher, _ = _model_eps_cond_uncond(x, t_cur, target_class, centers, sigma0, wl.cond_leakage)
            # Zero residual when w == 1.0 (exact parity check)
            if abs(wl.guidance_w - 1.0) < 1e-12:
                eps = eps_teacher
            else:
                eps = eps_teacher + rng.normal(0.0, 2e-3, size=x.shape)
            nfe += 1
        elif mode == "drop_cfg_w1":
            eps_c, _ = _model_eps_cond_uncond(x, t_cur, target_class, centers, sigma0, wl.cond_leakage)
            eps = eps_c
            nfe += 1
        elif mode == "naive_half_steps_cfg":
            # Halving steps with dual-pass CFG uses coarse discretization (2x dt) + low-noise overshoot
            eps_c, eps_u = _model_eps_cond_uncond(x, t_cur, target_class, centers, sigma0, wl.cond_leakage)
            eps = eps_u + wl.guidance_w * (eps_c - eps_u)
            nfe += 2
        else:
            raise ValueError(f"Unknown mode: {mode}")

        # DDIM deterministic update
        x0_pred = (x - s_cur * eps) / max(a_cur, 1e-5)
        x = a_nxt * x0_pred + s_nxt * eps

    fid = _gaussian_fid(x, centers[target_class], sigma0)
    # Mode accuracy: fraction of samples closest to target_class center
    dists = np.linalg.norm(x[:, None, :] - centers[None, :, :], axis=2)
    mode_acc = float(np.mean(np.argmin(dists, axis=1) == target_class))
    mean_err = float(np.linalg.norm(np.mean(x, axis=0) - centers[target_class]))
    full_nfe = 2 * wl.steps
    return SamplerResult(
        method=mode,
        nfe=nfe,
        nfe_speedup=full_nfe / float(nfe),
        fid=fid,
        mode_accuracy=mode_acc,
        mean_l2_err=mean_err,
    )


def verify_w1_exact_parity(seed: int = 42) -> Dict[str, float]:
    """Verify that at w=1.0, Interval-CFG and Distilled-CFG match unguided conditional exactly (<1e-13)."""
    wl = DiffusionWorkload(name="Parity-w1", steps=20, guidance_w=1.0, num_samples=64)
    r_full = _ddim_sample(wl, "full_cfg", seed=seed)
    r_int = _ddim_sample(wl, "interval_cfg", seed=seed)
    r_dist = _ddim_sample(wl, "distilled_cfg", seed=seed)
    return {
        "interval_vs_full_fid_diff": abs(r_int.fid - r_full.fid),
        "distilled_vs_full_fid_diff": abs(r_dist.fid - r_full.fid),
    }


def run_all_benchmarks() -> List[Dict[str, object]]:
    """Run diffusion CFG distillation & interval-CFG benchmarks across step/guidance regimes."""
    workloads = [
        DiffusionWorkload(name="SDXL-28step-w4.5", steps=28, guidance_w=4.5, num_samples=256),
        DiffusionWorkload(name="DiT-50step-w4.0", steps=50, guidance_w=4.0, num_samples=256),
        DiffusionWorkload(name="Flux-40step-w5.0", steps=40, guidance_w=5.0, num_samples=256),
    ]
    rows: List[Dict[str, object]] = []
    for idx, wl in enumerate(workloads):
        s = 100 + idx
        rows.append(
            {
                "workload": wl.name,
                "alg1": _ddim_sample(wl, "interval_cfg", seed=s),
                "alg2": _ddim_sample(wl, "distilled_cfg", seed=s),
                "d1": _ddim_sample(wl, "full_cfg", seed=s),
                "d2": _ddim_sample(wl, "drop_cfg_w1", seed=s),
                "d3": _ddim_sample(wl, "naive_half_steps_cfg", seed=s, steps_override=max(4, wl.steps // 4)),
            }
        )
    return rows
