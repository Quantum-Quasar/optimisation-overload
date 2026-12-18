"""Controlled Multi-Modal Flow-Matching / DiT ODE Trajectory Benchmark.

Provides an exact analytic Gaussian-mixture Flow-Matching velocity field augmented
with nonlinear DiT-like AdaLN-modulated residual blocks that exhibit realistic
three-phase trajectory geometry:
  1. Early high-curvature mode bifurcation (t in [0.0, 0.20])
  2. Smooth, low-curvature interior transport (t in [0.20, 0.80])
  3. Late high-frequency detail sharpening (t in [0.80, 1.00])

All metrics (endpoint L2 RMSE, Fréchet Gaussian distance FID-proxy, high-frequency
subspace RMSE, mode-assignment accuracy, and exact trajectory curvature) are
deterministic and directly measurable.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import linalg


@dataclass(frozen=True)
class BenchmarkConfig:
    d_struct: int = 16
    d_hf: int = 16
    n_modes: int = 6
    sigma_struct: float = 0.25
    sigma_hf: float = 0.08
    swirl_strength: float = 1.65
    hf_refine_strength: float = 2.40
    seed: int = 42

    @property
    def dim(self) -> int:
        return self.d_struct + self.d_hf


class MultiModalDiTFlow:
    """Analytic multi-modal Flow-Matching velocity field + DiT residual blocks."""

    def __init__(self, config: BenchmarkConfig | None = None) -> None:
        self.cfg = config or BenchmarkConfig()
        rng = np.random.default_rng(self.cfg.seed)

        D = self.cfg.dim
        ds = self.cfg.d_struct
        dh = self.cfg.d_hf
        K = self.cfg.n_modes

        # Well-separated global structural modes in R^{d_struct}
        raw_struct = rng.normal(0.0, 1.0, size=(K, ds))
        raw_struct /= np.linalg.norm(raw_struct, axis=1, keepdims=True)
        self.mu_struct = raw_struct * 3.2

        # Mode-conditioned high-frequency detail targets in R^{d_hf}
        raw_hf = rng.normal(0.0, 1.0, size=(K, dh))
        raw_hf /= np.linalg.norm(raw_hf, axis=1, keepdims=True)
        self.mu_hf = raw_hf * 2.1

        self.mu = np.concatenate([self.mu_struct, self.mu_hf], axis=1)  # (K, D)
        self.weights = np.ones(K, dtype=np.float64) / K

        # Per-coordinate target variance vector (sigma_struct^2, sigma_hf^2)
        self.sigma_sq = np.concatenate([
            np.full(ds, self.cfg.sigma_struct ** 2, dtype=np.float64),
            np.full(dh, self.cfg.sigma_hf ** 2, dtype=np.float64),
        ])

        # Skew-symmetric matrix for early structural swirl (high early curvature)
        A = rng.normal(0.0, 1.0, size=(ds, ds))
        skew = (A - A.T) / np.sqrt(ds)
        self.W_swirl = skew

        # Nonlinear projection for late high-frequency detail sharpening
        self.W_hf_in = rng.normal(0.0, 1.0 / np.sqrt(D), size=(D, dh))
        self.W_hf_out = rng.normal(0.0, 1.0 / np.sqrt(dh), size=(dh, dh))

        # Timestep embedding frequencies for AdaLN modulation (TeaCache proxy)
        self.t_freqs = np.linspace(1.0, 16.0, D // 2, dtype=np.float64)
        self.W_gamma = rng.normal(0.0, 0.35 / np.sqrt(D), size=(D, D))
        self.W_beta = rng.normal(0.0, 0.35 / np.sqrt(D), size=(D, D))

    def timestep_embedding(self, t: float) -> np.ndarray:
        """Sinusoidal timestep embedding in R^D."""
        angles = t * np.pi * self.t_freqs
        return np.concatenate([np.sin(angles), np.cos(angles)])

    def modulated_input(self, x: np.ndarray, t: float) -> np.ndarray:
        """Lightweight AdaLN-modulated input representation (used by TeaCache).

        Computes LayerNorm(x) * (1 + gamma(t)) + beta(t), capturing both state
        evolution and timestep-conditioning sensitivity at ~2.5% of full DiT cost.
        """
        mean = x.mean(axis=-1, keepdims=True)
        std = x.std(axis=-1, keepdims=True) + 1e-6
        x_norm = (x - mean) / std

        e_t = self.timestep_embedding(t)
        # Early + late curvature sensitivity in AdaLN scale/shift
        early_env = np.exp(-((t / 0.18) ** 2))
        late_env = np.exp(-(((1.0 - t) / 0.16) ** 2))
        time_gain = 1.0 + 1.4 * early_env + 1.6 * late_env

        gamma = (e_t @ self.W_gamma) * time_gain
        beta = (e_t @ self.W_beta) * time_gain
        return x_norm * (1.0 + gamma) + beta

    def analytic_fm_velocity(self, x: np.ndarray, t: float) -> np.ndarray:
        """Exact closed-form Flow-Matching velocity E[x1 - x0 | x_t] for GMM target.

        For x_t = (1-t) x_0 + t x_1 with x_0 ~ N(0, I) and x_1 | c ~ N(mu_c, diag(sigma_sq)):
          alpha(t) = (1-t)^2 + t^2 * sigma_sq
          E[x1 - x0 | x_t, c] = mu_c + ((t * sigma_sq - (1 - t)) / alpha(t)) * (x_t - t * mu_c)
        Exact everywhere on t in [0, 1] with no 1/(1-t) singularity.
        """
        t_c = float(np.clip(t, 0.0, 1.0))
        alpha = (1.0 - t_c) ** 2 + (t_c ** 2) * self.sigma_sq  # (D,)
        inv_alpha = 1.0 / alpha

        # diff: (N, K, D)
        diff = x[:, None, :] - t_c * self.mu[None, :, :]
        # Log-posterior over modes (N, K)
        quad = -0.5 * np.sum((diff ** 2) * inv_alpha[None, None, :], axis=-1)
        log_w = np.log(self.weights)[None, :] + quad
        log_w -= np.max(log_w, axis=-1, keepdims=True)
        post = np.exp(log_w)
        post /= np.sum(post, axis=-1, keepdims=True)  # (N, K)

        coeff = (t_c * self.sigma_sq - (1.0 - t_c)) * inv_alpha  # (D,)
        # Conditional velocity (N, K, D)
        v_cond = self.mu[None, :, :] + diff * coeff[None, None, :]
        return np.einsum("nk,nkd->nd", post, v_cond)

    def dit_residual_block(self, x: np.ndarray, t: float) -> np.ndarray:
        """Nonlinear DiT-like residual block adding early curvature & late HF detail."""
        t_c = float(np.clip(t, 0.0, 1.0))
        ds = self.cfg.d_struct
        dh = self.cfg.d_hf

        res = np.zeros_like(x)

        # 1. Early structural curvature swirl (peaks near t = 0.08)
        early_gate = self.cfg.swirl_strength * np.exp(-(((t_c - 0.08) / 0.14) ** 2))
        if early_gate > 1e-6:
            x_s = x[:, :ds]
            res[:, :ds] += early_gate * np.tanh(x_s @ self.W_swirl)

        # 2. Late high-frequency detail sharpening (peaks near t = 0.92)
        late_gate = self.cfg.hf_refine_strength * np.exp(-(((t_c - 0.92) / 0.11) ** 2))
        if late_gate > 1e-6:
            m = self.modulated_input(x, t_c)
            # High-frequency nonlinear SwiGLU-like residual
            h = np.tanh(m @ self.W_hf_in) * np.sin(2.5 * x[:, ds:])
            res[:, ds:] += late_gate * (h @ self.W_hf_out)

        return res

    def velocity(
        self,
        x: np.ndarray,
        t: float,
        noise_std: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Full DiT velocity field v(x_t, t) = v_analytic(x_t, t) + R_DiT(x_t, t).

        Optional `noise_std` simulates BF16 / numerical feature perturbation (e.g., 2e-3)
        for testing TaylorSeer finite-difference amplification stability.
        """
        v = self.analytic_fm_velocity(x, t) + self.dit_residual_block(x, t)
        if noise_std > 0.0:
            gen = rng if rng is not None else np.random.default_rng(0)
            v = v + gen.normal(0.0, noise_std, size=v.shape)
        return v

    def sample_prior(self, n_samples: int, seed: int = 123) -> np.ndarray:
        """Sample initial noise x_0 ~ N(0, I_D)."""
        rng = np.random.default_rng(seed)
        return rng.normal(0.0, 1.0, size=(n_samples, self.cfg.dim))

    def nearest_mode(self, x: np.ndarray) -> np.ndarray:
        """Assign each sample to its nearest structural mixture mode."""
        ds = self.cfg.d_struct
        dists = np.linalg.norm(
            x[:, None, :ds] - self.mu_struct[None, :, :], axis=-1
        )
        return np.argmin(dists, axis=-1)


def compute_fid_proxy(x_gen: np.ndarray, x_ref: np.ndarray) -> float:
    """Fréchet Gaussian distance (FID proxy) between generated and reference samples."""
    mu1 = np.mean(x_gen, axis=0)
    mu2 = np.mean(x_ref, axis=0)
    sigma1 = np.cov(x_gen, rowvar=False)
    sigma2 = np.cov(x_ref, rowvar=False)

    diff = mu1 - mu2
    eps = 1e-6 * np.eye(sigma1.shape[0])
    covmean = linalg.sqrtm((sigma1 + eps) @ (sigma2 + eps))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = float(diff @ diff + np.trace(sigma1 + sigma2 - 2.0 * covmean))
    return max(0.0, fid)


def evaluate_samples(
    flow: MultiModalDiTFlow,
    x_gen: np.ndarray,
    x_ref: np.ndarray,
) -> dict[str, float]:
    """Compute comprehensive quality metrics against reference endpoints."""
    ds = flow.cfg.d_struct
    diff = x_gen - x_ref
    l2_rmse = float(np.sqrt(np.mean(np.sum(diff ** 2, axis=-1))))
    struct_rmse = float(np.sqrt(np.mean(np.sum(diff[:, :ds] ** 2, axis=-1))))
    hf_rmse = float(np.sqrt(np.mean(np.sum(diff[:, ds:] ** 2, axis=-1))))
    hf_ref_norm = float(np.sqrt(np.mean(np.sum(x_ref[:, ds:] ** 2, axis=-1)))) + 1e-12
    hf_rel_err = hf_rmse / hf_ref_norm

    fid_proxy = compute_fid_proxy(x_gen, x_ref)
    mode_acc = float(np.mean(flow.nearest_mode(x_gen) == flow.nearest_mode(x_ref)))

    return {
        "l2_rmse": l2_rmse,
        "struct_rmse": struct_rmse,
        "hf_rmse": hf_rmse,
        "hf_rel_err": hf_rel_err,
        "fid_proxy": fid_proxy,
        "mode_acc": mode_acc,
    }


def measure_curvature_profile(
    flow: MultiModalDiTFlow,
    x0: np.ndarray,
    steps: int = 50,
) -> dict[str, np.ndarray]:
    """Measure exact trajectory curvature ||dv/dt||_2 across t in [0, 1]."""
    ts = np.linspace(0.0, 1.0, steps + 1)
    dt = 1.0 / steps
    x = x0.copy()
    ds = flow.cfg.d_struct

    vs = []
    for k in range(steps):
        v = flow.velocity(x, ts[k])
        vs.append(v)
        x = x + dt * v

    vs_arr = np.stack(vs, axis=0)  # (steps, N, D)
    dv_dt = (vs_arr[1:] - vs_arr[:-1]) / dt  # (steps-1, N, D)

    total_curv = np.mean(np.linalg.norm(dv_dt, axis=-1), axis=-1)
    struct_curv = np.mean(np.linalg.norm(dv_dt[:, :, :ds], axis=-1), axis=-1)
    hf_curv = np.mean(np.linalg.norm(dv_dt[:, :, ds:], axis=-1), axis=-1)

    return {
        "t_mid": 0.5 * (ts[:-2] + ts[1:-1]),
        "total_curvature": total_curv,
        "struct_curvature": struct_curv,
        "hf_curvature": hf_curv,
    }
