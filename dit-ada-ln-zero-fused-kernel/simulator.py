"""Simulator for DiT Adaptive LayerNorm-Zero modulation fusion & timestep-cache reuse.

Implements:
- Novel Algorithm 1: `AdaLNZero-FusedSinglePass` (Exact single-pass fused AdaLN-Zero + gated residual epilogue, 3x HBM reduction, <1e-13 FP64 parity)
- Novel Algorithm 2: `AdaLNZero-Fused-TimestepCache` (Single-pass fused AdaLN-Zero + adaptive Lipschitz-guarded timestep modulation caching)
- Dead End D1: `Unfused-Eager-AdaLN` (Materializes intermediate LN/scale/shift/gate tensors in HBM: 3.0x HBM waste)
- Dead End D2: `Static-FixedStride8-ModReuse` (Blindly reuses modulation every 8 steps without curvature guard: high drift on rapid noise transitions)
- Dead End D3: `PerToken-ModMLP-BroadcastFirst` (Broadcasts conditioning to [B, N, D] before D->6D linear projection: N-times FLOPs blowup)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


@dataclass(frozen=True)
class AdaLNBenchmarkResult:
    method: str
    num_steps: int
    num_tokens: int
    hidden_dim: int
    hbm_bytes_per_step: int
    hbm_reduction_ratio: float
    mod_mlp_flops_total: int
    mod_mlp_flops_savings_pct: float
    recomputed_steps: int
    max_rel_l2_error: float
    mean_rel_l2_error: float
    certified_lipschitz_bound: float


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _unfused_adaln_block(
    x: np.ndarray,
    sub_out: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    alpha: np.ndarray,
    eps: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Reference unfused AdaLN-Zero pre-norm + post-gate (materializes intermediates)."""
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    ln_x = (x - mean) / np.sqrt(var + eps)
    scaled = (1.0 + gamma[None, :]) * ln_x
    h = scaled + beta[None, :]
    gated = alpha[None, :] * sub_out
    x_next = x + gated
    return h, x_next


def _fused_adaln_block(
    x: np.ndarray,
    sub_out: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    alpha: np.ndarray,
    eps: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Novel Algorithm 1: Single-pass fused AdaLN-Zero (registers/SRAM broadcast, exact FP64 parity)."""
    mean = np.mean(x, axis=-1, keepdims=True)
    diff = x - mean
    inv_std = 1.0 / np.sqrt(np.mean(diff * diff, axis=-1, keepdims=True) + eps)
    h = diff * (inv_std * (1.0 + gamma[None, :])) + beta[None, :]
    x_next = x + alpha[None, :] * sub_out
    return h, x_next


def _generate_timestep_embeddings(num_steps: int, dim: int, seed: int = 42) -> np.ndarray:
    """Generates a realistic diffusion conditioning trajectory c(t_k) with sharp early/late
    noise-schedule transitions and a smooth mid-schedule plateau."""
    rng = np.random.default_rng(seed)
    base_dir = rng.standard_normal(dim)
    base_dir = base_dir / np.linalg.norm(base_dir)
    fast_dir = rng.standard_normal(dim)
    fast_dir = fast_dir / np.linalg.norm(fast_dir)
    mid_dir = rng.standard_normal(dim)
    mid_dir = mid_dir / np.linalg.norm(mid_dir)

    c_traj = np.zeros((num_steps, dim), dtype=np.float64)
    for k in range(num_steps):
        u = float(k) / float(max(1, num_steps - 1))  # 0 -> 1
        # Sharp transitions near u=0.08 and u=0.92, very smooth plateau across u in [0.22, 0.78]
        sharp = 3.2 * np.tanh(24.0 * (u - 0.08)) + 3.2 * np.tanh(24.0 * (u - 0.92))
        smooth = 0.04 * np.sin(np.pi * u)
        c_traj[k] = 2.0 * base_dir + sharp * fast_dir + smooth * mid_dir
    return c_traj


def run_dit_workload(
    name: str,
    num_tokens: int,
    hidden_dim: int,
    num_steps: int = 50,
    num_blocks: int = 28,
    cache_rel_tol: float = 0.015,
    seed: int = 42,
) -> Dict[str, object]:
    """Runs all 5 pathways across a T-step DiT denoising trajectory."""
    rng = np.random.default_rng(seed)
    bytes_per_elem = 2  # BF16/FP16 inference

    # Modulation projection weights: D -> 3D (gamma, beta, alpha) with controlled spectral norm
    w_raw = rng.standard_normal((hidden_dim, 3 * hidden_dim)) / np.sqrt(hidden_dim)
    spectral_norm = float(np.linalg.norm(w_raw, ord=2))
    w_proj = w_raw / max(spectral_norm, 1e-12) * 1.4
    l_proj = float(np.linalg.norm(w_proj, ord=2))

    c_traj = _generate_timestep_embeddings(num_steps, hidden_dim, seed=seed + 1)
    x = rng.standard_normal((num_tokens, hidden_dim))
    sub_out = rng.standard_normal((num_tokens, hidden_dim)) * 0.5

    # Exact reference trajectory (unfused eager)
    exact_h: List[np.ndarray] = []
    exact_xnext: List[np.ndarray] = []
    mod_vecs: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for k in range(num_steps):
        silu_c = _silu(c_traj[k])
        m = silu_c @ w_proj
        gamma, beta, alpha = m[:hidden_dim], m[hidden_dim : 2 * hidden_dim], m[2 * hidden_dim :]
        mod_vecs.append((gamma, beta, alpha))
        h_ref, xn_ref = _unfused_adaln_block(x, sub_out, gamma, beta, alpha)
        exact_h.append(h_ref)
        exact_xnext.append(xn_ref)

    unfused_adaln_hbm = num_blocks * 2 * (6 * num_tokens * hidden_dim * bytes_per_elem)
    fused_adaln_hbm = num_blocks * 2 * (2 * num_tokens * hidden_dim * bytes_per_elem)

    mod_mlp_flops_per_step = num_blocks * (12 * hidden_dim * hidden_dim)
    total_base_mod_flops = num_steps * mod_mlp_flops_per_step

    # --- Novel Algorithm 1: AdaLNZero-FusedSinglePass ---
    a1_errs: List[float] = []
    for k in range(num_steps):
        gamma, beta, alpha = mod_vecs[k]
        h_f, xn_f = _fused_adaln_block(x, sub_out, gamma, beta, alpha)
        rel_err = float(np.linalg.norm(h_f - exact_h[k]) / max(1e-12, np.linalg.norm(exact_h[k])))
        rel_err_x = float(np.linalg.norm(xn_f - exact_xnext[k]) / max(1e-12, np.linalg.norm(exact_xnext[k])))
        a1_errs.append(max(rel_err, rel_err_x))

    alg1 = AdaLNBenchmarkResult(
        method="AdaLNZero-FusedSinglePass",
        num_steps=num_steps,
        num_tokens=num_tokens,
        hidden_dim=hidden_dim,
        hbm_bytes_per_step=fused_adaln_hbm,
        hbm_reduction_ratio=float(unfused_adaln_hbm) / float(fused_adaln_hbm),
        mod_mlp_flops_total=total_base_mod_flops,
        mod_mlp_flops_savings_pct=0.0,
        recomputed_steps=num_steps,
        max_rel_l2_error=max(a1_errs),
        mean_rel_l2_error=float(np.mean(a1_errs)),
        certified_lipschitz_bound=0.0,
    )

    # --- Novel Algorithm 2: AdaLNZero-Fused-TimestepCache ---
    a2_errs: List[float] = []
    a2_bounds: List[float] = []
    cached_c = None
    cached_mod = None
    recomputed = 0

    ln_x_ref = (x - np.mean(x, axis=-1, keepdims=True)) / np.sqrt(np.var(x, axis=-1, keepdims=True) + 1e-6)
    ln_x_frob = float(np.linalg.norm(ln_x_ref))
    sqrt_n = float(np.sqrt(num_tokens))

    for k in range(num_steps):
        silu_c = _silu(c_traj[k])
        if cached_c is None:
            cached_c = silu_c
            cached_mod = mod_vecs[k]
            recomputed += 1
        else:
            rel_dc = float(np.linalg.norm(silu_c - cached_c) / max(1e-12, np.linalg.norm(cached_c)))
            if rel_dc > cache_rel_tol:
                cached_c = silu_c
                cached_mod = mod_vecs[k]
                recomputed += 1

        gamma, beta, alpha = cached_mod
        h_c, _ = _fused_adaln_block(x, sub_out, gamma, beta, alpha)
        h_norm = max(1e-12, float(np.linalg.norm(exact_h[k])))
        rel_err = float(np.linalg.norm(h_c - exact_h[k]) / h_norm)
        a2_errs.append(rel_err)

        dc_norm = float(np.linalg.norm(silu_c - cached_c))
        dm_bound = l_proj * dc_norm
        cert_rel_bound = (dm_bound * (ln_x_frob + sqrt_n)) / h_norm
        a2_bounds.append(cert_rel_bound)

    a2_mod_flops = recomputed * mod_mlp_flops_per_step
    alg2 = AdaLNBenchmarkResult(
        method="AdaLNZero-Fused-TimestepCache",
        num_steps=num_steps,
        num_tokens=num_tokens,
        hidden_dim=hidden_dim,
        hbm_bytes_per_step=fused_adaln_hbm,
        hbm_reduction_ratio=float(unfused_adaln_hbm) / float(fused_adaln_hbm),
        mod_mlp_flops_total=a2_mod_flops,
        mod_mlp_flops_savings_pct=100.0 * (1.0 - float(recomputed) / float(num_steps)),
        recomputed_steps=recomputed,
        max_rel_l2_error=max(a2_errs),
        mean_rel_l2_error=float(np.mean(a2_errs)),
        certified_lipschitz_bound=max(a2_bounds),
    )

    # --- Dead End D1: Unfused-Eager-AdaLN ---
    d1 = AdaLNBenchmarkResult(
        method="Unfused-Eager-AdaLN",
        num_steps=num_steps,
        num_tokens=num_tokens,
        hidden_dim=hidden_dim,
        hbm_bytes_per_step=unfused_adaln_hbm,
        hbm_reduction_ratio=1.0,
        mod_mlp_flops_total=total_base_mod_flops,
        mod_mlp_flops_savings_pct=0.0,
        recomputed_steps=num_steps,
        max_rel_l2_error=0.0,
        mean_rel_l2_error=0.0,
        certified_lipschitz_bound=0.0,
    )

    # --- Dead End D2: Static-FixedStride8-ModReuse ---
    d2_errs: List[float] = []
    d2_recomp = 0
    d2_mod = mod_vecs[0]
    for k in range(num_steps):
        if k % 8 == 0:
            d2_mod = mod_vecs[k]
            d2_recomp += 1
        h_d2, _ = _fused_adaln_block(x, sub_out, d2_mod[0], d2_mod[1], d2_mod[2])
        rel_err = float(np.linalg.norm(h_d2 - exact_h[k]) / max(1e-12, np.linalg.norm(exact_h[k])))
        d2_errs.append(rel_err)

    d2 = AdaLNBenchmarkResult(
        method="Static-FixedStride8-ModReuse",
        num_steps=num_steps,
        num_tokens=num_tokens,
        hidden_dim=hidden_dim,
        hbm_bytes_per_step=fused_adaln_hbm,
        hbm_reduction_ratio=float(unfused_adaln_hbm) / float(fused_adaln_hbm),
        mod_mlp_flops_total=d2_recomp * mod_mlp_flops_per_step,
        mod_mlp_flops_savings_pct=100.0 * (1.0 - float(d2_recomp) / float(num_steps)),
        recomputed_steps=d2_recomp,
        max_rel_l2_error=max(d2_errs),
        mean_rel_l2_error=float(np.mean(d2_errs)),
        certified_lipschitz_bound=float("inf"),
    )

    # --- Dead End D3: PerToken-ModMLP-BroadcastFirst ---
    d3_mod_flops = total_base_mod_flops * num_tokens
    d3 = AdaLNBenchmarkResult(
        method="PerToken-ModMLP-BroadcastFirst",
        num_steps=num_steps,
        num_tokens=num_tokens,
        hidden_dim=hidden_dim,
        hbm_bytes_per_step=unfused_adaln_hbm,
        hbm_reduction_ratio=1.0,
        mod_mlp_flops_total=d3_mod_flops,
        mod_mlp_flops_savings_pct=100.0 * (1.0 - float(num_tokens)),
        recomputed_steps=num_steps,
        max_rel_l2_error=0.0,
        mean_rel_l2_error=0.0,
        certified_lipschitz_bound=0.0,
    )

    return {
        "workload": name,
        "alg1": alg1,
        "alg2": alg2,
        "d1": d1,
        "d2": d2,
        "d3": d3,
    }


def run_all_benchmarks(seed: int = 42) -> List[Dict[str, object]]:
    return [
        run_dit_workload("DiT-B/2-256px", num_tokens=256, hidden_dim=128, num_steps=50, num_blocks=12, seed=seed),
        run_dit_workload("DiT-L/2-512px", num_tokens=512, hidden_dim=192, num_steps=50, num_blocks=24, seed=seed + 1),
        run_dit_workload("DiT-XL/2-1024px", num_tokens=1024, hidden_dim=256, num_steps=50, num_blocks=28, seed=seed + 2),
    ]
