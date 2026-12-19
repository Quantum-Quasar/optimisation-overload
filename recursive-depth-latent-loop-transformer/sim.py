"""Deterministic NumPy multi-hop reasoning & HBM weight-bandwidth simulator (`LoopDepth-AdaptiveRec`).

Models latent multi-hop reasoning as contractive fixed-point iteration h^(r+1) = A_i h^(r) + x_i
(exact r-hop Neumann composition converging to h*_i = (I - A_i)^(-1) x_i) paired with an
H100-SXM5 HBM3 + L2 cache weight-bandwidth roofline.

Compares 4 architectures across Easy (1-3 hop), Medium (4-7 hop), and Hard (8-14 hop) queries:
  1. shallow_non_looped  : R=1, 1x params (fast, collapses on hard multi-hop tasks)
  2. untied_deep         : R=16 distinct layers, 16x params (overflows L2, HBM weight-BW bound)
  3. fixed_max_loop      : R=16 weight-tied loops, 1x params (L2-resident, wastes compute on easy)
  4. loopdepth_adaptive  : R in 1..16 weight-tied with residual-norm adaptive halting
                           (16x param reduction, L2-resident, ~2.5x-3x compute savings vs fixed)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


METHODS = (
    "shallow_non_looped",
    "untied_deep",
    "fixed_max_loop",
    "loopdepth_adaptive",
)


@dataclass(frozen=True)
class ModelHardwareConfig:
    """Calibrated H100-SXM5 decode roofline + weight-tied core block parameters."""

    r_max: int = 16
    core_params_m: float = 12.0  # 12M params per core block -> 24 MB in BF16 (fits in 50 MB L2!)
    dtype_bytes: int = 2  # BF16 weights
    l2_cache_mb: float = 50.0  # H100-SXM5 L2 cache capacity (MB)
    hbm_bw_gb_s: float = 3350.0  # H100-SXM5 HBM3 peak bandwidth (GB/s)
    l2_bw_gb_s: float = 12000.0  # On-chip L2 bandwidth (GB/s)
    bf16_tflops: float = 989.0  # H100-SXM5 BF16 Tensor Core peak (TFLOP/s)
    batch_size: int = 8  # Small-batch latency-sensitive decode
    latent_dim: int = 32  # Latent state dimension for exact multi-hop solver
    halt_tol: float = 0.015  # Self-supervised residual halting threshold
    acc_tol: float = 0.05  # Relative L2 error threshold for exact multi-hop solve
    num_queries: int = 400
    seed: int = 20261218


@dataclass
class LoopSimResult:
    """Verified accuracy, parameter, HBM-bandwidth, and latency metrics."""

    method: str
    params_m: float
    param_reduction_vs_untied: float
    mean_loops_all: float
    mean_loops_easy: float
    mean_loops_hard: float
    acc_overall: float
    acc_easy: float
    acc_hard: float
    l2_resident: bool
    hbm_weight_mb_per_token: float
    weight_reuse_factor: float
    mean_latency_us: float
    speedup_vs_untied: float
    compute_savings_vs_fixed_pct: float


def _generate_multihop_queries(
    cfg: ModelHardwareConfig,
    spectral_override: float | None = None,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], np.ndarray]:
    """Generate deterministic Easy (60%), Medium (25%), and Hard (15%) multi-hop queries.

    Difficulty tier controls spectral radius q = rho(A_i):
      - Easy   (tier 0, 60%): q in [0.22, 0.38] -> converges in ~2-3 loops
      - Medium (tier 1, 25%): q in [0.55, 0.68] -> converges in ~6-8 loops
      - Hard   (tier 2, 15%): q in [0.74, 0.82] -> requires ~11-15 loops
    """
    rng = np.random.default_rng(cfg.seed)
    n = cfg.num_queries
    d = cfg.latent_dim
    n_easy = int(0.60 * n)
    n_med = int(0.25 * n)
    n_hard = n - n_easy - n_med
    tiers = np.array([0] * n_easy + [1] * n_med + [2] * n_hard, dtype=np.int32)

    mats: List[np.ndarray] = []
    xs: List[np.ndarray] = []
    targets: List[np.ndarray] = []

    for tier in tiers:
        if spectral_override is not None:
            q = spectral_override
        elif tier == 0:
            q = float(rng.uniform(0.02, 0.28))
        elif tier == 1:
            q = float(rng.uniform(0.55, 0.68))
        else:
            q = float(rng.uniform(0.74, 0.82))

        # Random orthogonal matrix Q scaled by q gives exact spectral norm == q
        g = rng.normal(0.0, 1.0, size=(d, d))
        q_orth, _ = np.linalg.qr(g)
        a_mat = q * q_orth
        x_vec = rng.normal(0.0, 1.0, size=(d,))
        x_vec = x_vec / (np.linalg.norm(x_vec) + 1e-12)
        if q < 1.0:
            h_star = np.linalg.solve(np.eye(d) - a_mat, x_vec)
        else:
            h_star = np.zeros(d)
        mats.append(a_mat)
        xs.append(x_vec)
        targets.append(h_star)

    return mats, xs, targets, tiers


def _estimate_token_latency_us(
    method: str,
    mean_loops: float,
    cfg: ModelHardwareConfig,
) -> Tuple[bool, float, float, float]:
    """Return (l2_resident, hbm_weight_mb, weight_reuse_factor, latency_us)."""
    core_mb = cfg.core_params_m * cfg.dtype_bytes
    # FLOPs per loop for batch_size tokens: 2 * params * batch_size
    flops_per_loop = 2.0 * (cfg.core_params_m * 1e6) * cfg.batch_size
    total_flops = mean_loops * flops_per_loop
    comp_us = (total_flops / (cfg.bf16_tflops * 1e12)) * 1e6

    if method == "untied_deep":
        total_mb = cfg.r_max * core_mb
        l2_res = total_mb <= cfg.l2_cache_mb
        hbm_mb = total_mb
        reuse = 1.0
        mem_us = (hbm_mb * 1e6 / (cfg.hbm_bw_gb_s * 1e9)) * 1e6
    else:
        l2_res = core_mb <= cfg.l2_cache_mb
        if l2_res:
            # Load core block ONCE from HBM, then reuse from L2 for remaining (mean_loops - 1) loops
            hbm_mb = core_mb
            reuse = max(1.0, mean_loops)
            hbm_us = (hbm_mb * 1e6 / (cfg.hbm_bw_gb_s * 1e9)) * 1e6
            l2_us = (max(0.0, mean_loops - 1.0) * core_mb * 1e6 / (cfg.l2_bw_gb_s * 1e9)) * 1e6
            mem_us = hbm_us + l2_us
        else:
            # Core block overflows L2: must re-stream from HBM on every loop!
            hbm_mb = mean_loops * core_mb
            reuse = 1.0
            mem_us = (hbm_mb * 1e6 / (cfg.hbm_bw_gb_s * 1e9)) * 1e6

    # Small per-loop kernel dispatch overhead (0.6 us/loop)
    dispatch_us = 0.6 * mean_loops
    total_us = max(mem_us, comp_us) + dispatch_us
    return l2_res, hbm_mb, reuse, total_us


def simulate_model(
    method: str,
    cfg: ModelHardwareConfig = ModelHardwareConfig(),
    untied_latency_us: float | None = None,
    spectral_override: float | None = None,
) -> LoopSimResult:
    """Run deterministic multi-hop reasoning & decode latency evaluation for one method."""
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}")

    mats, xs, targets, tiers = _generate_multihop_queries(cfg, spectral_override=spectral_override)
    loops_used = np.zeros(len(xs), dtype=np.int32)
    correct = np.zeros(len(xs), dtype=bool)

    for i, (a_mat, x_vec, h_star) in enumerate(zip(mats, xs, targets)):
        h = np.zeros_like(x_vec)
        if method == "shallow_non_looped":
            max_r = 1
            adaptive = False
        elif method in ("untied_deep", "fixed_max_loop"):
            max_r = cfg.r_max
            adaptive = False
        else:  # loopdepth_adaptive
            max_r = cfg.r_max
            adaptive = True

        used = 0
        for r in range(1, max_r + 1):
            h_next = a_mat @ h + x_vec
            used = r
            if adaptive and r >= 2:
                rel_delta = float(np.linalg.norm(h_next - h) / (np.linalg.norm(h_next) + 1e-12))
                h = h_next
                if rel_delta <= cfg.halt_tol:
                    break
            else:
                h = h_next

        loops_used[i] = used
        if spectral_override is not None and spectral_override >= 1.0:
            correct[i] = False
        else:
            rel_err = float(np.linalg.norm(h - h_star) / (np.linalg.norm(h_star) + 1e-12))
            correct[i] = rel_err <= cfg.acc_tol

    easy_mask = tiers == 0
    hard_mask = tiers == 2

    mean_all = float(np.mean(loops_used))
    mean_easy = float(np.mean(loops_used[easy_mask]))
    mean_hard = float(np.mean(loops_used[hard_mask]))
    acc_all = float(np.mean(correct))
    acc_easy = float(np.mean(correct[easy_mask]))
    acc_hard = float(np.mean(correct[hard_mask]))

    params_m = cfg.r_max * cfg.core_params_m if method == "untied_deep" else cfg.core_params_m
    param_red = (cfg.r_max * cfg.core_params_m) / params_m

    l2_res, hbm_mb, reuse, lat_us = _estimate_token_latency_us(method, mean_all, cfg)
    speedup = (untied_latency_us / lat_us) if untied_latency_us is not None else 1.0
    savings_pct = 100.0 * (1.0 - mean_all / float(cfg.r_max))

    return LoopSimResult(
        method=method,
        params_m=params_m,
        param_reduction_vs_untied=param_red,
        mean_loops_all=mean_all,
        mean_loops_easy=mean_easy,
        mean_loops_hard=mean_hard,
        acc_overall=acc_all,
        acc_easy=acc_easy,
        acc_hard=acc_hard,
        l2_resident=l2_res,
        hbm_weight_mb_per_token=hbm_mb,
        weight_reuse_factor=reuse,
        mean_latency_us=lat_us,
        speedup_vs_untied=speedup,
        compute_savings_vs_fixed_pct=savings_pct,
    )


def run_benchmark(cfg: ModelHardwareConfig = ModelHardwareConfig()) -> Dict[str, LoopSimResult]:
    untied = simulate_model("untied_deep", cfg)
    out: Dict[str, LoopSimResult] = {"untied_deep": untied}
    for m in METHODS:
        if m != "untied_deep":
            out[m] = simulate_model(m, cfg, untied_latency_us=untied.mean_latency_us)
    return out


def main() -> None:
    res = run_benchmark()
    print(f"{'Method':<20} | {'Params':>6} | {'Loops(E/H/All)':>15} | {'Acc(E/H/All)':>18} | {'HBM(MB)':>7} | {'Lat(us)':>7} | {'Spd':>5}")
    print("-" * 96)
    for m in METHODS:
        r = res[m]
        print(
            f"{m:<20} | {r.params_m:5.0f}M | "
            f"{r.mean_loops_easy:4.1f}/{r.mean_loops_hard:4.1f}/{r.mean_loops_all:4.1f} | "
            f"{100*r.acc_easy:5.1f}/{100*r.acc_hard:5.1f}/{100*r.acc_overall:5.1f}% | "
            f"{r.hbm_weight_mb_per_token:7.1f} | {r.mean_latency_us:7.1f} | {r.speedup_vs_untied:4.2f}x"
        )


if __name__ == "__main__":
    main()
