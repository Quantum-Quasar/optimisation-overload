"""Simulator for FP4 E2M1 stochastic rounding variance bounds in backward gradient accumulation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np

# Exact OCP MXFP4 / Blackwell FP4 E2M1 positive grid
FP4_E2M1_POS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
FP4_E2M1_MAX = 6.0


@dataclass(frozen=True)
class Fp4GradResult:
    method: str
    accum_sqnr_db: float
    accum_mse: float
    small_grad_rel_bias: float
    emp_var_per_elem: float
    theo_var_bound: float


def _fp4_e2m1_rtn_norm(x_norm: np.ndarray) -> np.ndarray:
    """Deterministic Round-to-Nearest on normalized FP4 E2M1 grid in [-6, 6]."""
    signs = np.sign(x_norm)
    ax = np.clip(np.abs(x_norm), 0.0, FP4_E2M1_MAX)
    midpoints = 0.5 * (FP4_E2M1_POS[:-1] + FP4_E2M1_POS[1:])
    idx = np.searchsorted(midpoints, ax)
    return signs * FP4_E2M1_POS[idx]


def _fp4_e2m1_sr_norm(x_norm: np.ndarray, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact FP4 E2M1 Stochastic Rounding using uniform dither `u in [0, 1)`.
    Returns (quantized_norm_values, local_bin_widths_delta).
    """
    signs = np.sign(x_norm)
    ax = np.clip(np.abs(x_norm), 0.0, FP4_E2M1_MAX)
    # Find lower grid index k such that grid[k] <= ax <= grid[k+1]
    idx = np.searchsorted(FP4_E2M1_POS, ax, side="right") - 1
    idx = np.clip(idx, 0, FP4_E2M1_POS.size - 2)
    q0 = FP4_E2M1_POS[idx]
    q1 = FP4_E2M1_POS[idx + 1]
    delta = q1 - q0
    prob_up = (ax - q0) / delta
    rounded_abs = np.where(u < prob_up, q1, q0)
    return signs * rounded_abs, delta


def _eval_grad_accum(
    g_true_mean: np.ndarray,
    g_hat_mean: np.ndarray,
    small_mask: np.ndarray,
    theo_var_bound: float,
    method: str,
) -> Fp4GradResult:
    diff = g_true_mean - g_hat_mean
    mse = float(np.mean(diff * diff))
    sig = float(np.mean(g_true_mean * g_true_mean))
    sqnr = 10.0 * np.log10(max(sig, 1e-30) / max(mse, 1e-30))

    small_ref = g_true_mean[small_mask]
    small_hat = g_hat_mean[small_mask]
    small_rel_bias = float(
        np.linalg.norm(small_ref - small_hat) / max(np.linalg.norm(small_ref), 1e-30)
    )
    return Fp4GradResult(method, sqnr, mse, small_rel_bias, mse, theo_var_bound)


def run_alg1_block_sr_accum(
    micro_grads: np.ndarray, small_mask: np.ndarray, block_size: int = 32, seed: int = 1001
) -> Fp4GradResult:
    """
    Novel Algorithm 1: Microscaled (B=32) FP4 E2M1 i.i.d. Stochastic Rounding with FP32 Accumulation.
    Unbiased (E[SR(g)] = g) with local variance <= Delta_k^2 / (4 T).
    """
    rng = np.random.default_rng(seed)
    t_steps, n_elem = micro_grads.shape
    assert n_elem % block_size == 0
    accum = np.zeros(n_elem, dtype=np.float64)
    theo_var_sum = 0.0

    for t in range(t_steps):
        blocks = micro_grads[t].reshape(-1, block_size)
        amax = np.max(np.abs(blocks), axis=1, keepdims=True)
        scale = np.where(amax > 1e-12, amax / FP4_E2M1_MAX, 1.0)
        x_norm = blocks / scale
        u = rng.random(size=blocks.shape)
        q_norm, delta_norm = _fp4_e2m1_sr_norm(x_norm, u)
        q_val = (q_norm * scale).reshape(-1)
        accum += q_val
        delta_real = delta_norm * scale
        theo_var_sum += float(np.mean((delta_real ** 2) / 4.0))

    g_hat_mean = accum / float(t_steps)
    g_true_mean = np.mean(micro_grads, axis=0)
    # Theoretical variance bound of the T-step average: (1/T^2) * sum_t E[Delta^2/4]
    theo_bound = theo_var_sum / float(t_steps * t_steps)
    return _eval_grad_accum(g_true_mean, g_hat_mean, small_mask, theo_bound, "FP4-E2M1-BlockSR-Accum")


def run_alg2_stratified_sr_vr(
    micro_grads: np.ndarray, small_mask: np.ndarray, block_size: int = 32, seed: int = 2002
) -> Fp4GradResult:
    """
    Novel Algorithm 2: Microscaled (B=32) FP4 E2M1 Stratified Permuted-Dither Stochastic Rounding.
    Assigns each coordinate a randomly shifted stratified grid u_{t,i} = ((t + shift_i) % T + xi_{t,i}) / T.
    Marginally every u_{t,i} ~ Uniform(0, 1) -> exact unbiasedness E[SR(g)] = g, while full-interval
    stratification across T micro-batches slashes rounding accumulation variance from O(1/T) toward O(1/T^2).
    """
    rng = np.random.default_rng(seed)
    t_steps, n_elem = micro_grads.shape
    assert n_elem % block_size == 0
    accum = np.zeros(n_elem, dtype=np.float64)
    theo_var_sum = 0.0
    shifts = rng.integers(0, t_steps, size=(n_elem // block_size, block_size))

    for t in range(t_steps):
        blocks = micro_grads[t].reshape(-1, block_size)
        amax = np.max(np.abs(blocks), axis=1, keepdims=True)
        scale = np.where(amax > 1e-12, amax / FP4_E2M1_MAX, 1.0)
        x_norm = blocks / scale
        strata = (t + shifts) % t_steps
        u = (strata + rng.random(size=blocks.shape)) / float(t_steps)
        q_norm, delta_norm = _fp4_e2m1_sr_norm(x_norm, u)
        accum += (q_norm * scale).reshape(-1)
        delta_real = delta_norm * scale
        theo_var_sum += float(np.mean((delta_real ** 2) / 4.0))

    g_hat_mean = accum / float(t_steps)
    g_true_mean = np.mean(micro_grads, axis=0)
    theo_bound = theo_var_sum / float(t_steps * t_steps)
    return _eval_grad_accum(
        g_true_mean, g_hat_mean, small_mask, theo_bound, "FP4-E2M1-StratifiedSR-VR"
    )


def run_d1_block_rtn_deterministic(
    micro_grads: np.ndarray, small_mask: np.ndarray, block_size: int = 32
) -> Fp4GradResult:
    """Dead End D1: Deterministic FP4 E2M1 RTN — stagnates permanently on small gradients below 0.25*scale."""
    t_steps, n_elem = micro_grads.shape
    accum = np.zeros(n_elem, dtype=np.float64)
    for t in range(t_steps):
        blocks = micro_grads[t].reshape(-1, block_size)
        amax = np.max(np.abs(blocks), axis=1, keepdims=True)
        scale = np.where(amax > 1e-12, amax / FP4_E2M1_MAX, 1.0)
        q_norm = _fp4_e2m1_rtn_norm(blocks / scale)
        accum += (q_norm * scale).reshape(-1)
    g_hat_mean = accum / float(t_steps)
    g_true_mean = np.mean(micro_grads, axis=0)
    return _eval_grad_accum(
        g_true_mean, g_hat_mean, small_mask, 0.0, "FP4-E2M1-RTN-Deterministic"
    )


def run_d2_pertensor_sr_noblock(
    micro_grads: np.ndarray, small_mask: np.ndarray, seed: int = 3003
) -> Fp4GradResult:
    """Dead End D2: Global per-tensor FP4 E2M1 SR without microscaling blocks (outlier quadratic variance blowup)."""
    rng = np.random.default_rng(seed)
    t_steps, n_elem = micro_grads.shape
    accum = np.zeros(n_elem, dtype=np.float64)
    theo_var_sum = 0.0
    for t in range(t_steps):
        g = micro_grads[t]
        amax = float(np.max(np.abs(g)))
        scale = amax / FP4_E2M1_MAX if amax > 1e-12 else 1.0
        u = rng.random(size=g.shape)
        q_norm, delta_norm = _fp4_e2m1_sr_norm(g / scale, u)
        accum += q_norm * scale
        delta_real = delta_norm * scale
        theo_var_sum += float(np.mean((delta_real ** 2) / 4.0))
    g_hat_mean = accum / float(t_steps)
    g_true_mean = np.mean(micro_grads, axis=0)
    theo_bound = theo_var_sum / float(t_steps * t_steps)
    return _eval_grad_accum(
        g_true_mean, g_hat_mean, small_mask, theo_bound, "FP4-E2M1-PerTensor-SR-NoBlock"
    )


def run_d3_naive_clip99_rtn(
    micro_grads: np.ndarray, small_mask: np.ndarray, block_size: int = 32
) -> Fp4GradResult:
    """Dead End D3: 99th-percentile clipped deterministic RTN (clips large gradients + stagnates small ones)."""
    t_steps, n_elem = micro_grads.shape
    accum = np.zeros(n_elem, dtype=np.float64)
    for t in range(t_steps):
        g = micro_grads[t]
        clip_lim = float(np.percentile(np.abs(g), 99.0))
        g_clip = np.clip(g, -clip_lim, clip_lim)
        blocks = g_clip.reshape(-1, block_size)
        amax = np.max(np.abs(blocks), axis=1, keepdims=True)
        scale = np.where(amax > 1e-12, amax / FP4_E2M1_MAX, 1.0)
        q_norm = _fp4_e2m1_rtn_norm(blocks / scale)
        accum += (q_norm * scale).reshape(-1)
    g_hat_mean = accum / float(t_steps)
    g_true_mean = np.mean(micro_grads, axis=0)
    return _eval_grad_accum(g_true_mean, g_hat_mean, small_mask, 0.0, "FP4-E2M1-NaiveClip99-RTN")


def generate_grad_accum_workload(name: str, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate T=64 micro-batch gradients (64, 4096) with:
      - Small-signal gradients embedded inside blocks that also contain a larger coordinate
        (triggering FP4 E2M1 RTN dead-zone stagnation below 0.25*scale).
      - Sparse outlier blocks (15x-25x larger) that trigger per-tensor SR quadratic variance blowup.
    """
    rng = np.random.default_rng(seed)
    t_steps, n_elem, block_size = 64, 4096, 32
    n_blocks = n_elem // block_size

    if name == "bwd_mlp_small_signal_t64":
        outlier_mult, noise_std = 18.0, 0.008
    elif name == "bwd_layernorm_spike_t64":
        outlier_mult, noise_std = 24.0, 0.010
    elif name == "bwd_moe_router_sparse_t64":
        outlier_mult, noise_std = 20.0, 0.006
    else:
        raise ValueError(f"Unknown workload: {name}")

    # True underlying gradient vector mu
    mu_blocks = rng.uniform(-0.08, 0.08, size=(n_blocks, block_size))
    small_mask_blocks = np.ones((n_blocks, block_size), dtype=bool)
    # 1 anchor coordinate per block is ~2.8 -> scale ~ 2.8/6 = 0.467 -> RTN dead-zone < 0.117
    mu_blocks[:, 0] = rng.choice([-1.0, 1.0], size=n_blocks) * rng.uniform(2.4, 3.2, size=n_blocks)
    small_mask_blocks[:, 0] = False

    # 3 outlier blocks have 18x-24x larger gradients (crushing per-tensor SR)
    outlier_blocks = [0, 17, 63]
    mu_blocks[outlier_blocks, :] *= outlier_mult
    small_mask_blocks[outlier_blocks, :] = False

    mu = mu_blocks.reshape(-1)
    small_mask = small_mask_blocks.reshape(-1)

    # Micro-batch gradients = mu + small micro-batch sampling noise
    noise = rng.normal(0.0, noise_std, size=(t_steps, n_elem))
    micro_grads = mu[None, :] + noise
    return micro_grads, small_mask


def run_all_benchmarks() -> List[Dict[str, object]]:
    workloads = [
        ("bwd_mlp_small_signal_t64", 7241),
        ("bwd_layernorm_spike_t64", 7242),
        ("bwd_moe_router_sparse_t64", 7243),
    ]
    rows: List[Dict[str, object]] = []
    for name, seed in workloads:
        micro_grads, small_mask = generate_grad_accum_workload(name, seed)
        rows.append(
            {
                "workload": name,
                "alg1": run_alg1_block_sr_accum(micro_grads, small_mask),
                "alg2": run_alg2_stratified_sr_vr(micro_grads, small_mask),
                "d1": run_d1_block_rtn_deterministic(micro_grads, small_mask),
                "d2": run_d2_pertensor_sr_noblock(micro_grads, small_mask),
                "d3": run_d3_naive_clip99_rtn(micro_grads, small_mask),
            }
        )
    return rows


if __name__ == "__main__":
    for r in run_all_benchmarks():
        print(
            f"{r['workload']:26s} | A1={r['alg1'].accum_sqnr_db:5.2f}dB (sbias={r['alg1'].small_grad_rel_bias:.3f}) "
            f"| A2={r['alg2'].accum_sqnr_db:5.2f}dB (sbias={r['alg2'].small_grad_rel_bias:.3f}) "
            f"| D1={r['d1'].accum_sqnr_db:5.2f}dB (sbias={r['d1'].small_grad_rel_bias:.3f}) "
            f"| D2={r['d2'].accum_sqnr_db:5.2f}dB | D3={r['d3'].accum_sqnr_db:5.2f}dB"
        )
