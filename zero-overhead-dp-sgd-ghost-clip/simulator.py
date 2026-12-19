"""Exact numerical simulator and analytical engine for
`zero-overhead-dp-sgd-ghost-clip/`.

Implements:
  - Exact Reference: Naive Per-Sample Materialization DP-SGD (FP64)
  - Novel Algorithm 1 (`FusedGhostClip-AdaptiveNorm`):
      Zero-materialization per-sample gradient norm via exact Ghost Gram
      identity ||U_i^T X_i||_F^2 = <X_i X_i^T, U_i U_i^T>_F with adaptive
      Gram-vs-Direct crossover and fused clipped-gradient GEMM accumulation.
  - Novel Algorithm 2 (`Microbatch-LoRA-GhostDP` + `ExactRDP-SubsampledAccountant`):
      Low-rank LoRA parameterization (W = W0 + (alpha/r) B A) combined with
      microbatch-chunked adaptive Ghost/Direct norm computation (decoupling
      peak HBM from logical batch size B = K * m) and exact Poisson-subsampled
      Renyi-DP (RDP) accounting with optimal (eps, delta) conversion.
  - Falsified Dead Ends:
      F1: Naive per-sample gradient materialization (O(B * d_out * d_in) HBM wall)
      F2: Unbounded sequence-length Ghost Gram without crossover (O(B * T^2) regime inversion)
      F3: Naive per-microbatch independent noise injection (K*x variance blowup)
      F4: Non-subsampled / Strong-Composition accounting (excessive eps / noise tax)

All computations are pure Python + NumPy with deterministic seeds and zero
fragile wall-clock assertions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1. Exact Multi-Layer Linear / Transformer Projection DP-SGD Operations
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LayerSpec:
    name: str
    d_in: int
    d_out: int


def naive_persample_dpsgd_step(
    xs: List[np.ndarray],
    us: List[np.ndarray],
    clip_norm: float,
    noise_multiplier: float,
    rng: np.random.Generator,
) -> Tuple[List[np.ndarray], np.ndarray, int]:
    """Exact reference DP-SGD that materializes per-sample gradients O(B * d_out * d_in).

    Args:
        xs: list of L arrays, each shape (B, T, d_in), FP64
        us: list of L arrays, each shape (B, T, d_out), FP64
        clip_norm: L2 clipping threshold C > 0
        noise_multiplier: Gaussian noise multiplier sigma >= 0
        rng: deterministic NumPy Generator

    Returns:
        (noisy_clipped_grads, per_sample_norms, peak_extra_floats)
    """
    L = len(xs)
    B = xs[0].shape[0]
    per_sample_grads: List[np.ndarray] = []
    sq_norms = np.zeros(B, dtype=np.float64)
    peak_extra_floats = 0

    for l in range(L):
        # g_i = U_i^T @ X_i  -> shape (B, d_out, d_in)
        g_l = np.einsum("bto,bti->boi", us[l], xs[l], optimize=True)
        per_sample_grads.append(g_l)
        peak_extra_floats += g_l.size
        sq_norms += np.sum(g_l * g_l, axis=(1, 2))

    norms = np.sqrt(np.maximum(sq_norms, 0.0))
    scales = np.minimum(1.0, clip_norm / np.maximum(norms, 1e-30))

    noisy_grads: List[np.ndarray] = []
    for l in range(L):
        clipped_sum = np.einsum("b,boi->oi", scales, per_sample_grads[l], optimize=True)
        if noise_multiplier > 0.0:
            noise = rng.normal(
                loc=0.0,
                scale=noise_multiplier * clip_norm,
                size=clipped_sum.shape,
            )
            clipped_sum = clipped_sum + noise
        noisy_grads.append(clipped_sum / float(B))

    return noisy_grads, norms, peak_extra_floats


def fused_ghost_clip_step(
    xs: List[np.ndarray],
    us: List[np.ndarray],
    clip_norm: float,
    noise_multiplier: float,
    rng: np.random.Generator,
    adaptive: bool = True,
) -> Tuple[List[np.ndarray], np.ndarray, int, List[str]]:
    """Novel Algorithm 1: FusedGhostClip-AdaptiveNorm.

    Computes exact per-sample squared Frobenius norms without materializing
    (B, d_out, d_in) tensors whenever 2 * T^2 < d_out * d_in:
        ||U_i^T X_i||_F^2 = <X_i X_i^T, U_i U_i^T>_F
    and accumulates the clipped batch gradient via a single fused GEMM:
        sum_i (c_i * U_i)^T X_i.

    When adaptive=True and 2 * T^2 >= d_out * d_in (long-sequence regime),
    automatically switches that layer to direct chunked norm computation to
    prevent O(B * T^2) Gram blowup.
    """
    L = len(xs)
    B = xs[0].shape[0]
    sq_norms = np.zeros(B, dtype=np.float64)
    peak_extra_floats = 0
    modes: List[str] = []

    # Pass 1 (fused with backward activation availability): exact per-sample norms
    for l in range(L):
        X = xs[l]  # (B, T, d_in)
        U = us[l]  # (B, T, d_out)
        _, T, d_in = X.shape
        d_out = U.shape[2]

        use_ghost = (not adaptive) or (2 * T * T < d_out * d_in)
        if use_ghost:
            modes.append("ghost_gram")
            # Gram matrices: G_X = X X^T, G_U = U U^T -> each (B, T, T)
            # Peak extra floats for this layer's norm computation: 2 * B * T^2
            G_X = np.einsum("bti,bsi->bts", X, X, optimize=True)
            G_U = np.einsum("bto,bso->bts", U, U, optimize=True)
            peak_extra_floats = max(peak_extra_floats, G_X.size + G_U.size)
            sq_norms += np.sum(G_X * G_U, axis=(1, 2))
        else:
            modes.append("direct_crossover")
            g_l = np.einsum("bto,bti->boi", U, X, optimize=True)
            peak_extra_floats = max(peak_extra_floats, g_l.size)
            sq_norms += np.sum(g_l * g_l, axis=(1, 2))

    norms = np.sqrt(np.maximum(sq_norms, 0.0))
    scales = np.minimum(1.0, clip_norm / np.maximum(norms, 1e-30))

    # Pass 2: Fused clipped gradient accumulation (zero per-sample gradient storage)
    noisy_grads: List[np.ndarray] = []
    for l in range(L):
        scaled_U = us[l] * scales[:, None, None]
        clipped_sum = np.einsum("bto,bti->oi", scaled_U, xs[l], optimize=True)
        if noise_multiplier > 0.0:
            noise = rng.normal(
                loc=0.0,
                scale=noise_multiplier * clip_norm,
                size=clipped_sum.shape,
            )
            clipped_sum = clipped_sum + noise
        noisy_grads.append(clipped_sum / float(B))

    return noisy_grads, norms, peak_extra_floats, modes


# ---------------------------------------------------------------------------
# 2. Novel Algorithm 2: Microbatch-LoRA-GhostDP
# ---------------------------------------------------------------------------

def lora_persample_reference(
    X: np.ndarray,
    U: np.ndarray,
    A: np.ndarray,
    B_mat: np.ndarray,
    scale_alpha: float,
    clip_norm: float,
    noise_multiplier: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Exact reference LoRA DP-SGD materializing per-sample dA_i and dB_i.

    Forward: Y = X W0^T + scale_alpha * (X A^T) B_mat^T
      Let H = X A^T  (shape B, T, r)
      dL/dB_mat_i = scale_alpha * U_i^T H_i          (shape d_out, r)
      dL/dH_i     = scale_alpha * U_i B_mat          (shape T, r)
      dL/dA_i     = (dL/dH_i)^T X_i                  (shape r, d_in)
    """
    B_sz = X.shape[0]
    H = np.einsum("bti,ri->btr", X, A, optimize=True)
    dH = scale_alpha * np.einsum("bto,or->btr", U, B_mat, optimize=True)

    gA = np.einsum("btr,bti->bri", dH, X, optimize=True)           # (B, r, d_in)
    gB = scale_alpha * np.einsum("bto,btr->bor", U, H, optimize=True)  # (B, d_out, r)

    peak_extra = gA.size + gB.size
    sq_norms = np.sum(gA * gA, axis=(1, 2)) + np.sum(gB * gB, axis=(1, 2))
    norms = np.sqrt(np.maximum(sq_norms, 0.0))
    scales = np.minimum(1.0, clip_norm / np.maximum(norms, 1e-30))

    sum_gA = np.einsum("b,bri->ri", scales, gA, optimize=True)
    sum_gB = np.einsum("b,bor->or", scales, gB, optimize=True)

    if noise_multiplier > 0.0:
        sum_gA = sum_gA + rng.normal(0.0, noise_multiplier * clip_norm, size=sum_gA.shape)
        sum_gB = sum_gB + rng.normal(0.0, noise_multiplier * clip_norm, size=sum_gB.shape)

    return sum_gA / float(B_sz), sum_gB / float(B_sz), norms, peak_extra


def microbatch_lora_ghost_dp(
    X: np.ndarray,
    U: np.ndarray,
    A: np.ndarray,
    B_mat: np.ndarray,
    scale_alpha: float,
    clip_norm: float,
    noise_multiplier: float,
    microbatch_size: int,
    rng: np.random.Generator,
    adaptive: bool = True,
    inject_noise_per_microbatch: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, str]:
    """Novel Algorithm 2: Microbatch-LoRA-GhostDP.

    Partitions logical batch B into K = ceil(B / m) microbatches of size m,
    computes exact per-sample LoRA norms using the memory-optimal mode
    (Ghost Gram when 2*T^2 < r*(d_in + d_out), else Direct LoRA microbatch),
    accumulates clipped gradients across all microbatches with zero drift,
    and injects calibrated Gaussian noise ONCE per logical batch B.

    Setting `inject_noise_per_microbatch=True` reproduces Dead End F3
    (K*x variance blowup).
    """
    B_sz, T, d_in = X.shape
    d_out = U.shape[2]
    r = A.shape[0]
    assert B_sz % microbatch_size == 0, "Logical batch B must be divisible by microbatch_size m"
    K = B_sz // microbatch_size

    # Choose memory-optimal norm strategy per microbatch
    # Ghost Gram needs 4 * m * T^2 (or 2 * m * T^2 sequentially for A and B)
    # Direct LoRA needs m * r * (d_in + d_out)
    use_ghost = (not adaptive) or (2 * T * T < r * (d_in + d_out))
    mode = "lora_ghost_gram" if use_ghost else "lora_direct_microbatch"

    acc_gA = np.zeros((r, d_in), dtype=np.float64)
    acc_gB = np.zeros((d_out, r), dtype=np.float64)
    all_norms = np.zeros(B_sz, dtype=np.float64)
    peak_extra_floats = 0

    for k in range(K):
        s = k * microbatch_size
        e = s + microbatch_size
        Xm = X[s:e]
        Um = U[s:e]

        Hm = np.einsum("bti,ri->btr", Xm, A, optimize=True)
        dHm = scale_alpha * np.einsum("bto,or->btr", Um, B_mat, optimize=True)
        U_scaled_alpha = scale_alpha * Um

        if use_ghost:
            # Sequential Ghost Gram for A then B: peak extra = 2 * m * T^2
            G_X = np.einsum("bti,bsi->bts", Xm, Xm, optimize=True)
            G_dH = np.einsum("btr,bsr->bts", dHm, dHm, optimize=True)
            sq_A = np.sum(G_X * G_dH, axis=(1, 2))
            peak_extra_floats = max(peak_extra_floats, G_X.size + G_dH.size)

            G_H = np.einsum("btr,bsr->bts", Hm, Hm, optimize=True)
            G_U = np.einsum("bto,bso->bts", U_scaled_alpha, U_scaled_alpha, optimize=True)
            sq_B = np.sum(G_H * G_U, axis=(1, 2))
            peak_extra_floats = max(peak_extra_floats, G_H.size + G_U.size)

            sq_m = sq_A + sq_B
            norms_m = np.sqrt(np.maximum(sq_m, 0.0))
            scales_m = np.minimum(1.0, clip_norm / np.maximum(norms_m, 1e-30))

            # Fused clipped accumulation
            acc_gA += np.einsum("btr,bti->ri", dHm * scales_m[:, None, None], Xm, optimize=True)
            acc_gB += np.einsum("bto,btr->or", U_scaled_alpha * scales_m[:, None, None], Hm, optimize=True)
        else:
            # Direct LoRA per-sample within microbatch m: peak extra = m * r * (d_in + d_out)
            gA_m = np.einsum("btr,bti->bri", dHm, Xm, optimize=True)
            gB_m = np.einsum("bto,btr->bor", U_scaled_alpha, Hm, optimize=True)
            peak_extra_floats = max(peak_extra_floats, gA_m.size + gB_m.size)
            sq_m = np.sum(gA_m * gA_m, axis=(1, 2)) + np.sum(gB_m * gB_m, axis=(1, 2))
            norms_m = np.sqrt(np.maximum(sq_m, 0.0))
            scales_m = np.minimum(1.0, clip_norm / np.maximum(norms_m, 1e-30))

            acc_gA += np.einsum("b,bri->ri", scales_m, gA_m, optimize=True)
            acc_gB += np.einsum("b,bor->or", scales_m, gB_m, optimize=True)

        all_norms[s:e] = norms_m

        if inject_noise_per_microbatch and noise_multiplier > 0.0:
            # Dead End F3: erroneously injects full noise per microbatch
            acc_gA += rng.normal(0.0, noise_multiplier * clip_norm, size=acc_gA.shape)
            acc_gB += rng.normal(0.0, noise_multiplier * clip_norm, size=acc_gB.shape)

    if (not inject_noise_per_microbatch) and noise_multiplier > 0.0:
        # Exact logical-batch noise injection (once per B = K * m samples)
        acc_gA += rng.normal(0.0, noise_multiplier * clip_norm, size=acc_gA.shape)
        acc_gB += rng.normal(0.0, noise_multiplier * clip_norm, size=acc_gB.shape)

    return acc_gA / float(B_sz), acc_gB / float(B_sz), all_norms, peak_extra_floats, mode


# ---------------------------------------------------------------------------
# 3. Exact Poisson-Subsampled Renyi-DP (RDP) Accountant vs Dead End F4
# ---------------------------------------------------------------------------

def _log_comb(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _logsumexp(vals: List[float]) -> float:
    m = max(vals)
    return m + math.log(sum(math.exp(v - m) for v in vals))


def rdp_subsampled_gaussian_int_order(q: float, sigma: float, alpha: int) -> float:
    """Exact Renyi-DP epsilon(alpha) for Poisson-subsampled Gaussian mechanism
    at integer order alpha >= 2 (Mironov, Talwar, Zhang 2019, Theorem 1).

    For integer alpha >= 2:
      A_alpha = sum_{k=0}^{alpha} C(alpha, k) * (1-q)^(alpha-k) * q^k
                * exp(k * (k - 1) / (2 * sigma^2))
      eps_RDP(alpha) = log(A_alpha) / (alpha - 1).
    """
    if q <= 0.0:
        return 0.0
    if q >= 1.0:
        return alpha / (2.0 * sigma * sigma)
    assert alpha >= 2
    log_q = math.log(q)
    log_1mq = math.log1p(-q)
    terms: List[float] = []
    for k in range(alpha + 1):
        t = _log_comb(alpha, k) + (alpha - k) * log_1mq + k * log_q
        t += (k * (k - 1)) / (2.0 * sigma * sigma)
        terms.append(t)
    return _logsumexp(terms) / float(alpha - 1)


def rdp_to_approx_dp_balle(rdp_eps: float, alpha: float, delta: float) -> float:
    """Optimal RDP -> (eps, delta)-DP conversion (Balle et al. 2020, Prop. 12):
      eps = rdp_eps + log((alpha - 1) / alpha) - (log(delta) + log(alpha)) / (alpha - 1)
    """
    term = math.log((alpha - 1.0) / alpha) - (math.log(delta) + math.log(alpha)) / (alpha - 1.0)
    return max(0.0, rdp_eps + term)


def compute_exact_subsampled_rdp_epsilon(
    q: float,
    sigma: float,
    steps: int,
    delta: float,
    orders: List[int] | None = None,
) -> Tuple[float, int]:
    """Computes exact tight (eps, delta)-DP over `steps` iterations using
    exact Poisson-subsampled RDP composition across integer orders.
    """
    if orders is None:
        orders = list(range(2, 65)) + [80, 96, 128, 192, 256]
    best_eps = float("inf")
    best_alpha = 2
    for alpha in orders:
        step_rdp = rdp_subsampled_gaussian_int_order(q, sigma, alpha)
        total_rdp = steps * step_rdp
        eps = rdp_to_approx_dp_balle(total_rdp, float(alpha), delta)
        if eps < best_eps:
            best_eps = eps
            best_alpha = alpha
    return best_eps, best_alpha


def compute_naive_strong_composition_epsilon(
    q: float,
    sigma: float,
    steps: int,
    delta: float,
) -> float:
    """Dead End F4: Naive Advanced/Strong Composition (Dwork-Rothblum-Vadhan 2010)
    with per-step Gaussian DP + linear subsampling amplification (no RDP).

    Per-step unsubsampled Gaussian DP with delta_0 = delta / (2 * steps):
      eps_0 = sqrt(2 * ln(1.25 / delta_0)) / sigma
    Linear subsampling amplification:
      eps_step = ln(1 + q * (exp(eps_0) - 1)), delta_step = q * delta_0
    Strong composition with delta' = delta / 2:
      eps_total = sqrt(2 * steps * ln(1 / delta')) * eps_step
                  + steps * eps_step * (exp(eps_step) - 1).
    """
    delta_prime = delta / 2.0
    delta_0 = delta / (2.0 * steps * max(q, 1e-12))
    delta_0 = min(delta_0, 0.25)
    eps_0 = math.sqrt(2.0 * math.log(1.25 / delta_0)) / sigma
    # Stable log(1 + q * (exp(eps_0) - 1))
    if eps_0 > 50.0:
        eps_step = math.log(q) + eps_0
    else:
        eps_step = math.log1p(q * math.expm1(eps_0))
    if eps_step > 50.0:
        return float("inf")
    return (
        math.sqrt(2.0 * steps * math.log(1.0 / delta_prime)) * eps_step
        + steps * eps_step * math.expm1(eps_step)
    )


def solve_sigma_for_target_epsilon(
    target_eps: float,
    q: float,
    steps: int,
    delta: float,
    use_rdp: bool = True,
) -> float:
    """Binary search for minimum noise multiplier sigma achieving target (eps, delta)."""
    lo, hi = 0.2, 50.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if use_rdp:
            eps, _ = compute_exact_subsampled_rdp_epsilon(q, mid, steps, delta)
        else:
            eps = compute_naive_strong_composition_epsilon(q, mid, steps, delta)
        if eps <= target_eps:
            hi = mid
        else:
            lo = mid
    return hi


# ---------------------------------------------------------------------------
# 4. Analytical HBM Memory Roofline Model (7B/8B Transformer Stack)
# ---------------------------------------------------------------------------

def transformer_layer_dp_memory_gb(
    B: int,
    T: int,
    d_model: int,
    num_layers: int,
    projections_per_layer: int,
    lora_rank: int,
    microbatch_size: int,
    bytes_per_elem: int = 4,
) -> Dict[str, float]:
    """Computes exact extra HBM (GB) required for per-sample gradient norm
    computation across a Transformer stack under 4 strategies.

    Note:
      - Naive Per-Sample Full-Rank (F1): stores (B, d, d) across all layers
        simultaneously in standard autograd hooks (or per-layer peak if fused;
        we report both full-stack hook memory and single-layer peak).
      - FusedGhostClip Full-Rank (Algo 1): single-layer peak min(2*B*T^2, B*d^2)
        since norms are accumulated layer-by-layer and Gram matrices freed.
      - Unbounded Ghost Gram on LoRA (F2): 2 * B * T^2 (blows up at large T).
      - Microbatch-LoRA-GhostDP (Algo 2): min(2 * m * T^2, m * r * 2 * d)
        completely decoupled from logical batch B!
    """
    gb = 1024.0 ** 3
    # F1: Standard Opacus-style per-sample grad hooks across all projections
    f1_full_stack_bytes = B * num_layers * projections_per_layer * d_model * d_model * bytes_per_elem
    f1_single_layer_bytes = B * d_model * d_model * bytes_per_elem

    # Algo 1: FusedGhostClip-AdaptiveNorm (layer-wise peak, freed immediately)
    algo1_ghost_bytes = min(2 * B * T * T, B * d_model * d_model) * bytes_per_elem

    # F2: Unbounded Ghost Gram on LoRA without crossover (full batch B)
    f2_unbounded_ghost_bytes = (2 * B * T * T) * bytes_per_elem

    # Algo 2: Microbatch-LoRA-GhostDP (microbatch m, adaptive Gram vs Direct LoRA)
    lora_direct_per_sample = lora_rank * (2 * d_model)
    algo2_bytes = min(2 * microbatch_size * T * T, microbatch_size * lora_direct_per_sample) * bytes_per_elem

    # Naive full-batch LoRA per-sample across stack
    naive_lora_stack_bytes = B * num_layers * projections_per_layer * lora_direct_per_sample * bytes_per_elem

    return {
        "f1_naive_full_stack_gb": f1_full_stack_bytes / gb,
        "f1_naive_single_layer_gb": f1_single_layer_bytes / gb,
        "algo1_fused_ghost_peak_gb": algo1_ghost_bytes / gb,
        "f2_unbounded_ghost_gb": f2_unbounded_ghost_bytes / gb,
        "algo2_microbatch_lora_peak_gb": algo2_bytes / gb,
        "naive_lora_full_stack_gb": naive_lora_stack_bytes / gb,
        "algo1_vs_f1_stack_reduction_x": f1_full_stack_bytes / max(algo1_ghost_bytes, 1),
        "algo1_vs_f1_layer_reduction_x": f1_single_layer_bytes / max(algo1_ghost_bytes, 1),
        "algo2_vs_f1_stack_reduction_x": f1_full_stack_bytes / max(algo2_bytes, 1),
        "algo2_vs_f2_reduction_x": f2_unbounded_ghost_bytes / max(algo2_bytes, 1),
    }


def run_all_benchmarks(seed: int = 20261218) -> Dict[str, float]:
    """Runs the complete deterministic numerical suite for Lab 1."""
    rng = np.random.default_rng(seed)

    # --- Experiment 1: Exact FP64 Parity (Algo 1 vs Naive Per-Sample) ---
    B, T, d_in, d_out = 16, 8, 32, 24
    xs = [rng.normal(0.0, 1.0, size=(B, T, d_in)), rng.normal(0.0, 1.0, size=(B, T, d_out))]
    us = [rng.normal(0.0, 1.0, size=(B, T, d_out)), rng.normal(0.0, 1.0, size=(B, T, 16))]
    C, sigma = 1.0, 1.1

    rng_ref = np.random.default_rng(seed + 1)
    rng_opt = np.random.default_rng(seed + 1)
    g_ref, norms_ref, mem_ref = naive_persample_dpsgd_step(xs, us, C, sigma, rng_ref)
    g_opt, norms_opt, mem_opt, modes_opt = fused_ghost_clip_step(xs, us, C, sigma, rng_opt, adaptive=True)

    algo1_norm_err = float(np.max(np.abs(norms_ref - norms_opt)))
    algo1_grad_err = float(max(np.max(np.abs(a - b)) for a, b in zip(g_ref, g_opt)))

    # --- Experiment 2: Exact FP64 Parity (Algo 2 Microbatch-LoRA vs LoRA Reference) ---
    B2, T2, d2, r2, m2 = 32, 16, 48, 4, 4  # K = 8 microbatches
    X2 = rng.normal(0.0, 1.0, size=(B2, T2, d2))
    U2 = rng.normal(0.0, 1.0, size=(B2, T2, d2))
    A2 = rng.normal(0.0, 0.1, size=(r2, d2))
    Bmat2 = rng.normal(0.0, 0.1, size=(d2, r2))

    rng_lref = np.random.default_rng(seed + 2)
    rng_lopt_g = np.random.default_rng(seed + 2)
    rng_lopt_d = np.random.default_rng(seed + 2)
    gA_ref, gB_ref, lnorms_ref, lmem_ref = lora_persample_reference(
        X2, U2, A2, Bmat2, 2.0, C, sigma, rng_lref
    )
    # Ghost Gram mode (T2=16 -> 2*T2^2=512 > r*(2d)=384 -> adaptive picks direct; test both!)
    gA_d, gB_d, lnorms_d, lmem_d, mode_d = microbatch_lora_ghost_dp(
        X2, U2, A2, Bmat2, 2.0, C, sigma, m2, rng_lopt_d, adaptive=True
    )
    gA_g, gB_g, lnorms_g, lmem_g, mode_g = microbatch_lora_ghost_dp(
        X2, U2, A2, Bmat2, 2.0, C, sigma, m2, rng_lopt_g, adaptive=False
    )
    algo2_direct_grad_err = float(max(np.max(np.abs(gA_ref - gA_d)), np.max(np.abs(gB_ref - gB_d))))
    algo2_ghost_grad_err = float(max(np.max(np.abs(gA_ref - gA_g)), np.max(np.abs(gB_ref - gB_g))))
    algo2_norm_err = float(max(np.max(np.abs(lnorms_ref - lnorms_d)), np.max(np.abs(lnorms_ref - lnorms_g))))

    # --- Experiment 3: 7B/8B Transformer HBM Roofline (Short T=128 & Long T=2048) ---
    mem_short = transformer_layer_dp_memory_gb(
        B=64, T=128, d_model=4096, num_layers=32, projections_per_layer=4,
        lora_rank=16, microbatch_size=4, bytes_per_elem=4
    )
    mem_long = transformer_layer_dp_memory_gb(
        B=64, T=2048, d_model=4096, num_layers=32, projections_per_layer=4,
        lora_rank=16, microbatch_size=4, bytes_per_elem=4
    )

    # --- Experiment 4: Dead End F3 (Per-Microbatch Noise Injection Variance Blowup) ---
    # K = 16 microbatches, measure empirical noise variance across 2000 trials
    K_f3 = 16
    B_f3, m_f3 = 32, 2
    X_zero = np.zeros((B_f3, 4, 8), dtype=np.float64)
    U_zero = np.zeros((B_f3, 4, 8), dtype=np.float64)
    A_z = np.zeros((2, 8), dtype=np.float64)
    B_z = np.zeros((8, 2), dtype=np.float64)
    var_opt_list, var_f3_list = [], []
    rng_f3 = np.random.default_rng(seed + 3)
    for _ in range(400):
        gA_o, _, _, _, _ = microbatch_lora_ghost_dp(
            X_zero, U_zero, A_z, B_z, 1.0, C, sigma, m_f3, rng_f3,
            adaptive=True, inject_noise_per_microbatch=False
        )
        gA_bad, _, _, _, _ = microbatch_lora_ghost_dp(
            X_zero, U_zero, A_z, B_z, 1.0, C, sigma, m_f3, rng_f3,
            adaptive=True, inject_noise_per_microbatch=True
        )
        var_opt_list.append(float(np.mean(gA_o * gA_o)))
        var_f3_list.append(float(np.mean(gA_bad * gA_bad)))
    f3_empirical_var_ratio = float(np.mean(var_f3_list) / np.mean(var_opt_list))

    # --- Experiment 5: Exact Poisson-Subsampled RDP vs Strong Composition (F4) ---
    q = 0.01  # B=500, N=50000
    steps = 10000
    delta = 1e-5
    sigma_eval = 1.0
    eps_rdp, opt_alpha = compute_exact_subsampled_rdp_epsilon(q, sigma_eval, steps, delta)
    eps_f4 = compute_naive_strong_composition_epsilon(q, sigma_eval, steps, delta)

    target_eps = 3.0
    sigma_rdp_req = solve_sigma_for_target_epsilon(target_eps, q, steps, delta, use_rdp=True)
    sigma_f4_req = solve_sigma_for_target_epsilon(target_eps, q, steps, delta, use_rdp=False)

    return {
        "algo1_norm_max_abs_err": algo1_norm_err,
        "algo1_grad_max_abs_err": algo1_grad_err,
        "algo2_direct_grad_max_abs_err": algo2_direct_grad_err,
        "algo2_ghost_grad_max_abs_err": algo2_ghost_grad_err,
        "algo2_norm_max_abs_err": algo2_norm_err,
        "mem_short_t128_f1_stack_gb": mem_short["f1_naive_full_stack_gb"],
        "mem_short_t128_f1_layer_gb": mem_short["f1_naive_single_layer_gb"],
        "mem_short_t128_algo1_gb": mem_short["algo1_fused_ghost_peak_gb"],
        "mem_short_t128_algo2_gb": mem_short["algo2_microbatch_lora_peak_gb"],
        "mem_short_t128_algo1_vs_f1_layer_x": mem_short["algo1_vs_f1_layer_reduction_x"],
        "mem_short_t128_algo1_vs_f1_stack_x": mem_short["algo1_vs_f1_stack_reduction_x"],
        "mem_short_t128_algo2_vs_f1_stack_x": mem_short["algo2_vs_f1_stack_reduction_x"],
        "mem_long_t2048_f2_unbounded_ghost_gb": mem_long["f2_unbounded_ghost_gb"],
        "mem_long_t2048_algo2_gb": mem_long["algo2_microbatch_lora_peak_gb"],
        "mem_long_t2048_algo2_vs_f2_x": mem_long["algo2_vs_f2_reduction_x"],
        "f3_k16_empirical_var_ratio": f3_empirical_var_ratio,
        "f3_k16_theoretical_var_ratio": float(K_f3),
        "rdp_eps_at_sigma1_q001_s10k": eps_rdp,
        "rdp_optimal_alpha": float(opt_alpha),
        "f4_strong_comp_eps_at_sigma1_q001_s10k": eps_f4,
        "rdp_vs_f4_eps_tightening_x": eps_f4 / eps_rdp,
        "sigma_req_eps3_rdp": sigma_rdp_req,
        "sigma_req_eps3_f4": sigma_f4_req,
        "sigma_var_saving_vs_f4_x": (sigma_f4_req / sigma_rdp_req) ** 2,
    }


if __name__ == "__main__":
    res = run_all_benchmarks()
    for k, v in res.items():
        print(f"{k}: {v}")
