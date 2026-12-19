"""ABFT and DMR Silent Data Corruption (SDC) detection guards."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from precision_ops import UNIT_ROUNDOFF, gemm_quantized, quantize_tensor


@dataclass(frozen=True)
class GuardOutcome:
    detected: bool
    max_residual: float
    threshold: float
    flop_overhead_frac: float


def gemm_abft_flop_overhead(M: int, N: int, K: int, num_vectors: int = 3) -> float:
    """Exact relative FLOP overhead of `num_vectors` row-checksum ABFT on (M, K) x (K, N) GEMM.

    Cost: r * (2*M*K + 2*K*N + 2*M*N) vs 2*M*N*K => r * (1/N + 1/M + 1/K).
    """
    return num_vectors * (1.0 / M + 1.0 / N + 1.0 / K)


def verify_exact_fp64_abft_identity(M: int = 64, N: int = 64, K: int = 64, seed: int = 42) -> float:
    """Verify exact FP64 ABFT associativity identity w^T (A B) = (w^T A) B (< 1e-11 max abs err)."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((M, K))
    B = rng.standard_normal((K, N))
    w = rng.choice([-1.75, -1.25, -1.0, 1.0, 1.25, 1.75], size=(3, M))
    C = A @ B
    lhs = w @ C
    rhs = (w @ A) @ B
    return float(np.max(np.abs(lhs - rhs)))


def _make_rand_prime_weights(num_vectors: int, M: int, rng: np.random.Generator) -> np.ndarray:
    """Generate Rademacher/prime-modulated FP32 weight vectors in [-1.75, 1.75] avoiding cancellation & overflow."""
    palette = np.array(
        [-1.75, -1.625, -1.375, -1.25, -1.0, 1.0, 1.25, 1.375, 1.625, 1.75],
        dtype=np.float32,
    )
    return rng.choice(palette, size=(num_vectors, M)).astype(np.float32)


def _row_coherence_factor(A32: np.ndarray) -> float:
    """Adaptive coherence scale: 1/sqrt(K) for zero-mean GEMM, rises smoothly for non-negative softmax P."""
    K = A32.shape[1]
    coh = float(np.mean(np.abs(np.sum(A32, axis=1))) / (np.mean(np.sum(np.abs(A32), axis=1)) + 1e-12))
    return max(1.0 / math.sqrt(max(1, K)), 0.5 * coh)


def guard_unprotected(M: int, N: int, K: int) -> GuardOutcome:
    """Baseline 1: Unprotected execution (0% overhead, 0% SDC detection)."""
    return GuardOutcome(detected=False, max_residual=0.0, threshold=float("inf"), flop_overhead_frac=0.0)


def guard_dmr(
    Aq: np.ndarray,
    Bq: np.ndarray,
    C_observed: np.ndarray,
    precision: str,
) -> GuardOutcome:
    """Baseline 2: Full Dual Modular Redundancy (100% FLOP overhead, exact recompute check)."""
    if not np.all(np.isfinite(C_observed)):
        return GuardOutcome(detected=True, max_residual=float("inf"), threshold=0.0, flop_overhead_frac=1.0)
    _, _, C_recomp = gemm_quantized(Aq, Bq, precision)
    diff = float(np.max(np.abs(C_observed.astype(np.float32) - C_recomp.astype(np.float32))))
    return GuardOutcome(detected=diff > 0.0, max_residual=diff, threshold=0.0, flop_overhead_frac=1.0)


def guard_naive_unweighted_abft(
    Aq: np.ndarray,
    Bq: np.ndarray,
    C_observed: np.ndarray,
    precision: str,
    low_prec_accum: bool = False,
) -> GuardOutcome:
    """Baseline 3: Naive unweighted all-ones checksum e = [1, ..., 1].

    Vulnerable to:
      1. Opposite-sign paired cancellation (+delta, -delta -> exact 0 residual).
      2. Dynamic-range overflow if accumulated in native low precision (BF16/FP8) on large M.
    """
    M, K = Aq.shape
    N = Bq.shape[1]
    overhead = gemm_abft_flop_overhead(M, N, K, num_vectors=1)

    if not np.all(np.isfinite(C_observed)):
        return GuardOutcome(detected=True, max_residual=float("inf"), threshold=0.0, flop_overhead_frac=overhead)

    A32 = Aq.astype(np.float32)
    B32 = Bq.astype(np.float32)
    e = np.ones((1, M), dtype=np.float32)
    if low_prec_accum:
        lhs = quantize_tensor(e @ C_observed.astype(np.float32), precision)
        eA = quantize_tensor(e @ A32, precision)
        rhs = quantize_tensor(eA @ B32, precision)
    else:
        lhs = e @ C_observed.astype(np.float32)
        rhs = (e @ A32) @ B32

    residual = np.abs(lhs - rhs)
    u = UNIT_ROUNDOFF[precision]
    a_row_norms = np.linalg.norm(A32, axis=1)
    b_col_norms = np.linalg.norm(B32, axis=0)
    e_a_norm = float(np.linalg.norm(a_row_norms))
    coh_scale = _row_coherence_factor(A32)
    tol = 6.5 * (u / math.sqrt(12.0)) * (e_a_norm * b_col_norms[None, :] * coh_scale) + 1e-5
    return GuardOutcome(
        detected=bool(np.any(residual > tol)),
        max_residual=float(np.max(residual)),
        threshold=float(np.max(tol)),
        flop_overhead_frac=overhead,
    )


def guard_static_tight_threshold_abft(
    Aq: np.ndarray,
    Bq: np.ndarray,
    C_observed: np.ndarray,
    rng: np.random.Generator,
    tau_static: float = 1e-2,
    num_vectors: int = 3,
) -> GuardOutcome:
    """Graveyard Ablation: Randomized ABFT with static tight threshold ignoring Higham gamma_K scaling."""
    M, K = Aq.shape
    N = Bq.shape[1]
    overhead = gemm_abft_flop_overhead(M, N, K, num_vectors=num_vectors)

    if not np.all(np.isfinite(C_observed)):
        return GuardOutcome(detected=True, max_residual=float("inf"), threshold=tau_static, flop_overhead_frac=overhead)

    W = _make_rand_prime_weights(num_vectors, M, rng)
    lhs = W @ C_observed.astype(np.float32)
    rhs = (W @ Aq.astype(np.float32)) @ Bq.astype(np.float32)
    max_res = float(np.max(np.abs(lhs - rhs)))
    return GuardOutcome(
        detected=max_res > tau_static,
        max_residual=max_res,
        threshold=tau_static,
        flop_overhead_frac=overhead,
    )


def guard_randweight_abft(
    Aq: np.ndarray,
    Bq: np.ndarray,
    C_observed: np.ndarray,
    precision: str,
    rng: np.random.Generator,
    num_vectors: int = 3,
    safety_kappa: float = 6.5,
) -> GuardOutcome:
    """Novel RandWeight-ABFT-Guard:
    1. Rademacher/prime-modulated randomized row checksum vectors W in FP32 accumulators.
    2. Adaptive per-column Higham rounding-error tolerance tau_err scaled by u_prec / sqrt(12),
       operand norms, and row coherence (for both zero-mean GEMM and non-negative softmax Attention).
    3. Fast NaN/Inf check + exact algebraic check w^T C vs (w^T A) B.
    """
    M, K = Aq.shape
    N = Bq.shape[1]
    overhead = gemm_abft_flop_overhead(M, N, K, num_vectors=num_vectors)

    if not np.all(np.isfinite(C_observed)):
        return GuardOutcome(detected=True, max_residual=float("inf"), threshold=0.0, flop_overhead_frac=overhead)

    A32 = Aq.astype(np.float32)
    B32 = Bq.astype(np.float32)
    C32 = C_observed.astype(np.float32)

    W = _make_rand_prime_weights(num_vectors, M, rng)
    lhs = W @ C32
    rhs = (W @ A32) @ B32
    residual = np.abs(lhs - rhs)

    u_out_rms = UNIT_ROUNDOFF[precision] / math.sqrt(12.0)
    u_fp32 = UNIT_ROUNDOFF["fp32"]

    a_row_rms = np.linalg.norm(A32, axis=1)
    b_col_norms = np.linalg.norm(B32, axis=0)
    wa_norms = np.linalg.norm(W * a_row_rms[None, :], axis=1, keepdims=True)
    coh_scale = _row_coherence_factor(A32)
    c_scale_per_col = wa_norms * b_col_norms[None, :] * coh_scale
    rhs_abs_floor = np.abs(rhs)
    eff_scale = np.maximum(c_scale_per_col, rhs_abs_floor / math.sqrt(max(1, M)))
    tol = safety_kappa * (u_out_rms * eff_scale + u_fp32 * math.sqrt(max(1, K)) * wa_norms * b_col_norms[None, :]) + 1e-5

    detected = bool(np.any(residual > tol))
    return GuardOutcome(
        detected=detected,
        max_residual=float(np.max(residual)),
        threshold=float(np.max(tol)),
        flop_overhead_frac=overhead,
    )
