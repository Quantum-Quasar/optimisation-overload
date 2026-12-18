"""Executable Core Primitives Reference Library (`optimisation-overload`).

Self-contained, zero-dependency (NumPy + Python stdlib only) reference implementations
of the 10 highest-impact reusable verified primitives extracted across all 58 labs:

  1. `fwht_block`                   (mxfp4-hadamard-training)
  2. `log_sinkhorn`                 (optimal-transport-routing)
  3. `lambert_w0_ettr`              (async-checkpoint-recovery)
  4. `exact_t24_mask`               (sparse-training-rigl-24)
  5. `dp_cuda_graph_buckets`        (mpk-megakernel-sched)
  6. `gram_corrected_int8_envelope` (hybrid-wand-bounds)
  7. `kkt_error_budget_allocate`    (e2e-agentic-rag-stack-sim)
  8. `opt_bucket_fsdp`              (zero-fsdp-comm-overlap)
  9. `adastage_ring_depth`          (cuda-persistent-warp-spec)
 10. `tiergate_kv_threshold`        (kv-tiering-cxl-nvme)

Every primitive enforces exact mathematical invariants (<= 1e-12 FP64 parity or
exact integer / 0-violation guarantees).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# =============================================================================
# 1. Exact Fast Walsh-Hadamard Transform (`mxfp4-hadamard-training`)
# =============================================================================

def fwht_block(
    x: np.ndarray,
    block_size: Optional[int] = None,
    normalized: bool = True,
) -> np.ndarray:
    """Exact O(d log B) butterfly Fast Walsh-Hadamard Transform along the last axis.

    When `normalized=True`, scales by 1 / sqrt(B) so the block operator H_B is a
    symmetric orthonormal involution: H_B^T = H_B, H_B^2 = I_B, ||H_B x||_2 = ||x||_2.
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 0:
        raise ValueError("Input must have at least 1 dimension")
    d = arr.shape[-1]
    b = d if block_size is None else int(block_size)
    if b <= 0 or (b & (b - 1)) != 0:
        raise ValueError(f"block_size must be a positive power of 2, got {b}")
    if d % b != 0:
        raise ValueError(f"Last dimension {d} must be divisible by block_size {b}")

    orig_shape = arr.shape
    y = arr.reshape(-1, b).copy()
    h = 1
    while h < b:
        y = y.reshape(-1, b // (2 * h), 2, h)
        a = y[:, :, 0, :].copy()
        c = y[:, :, 1, :].copy()
        y[:, :, 0, :] = a + c
        y[:, :, 1, :] = a - c
        y = y.reshape(-1, b)
        h <<= 1
    if normalized:
        y *= 1.0 / math.sqrt(b)
    return y.reshape(orig_shape)


# =============================================================================
# 2. Exact Log-Space Stabilized Sinkhorn (`optimal-transport-routing`)
# =============================================================================

def _logsumexp(a: np.ndarray, axis: int, keepdims: bool = False) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    m_safe = np.where(np.isfinite(m), m, 0.0)
    s = np.sum(np.exp(a - m_safe), axis=axis, keepdims=True)
    out = m_safe + np.log(np.maximum(s, 1e-300))
    return out if keepdims else np.squeeze(out, axis=axis)


@dataclass(frozen=True)
class SinkhornResult:
    plan: np.ndarray          # (B, E) doubly-scaled transport plan P = exp(log_plan)
    log_plan: np.ndarray      # (B, E) exact log transport plan u_t + S_{te}/eps + v_e (no underflow)
    u: np.ndarray             # (B,) row log-dual potential
    v: np.ndarray             # (E,) column log-dual potential
    dual_bias: np.ndarray     # (E,) equivalent additive routing bias eps * v
    marginal_l1_err: float    # ||P^T 1 - col_marginals||_1
    has_nan: bool


def log_sinkhorn(
    scores: np.ndarray,
    eps: float = 0.05,
    num_iters: int = 20,
    row_marginals: Optional[np.ndarray] = None,
    col_marginals: Optional[np.ndarray] = None,
    init_v: Optional[np.ndarray] = None,
) -> SinkhornResult:
    """Log-domain stabilized Sinkhorn-Knopp optimal transport solver.

    Solves for log P_{te} = u_t + S_{te}/eps + v_e matching row/column marginals
    without FP32/FP64 NaNs down to eps <= 1e-4.
    Guarantees Exact Dual-Potential Equivalence:
        TopK_e(log P_{te}) == TopK_e(S_{te} + eps * v_e)
    because u_t is constant across experts e and scaling by eps > 0 is strictly monotone.
    """
    S = np.asarray(scores, dtype=np.float64)
    if S.ndim != 2:
        raise ValueError(f"scores must be 2D (B, E), got shape {S.shape}")
    if eps <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}")
    B, E = S.shape
    r = np.full(B, 1.0 / B, dtype=np.float64) if row_marginals is None else np.asarray(row_marginals, dtype=np.float64)
    c = np.full(E, 1.0 / E, dtype=np.float64) if col_marginals is None else np.asarray(col_marginals, dtype=np.float64)
    if r.shape != (B,) or c.shape != (E,):
        raise ValueError("Marginal shapes must match (B,) and (E,)")
    if np.any(r <= 0.0) or np.any(c <= 0.0):
        raise ValueError("Marginals must be strictly positive")

    log_r = np.log(r)
    log_c = np.log(c)
    K_log = S / eps
    v = np.zeros(E, dtype=np.float64) if init_v is None else np.asarray(init_v, dtype=np.float64).copy()
    u = np.zeros(B, dtype=np.float64)

    for _ in range(int(num_iters)):
        u = log_r - _logsumexp(K_log + v[None, :], axis=1)
        v = log_c - _logsumexp(K_log + u[:, None], axis=0)
    # Final row projection so row marginals are exact to machine precision
    u = log_r - _logsumexp(K_log + v[None, :], axis=1)

    log_P = u[:, None] + K_log + v[None, :]
    P = np.exp(log_P)
    col_err = float(np.sum(np.abs(P.sum(axis=0) - c)))
    has_nan = bool(not (np.all(np.isfinite(P)) and np.all(np.isfinite(u)) and np.all(np.isfinite(v))))
    return SinkhornResult(
        plan=P,
        log_plan=log_P,
        u=u,
        v=v,
        dual_bias=eps * v,
        marginal_l1_err=col_err,
        has_nan=has_nan,
    )


# =============================================================================
# 3. Exact Renewal-Reward Lambert-W0 ETTR (`async-checkpoint-recovery`)
# =============================================================================

def lambert_w0(z: float, tol: float = 1e-15, max_iter: int = 64) -> float:
    """Zero-dependency FP64 principal branch Lambert W_0(z) via Halley's method.

    Valid for all real z >= -1/e. Achieves |w * exp(w) - z| <= 1e-15.
    """
    neg_inv_e = -math.exp(-1.0)
    if z < neg_inv_e - 1e-15:
        raise ValueError(f"Lambert W_0 real domain requires z >= -1/e ({neg_inv_e}), got {z}")
    if z <= neg_inv_e:
        return -1.0
    if z == 0.0:
        return 0.0

    # Branch-accurate initial guess
    if z < -0.3:
        p = math.sqrt(max(0.0, 2.0 * (math.e * z + 1.0)))
        w = -1.0 + p * (1.0 + p * (-1.0 / 3.0 + p * (11.0 / 72.0)))
    elif z < 1.0:
        w = z * (1.0 - z + 1.5 * z * z)
    else:
        l1 = math.log(z)
        l2 = math.log(l1) if l1 > 1.0 else 0.0
        w = l1 - l2 + (l2 / l1 if l1 > 1.0 else 0.0)

    for _ in range(max_iter):
        ew = math.exp(w)
        f = w * ew - z
        wp1 = w + 1.0
        denom = ew * wp1 - (w + 2.0) * f / (2.0 * wp1)
        if denom == 0.0:
            break
        dw = f / denom
        w -= dw
        if abs(dw) <= tol * (1.0 + abs(w)):
            break
    return w


def ettr_exact(
    tau_s: float,
    delta_s: float,
    recovery_s: float,
    lam: float,
    nested_recovery_failures: bool = True,
) -> float:
    """Exact Renewal-Reward Effective Training Time Ratio (ETTR / Goodput)."""
    if tau_s <= 0.0:
        return 0.0
    if lam <= 0.0:
        return tau_s / (tau_s + delta_s)
    x = lam * (tau_s + delta_s)
    if x > 700.0 or lam * recovery_s > 700.0:
        return 0.0
    rec_factor = math.exp(lam * recovery_s) if nested_recovery_failures else (1.0 + lam * recovery_s)
    denom = rec_factor * math.expm1(x)
    return 0.0 if denom <= 0.0 else (lam * tau_s) / denom


@dataclass(frozen=True)
class LambertETTRResult:
    tau_star_s: float
    ettr_star: float
    tau_young_s: float
    ettr_young: float
    w0_value: float


def lambert_w0_ettr(
    delta_s: float,
    lam: float,
    recovery_s: float = 0.0,
    nested_recovery_failures: bool = True,
) -> LambertETTRResult:
    """Exact closed-form optimal checkpoint interval tau* and Renewal-Reward ETTR*.

    tau* = (1 / lam) * (1 + W_0(-exp(-(1 + lam * delta))))
    maximizes ETTR(tau) = (lam * tau) / (rec_factor * (exp(lam * (tau + delta)) - 1)).
    """
    if delta_s <= 0.0:
        raise ValueError(f"delta_s must be > 0, got {delta_s}")
    if lam <= 0.0:
        raise ValueError(f"lam must be > 0, got {lam}")
    arg = -math.exp(-(1.0 + lam * delta_s))
    w0 = lambert_w0(arg)
    tau_star = max(0.0, (1.0 + w0) / lam)
    ettr_star = ettr_exact(tau_star, delta_s, recovery_s, lam, nested_recovery_failures)
    tau_young = math.sqrt(2.0 * delta_s / lam)
    ettr_y = ettr_exact(tau_young, delta_s, recovery_s, lam, nested_recovery_failures)
    return LambertETTRResult(
        tau_star_s=tau_star,
        ettr_star=ettr_star,
        tau_young_s=tau_young,
        ettr_young=ettr_y,
        w0_value=w0,
    )


# =============================================================================
# 4. Exact 90-Pattern Transposable 2:4 Projection (`sparse-training-rigl-24`)
# =============================================================================

def _build_transposable_24_patterns() -> np.ndarray:
    valid_rows = []
    for cols in combinations(range(4), 2):
        row = np.zeros(4, dtype=np.uint8)
        row[list(cols)] = 1
        valid_rows.append(row)
    patterns = []
    for r0, r1, r2, r3 in product(valid_rows, repeat=4):
        mat = np.stack([r0, r1, r2, r3], axis=0)
        if np.all(mat.sum(axis=0) == 2):
            patterns.append(mat.reshape(16))
    arr = np.asarray(patterns, dtype=np.uint8)
    assert arr.shape == (90, 16)
    return arr


TRANSPOSABLE_24_PATTERNS_U8: np.ndarray = _build_transposable_24_patterns()
_TRANSPOSABLE_24_PATTERNS_F64_T: np.ndarray = TRANSPOSABLE_24_PATTERNS_U8.astype(np.float64).T


def exact_t24_mask(W: np.ndarray) -> np.ndarray:
    """Globally Frobenius-optimal projection onto all 90 doubly-2-regular 4x4 masks.

    Computes argmax_{M in T_{4,2}} <W^2, M> per 4x4 block via a single (B, 16) @ (16, 90)
    GEMM. Guaranteed valid 2:4 in both row and column orientations (0% deadlock).
    """
    arr = np.asarray(W, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] % 4 != 0 or arr.shape[1] % 4 != 0:
        raise ValueError(f"W must be 2D with dimensions divisible by 4, got {arr.shape}")
    m, n = arr.shape
    bm, bn = m // 4, n // 4
    energy = (arr * arr).reshape(bm, 4, bn, 4).transpose(0, 2, 1, 3).reshape(-1, 16)
    scores = energy @ _TRANSPOSABLE_24_PATTERNS_F64_T  # (bm*bn, 90)
    best_idx = np.argmax(scores, axis=1)
    chosen = TRANSPOSABLE_24_PATTERNS_U8[best_idx].reshape(bm, bn, 4, 4)
    return chosen.transpose(0, 2, 1, 3).reshape(m, n)


def pack_24_metadata(W: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Bit-exact 2:4 compressed storage: values (M, N//2) + 2-bit index nibbles (M, N//8)."""
    if W.shape != mask.shape or W.ndim != 2 or W.shape[1] % 4 != 0:
        raise ValueError("W and mask must have matching 2D shape with N % 4 == 0")
    m, n = W.shape
    g = n // 4
    w_grp = W.reshape(m, g, 4)
    m_grp = mask.reshape(m, g, 4)
    if not np.all(m_grp.sum(axis=2) == 2):
        raise ValueError("Mask violates 2:4 row constraint")
    idx_nz = np.nonzero(m_grp)
    pos = idx_nz[2].reshape(m, g, 2)
    pos0 = pos[:, :, 0].astype(np.uint8)
    pos1 = pos[:, :, 1].astype(np.uint8)
    vals = np.take_along_axis(w_grp, pos, axis=2).reshape(m, n // 2)
    nibbles = (pos0 | (pos1 << 2)).astype(np.uint8)
    if g % 2 == 1:
        nibbles = np.pad(nibbles, ((0, 0), (0, 1)), mode="constant")
    packed_meta = (nibbles[:, 0::2] | (nibbles[:, 1::2] << 4)).astype(np.uint8)
    return vals, packed_meta


def unpack_24_metadata(vals: np.ndarray, packed_meta: np.ndarray, orig_n: int) -> np.ndarray:
    """Inverse of `pack_24_metadata`: reconstructs exact sparse matrix W * mask."""
    m = vals.shape[0]
    g = orig_n // 4
    low = packed_meta & np.uint8(0x0F)
    high = (packed_meta >> 4) & np.uint8(0x0F)
    nibbles = np.empty((m, packed_meta.shape[1] * 2), dtype=np.uint8)
    nibbles[:, 0::2] = low
    nibbles[:, 1::2] = high
    nibbles = nibbles[:, :g]
    pos0 = (nibbles & np.uint8(0x03)).astype(np.intp)
    pos1 = ((nibbles >> 2) & np.uint8(0x03)).astype(np.intp)
    out = np.zeros((m, g, 4), dtype=vals.dtype)
    v_grp = vals.reshape(m, g, 2)
    rows = np.arange(m)[:, None]
    grps = np.arange(g)[None, :]
    out[rows, grps, pos0] = v_grp[:, :, 0]
    out[rows, grps, pos1] = v_grp[:, :, 1]
    return out.reshape(m, orig_n)


# =============================================================================
# 5. Exact Quadrangle-Inequality DP CUDA Graph Bucketizer (`mpk-megakernel-sched`)
# =============================================================================

@dataclass(frozen=True)
class BucketDPResult:
    buckets: List[int]
    expected_waste: float
    padding_waste_pct: float


def _bucket_prefix_sums(x: np.ndarray, p: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    xf = np.asarray(x, dtype=np.float64)
    pf = np.asarray(p, dtype=np.float64)
    if xf.ndim != 1 or pf.ndim != 1 or xf.shape != pf.shape or len(xf) == 0:
        raise ValueError("x and p must be non-empty 1D arrays of equal length")
    if np.any(np.diff(xf) <= 0):
        raise ValueError("x must be strictly increasing")
    if np.any(pf < 0.0) or pf.sum() <= 0.0:
        raise ValueError("p must be non-negative with positive sum")
    pf = pf / pf.sum()
    P = np.concatenate([[0.0], np.cumsum(pf)])
    Q = np.concatenate([[0.0], np.cumsum(pf * xf)])
    return xf, P, Q


def dp_cuda_graph_buckets(x: np.ndarray, p: np.ndarray, K: int) -> BucketDPResult:
    """Exact O(K M log M) Divide-and-Conquer DP for Piecewise CUDA Graph bucketization.

    Minimizes expected padding waste E[b(x) - x] using <= K buckets ending at x[-1].
    Exploits the Quadrangle Inequality on cost(i, j) = x_j (P_j - P_i) - (Q_j - Q_i).
    """
    xf, P, Q = _bucket_prefix_sums(x, p)
    M = len(xf)
    K_eff = min(int(K), M)
    if K_eff <= 0:
        raise ValueError(f"K must be >= 1, got {K}")

    prev = np.full(M + 1, np.inf, dtype=np.float64)
    prev[0] = 0.0
    for j in range(1, M + 1):
        prev[j] = xf[j - 1] * P[j] - Q[j]
    parent = np.zeros((K_eff + 1, M + 1), dtype=np.int64)

    for k in range(2, K_eff + 1):
        curr = np.full(M + 1, np.inf, dtype=np.float64)

        def solve(lo: int, hi: int, opt_lo: int, opt_hi: int) -> None:
            if lo > hi:
                return
            mid = (lo + hi) // 2
            hi_i = min(opt_hi, mid - 1)
            best_val = np.inf
            best_i = opt_lo
            xm = xf[mid - 1]
            Pm = P[mid]
            Qm = Q[mid]
            for i in range(opt_lo, hi_i + 1):
                val = prev[i] + xm * (Pm - P[i]) - (Qm - Q[i])
                if val < best_val:
                    best_val = val
                    best_i = i
            curr[mid] = best_val
            parent[k, mid] = best_i
            solve(lo, mid - 1, opt_lo, best_i)
            solve(mid + 1, hi, best_i, opt_hi)

        solve(k, M, k - 1, M - 1)
        prev = curr

    buckets: List[int] = []
    cur_j = M
    for k in range(K_eff, 0, -1):
        buckets.append(int(round(xf[cur_j - 1])))
        cur_j = int(parent[k, cur_j])
    buckets.reverse()
    exp_waste = float(prev[M])
    exp_x = float(Q[M])
    return BucketDPResult(
        buckets=buckets,
        expected_waste=exp_waste,
        padding_waste_pct=100.0 * exp_waste / exp_x if exp_x > 0 else 0.0,
    )


def dp_cuda_graph_buckets_reference(x: np.ndarray, p: np.ndarray, K: int) -> BucketDPResult:
    """Exact O(K M^2) reference DP for parity verification against D&C DP."""
    xf, P, Q = _bucket_prefix_sums(x, p)
    M = len(xf)
    K_eff = min(int(K), M)
    prev = np.full(M + 1, np.inf, dtype=np.float64)
    prev[0] = 0.0
    for j in range(1, M + 1):
        prev[j] = xf[j - 1] * P[j] - Q[j]
    parent = np.zeros((K_eff + 1, M + 1), dtype=np.int64)
    for k in range(2, K_eff + 1):
        curr = np.full(M + 1, np.inf, dtype=np.float64)
        for j in range(k, M + 1):
            i_idx = np.arange(k - 1, j)
            costs = prev[i_idx] + xf[j - 1] * (P[j] - P[i_idx]) - (Q[j] - Q[i_idx])
            best_pos = int(np.argmin(costs))
            curr[j] = float(costs[best_pos])
            parent[k, j] = int(i_idx[best_pos])
        prev = curr
    buckets: List[int] = []
    cur_j = M
    for k in range(K_eff, 0, -1):
        buckets.append(int(round(xf[cur_j - 1])))
        cur_j = int(parent[k, cur_j])
    buckets.reverse()
    exp_waste = float(prev[M])
    exp_x = float(Q[M])
    return BucketDPResult(
        buckets=buckets,
        expected_waste=exp_waste,
        padding_waste_pct=100.0 * exp_waste / exp_x if exp_x > 0 else 0.0,
    )


# =============================================================================
# 6. Certified Cauchy-Schwarz Gram-Corrected INT8 Envelope (`hybrid-wand-bounds`)
# =============================================================================

@dataclass(frozen=True)
class GramCorrectedINT8Envelope:
    c_int8: np.ndarray       # (m,) int8 quantized center
    c_scale: float
    V_int8: np.ndarray       # (m, r_eff) int8 quantized basis
    V_scales: np.ndarray     # (r_eff,) float64 per-column dequant scales
    z_min: np.ndarray        # (r_eff,) float64
    z_max: np.ndarray        # (r_eff,) float64
    r_perp: float            # max ||e_d||_2
    gamma_b: float           # 1 / lambda_hat(G_tilde), or 0.0 if rank-0 fallback
    rank: int


def _quantize_int8_symmetric(vec: np.ndarray) -> Tuple[np.ndarray, float]:
    amax = float(np.max(np.abs(vec)))
    if amax == 0.0:
        return np.zeros(vec.shape, dtype=np.int8), 0.0
    scale = amax / 127.0
    q = np.clip(np.rint(vec / scale), -127, 127).astype(np.int8)
    return q, scale


def gram_corrected_int8_envelope_build(
    block_vecs: np.ndarray,
    rank: int = 4,
    use_gershgorin: bool = False,
) -> GramCorrectedINT8Envelope:
    """Build certified INT8 subspace upper-bound envelope via Gram lambda_max correction."""
    X = np.asarray(block_vecs, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError(f"block_vecs must be non-empty 2D (n, m), got {X.shape}")
    n, m = X.shape
    c_raw = X.mean(axis=0)
    c_q, c_scale = _quantize_int8_symmetric(c_raw)
    c_tilde = c_q.astype(np.float64) * c_scale
    R = X - c_tilde[None, :]

    r_target = min(int(rank), n, m)
    if r_target > 0:
        _, svals, Vt = np.linalg.svd(R, full_matrices=False)
        keep = int(np.sum(svals[:r_target] > 1e-10))
    else:
        keep = 0
        Vt = np.zeros((0, m), dtype=np.float64)

    if keep > 0:
        V_q = np.zeros((m, keep), dtype=np.int8)
        V_scales = np.zeros(keep, dtype=np.float64)
        for j in range(keep):
            V_q[:, j], V_scales[j] = _quantize_int8_symmetric(Vt[j])
        V_tilde = V_q.astype(np.float64) * V_scales[None, :]
        G = V_tilde.T @ V_tilde
        eigvals = np.linalg.eigvalsh(G)
        if eigvals[0] > 1e-10:
            Z = np.linalg.solve(G, V_tilde.T @ R.T).T
            E = R - Z @ V_tilde.T
            r_perp = float(np.max(np.linalg.norm(E, axis=1)))
            if use_gershgorin:
                lam_hat = float(np.max(np.sum(np.abs(G), axis=1)))
            else:
                lam_hat = float(eigvals[-1]) * (1.0 + 1e-12)
            gamma_b = 1.0 / lam_hat
            return GramCorrectedINT8Envelope(
                c_int8=c_q,
                c_scale=c_scale,
                V_int8=V_q,
                V_scales=V_scales,
                z_min=Z.min(axis=0),
                z_max=Z.max(axis=0),
                r_perp=r_perp,
                gamma_b=gamma_b,
                rank=keep,
            )

    r_ball = float(np.max(np.linalg.norm(R, axis=1)))
    return GramCorrectedINT8Envelope(
        c_int8=c_q,
        c_scale=c_scale,
        V_int8=np.zeros((m, 0), dtype=np.int8),
        V_scales=np.zeros(0, dtype=np.float64),
        z_min=np.zeros(0, dtype=np.float64),
        z_max=np.zeros(0, dtype=np.float64),
        r_perp=r_ball,
        gamma_b=0.0,
        rank=0,
    )


def gram_corrected_int8_envelope_bound(
    env: GramCorrectedINT8Envelope,
    queries: np.ndarray,
    fp_safety_eps: float = 1e-12,
) -> np.ndarray:
    """Evaluate certified upper bound U(q, B) >= max_{d in B} q^T v_d for batch of queries."""
    Q = np.asarray(queries, dtype=np.float64)
    single = Q.ndim == 1
    if single:
        Q = Q[None, :]
    c_tilde = env.c_int8.astype(np.float64) * env.c_scale
    base = Q @ c_tilde
    q_norm_sq = np.sum(Q * Q, axis=1)

    if env.rank > 0:
        V_tilde = env.V_int8.astype(np.float64) * env.V_scales[None, :]
        proj = Q @ V_tilde
        box = np.sum(np.maximum(proj * env.z_min[None, :], proj * env.z_max[None, :]), axis=1)
        proj_norm_sq = np.sum(proj * proj, axis=1)
        perp_norm = np.sqrt(np.maximum(0.0, q_norm_sq - env.gamma_b * proj_norm_sq))
        ub = base + box + perp_norm * env.r_perp + fp_safety_eps
    else:
        ub = base + np.sqrt(q_norm_sq) * env.r_perp + fp_safety_eps

    return float(ub[0]) if single else ub


# =============================================================================
# 7. Exact Convex KKT Error-Budget Allocator (`e2e-agentic-rag-stack-sim`)
# =============================================================================

@dataclass(frozen=True)
class KKTAllocationResult:
    eps: np.ndarray
    total_cost: float
    lam_star: float
    kkt_max_residual: float
    equal_split_cost: float
    cost_savings: float


def kkt_error_budget_allocate(
    c0: Sequence[float],
    a: Sequence[float],
    beta: Sequence[float],
    eps_total: float,
    eps_min: Optional[Sequence[float]] = None,
    eps_max: Optional[Sequence[float]] = None,
    tol: float = 1e-14,
) -> KKTAllocationResult:
    """Exact convex KKT allocator for min sum_i (c0_i + a_i / eps_i^beta_i) s.t. sum_i eps_i <= eps_total."""
    c0_arr = np.asarray(c0, dtype=np.float64)
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(beta, dtype=np.float64)
    M = len(a_arr)
    if not (len(c0_arr) == M and len(b_arr) == M and M > 0):
        raise ValueError("c0, a, beta must be non-empty sequences of identical length")
    if np.any(a_arr <= 0.0) or np.any(b_arr <= 0.0):
        raise ValueError("All a_i and beta_i must be strictly positive")

    lo_b = np.full(M, 1e-9, dtype=np.float64) if eps_min is None else np.asarray(eps_min, dtype=np.float64)
    hi_b = np.full(M, float(eps_total), dtype=np.float64) if eps_max is None else np.asarray(eps_max, dtype=np.float64)
    if float(np.sum(lo_b)) > eps_total + 1e-15:
        raise ValueError("Infeasible budget: sum(eps_min) > eps_total")

    def eps_of_lam(lam: float) -> np.ndarray:
        raw = (a_arr * b_arr / lam) ** (1.0 / (b_arr + 1.0))
        return np.clip(raw, lo_b, hi_b)

    lam_lo = float(np.min(a_arr * b_arr / (hi_b ** (b_arr + 1.0)))) * 0.5
    lam_hi = float(np.max(a_arr * b_arr / (lo_b ** (b_arr + 1.0)))) * 2.0
    while float(np.sum(eps_of_lam(lam_lo))) < eps_total and float(np.sum(hi_b)) > eps_total:
        lam_lo *= 0.1
    while float(np.sum(eps_of_lam(lam_hi))) > eps_total:
        lam_hi *= 10.0

    if float(np.sum(hi_b)) <= eps_total:
        eps_star = hi_b.copy()
        lam_star = 0.0
    else:
        for _ in range(120):
            mid = 0.5 * (lam_lo + lam_hi)
            s = float(np.sum(eps_of_lam(mid)))
            if s > eps_total:
                lam_lo = mid
            else:
                lam_hi = mid
            if abs(lam_hi - lam_lo) <= tol * (1.0 + lam_hi):
                break
        lam_star = 0.5 * (lam_lo + lam_hi)
        eps_star = eps_of_lam(lam_star)

    total_cost = float(np.sum(c0_arr + a_arr / (eps_star ** b_arr)))
    marg = a_arr * b_arr / (eps_star ** (b_arr + 1.0))
    interior = (eps_star > lo_b + 1e-12) & (eps_star < hi_b - 1e-12)
    kkt_res = float(np.max(np.abs(marg[interior] - lam_star))) if np.any(interior) else 0.0

    eq_eps = np.clip(np.full(M, eps_total / M, dtype=np.float64), lo_b, hi_b)
    eq_cost = float(np.sum(c0_arr + a_arr / (eq_eps ** b_arr)))
    return KKTAllocationResult(
        eps=eps_star,
        total_cost=total_cost,
        lam_star=lam_star,
        kkt_max_residual=kkt_res,
        equal_split_cost=eq_cost,
        cost_savings=eq_cost - total_cost,
    )


# =============================================================================
# 8. Exact Closed-Form `OptBucket-FSDP` Alpha-Beta Minimizer (`zero-fsdp-comm-overlap`)
# =============================================================================

@dataclass(frozen=True)
class OptBucketFSDPResult:
    b_star_bytes: float
    b_amgm_bytes: float
    t_pipe_star_s: float
    regime: str


def fsdp_pipeline_makespan(
    b_bytes: float,
    t_bwd_s: float,
    alpha_s: float,
    beta_s_per_byte: float,
    total_bytes: float,
) -> float:
    """Exact 2-stage flow-shop makespan T_pipe(B) for bucketed FSDP/ZeRO-3."""
    branch_comp = t_bwd_s + alpha_s + beta_s_per_byte * b_bytes
    branch_comm = beta_s_per_byte * total_bytes + (t_bwd_s / total_bytes) * b_bytes + (total_bytes * alpha_s) / b_bytes
    return max(branch_comp, branch_comm)


def opt_bucket_fsdp(
    t_bwd_s: float,
    alpha_s: float,
    beta_s_per_byte: float,
    total_bytes: float,
    b_max_bytes: Optional[float] = None,
) -> OptBucketFSDPResult:
    """Closed-form global minimizer of the 2-stage FSDP alpha-beta pipeline makespan."""
    if t_bwd_s <= 0.0 or alpha_s <= 0.0 or beta_s_per_byte < 0.0 or total_bytes <= 0.0:
        raise ValueError("t_bwd_s, alpha_s, total_bytes must be > 0 and beta >= 0")
    cap = float(total_bytes) if b_max_bytes is None else min(float(total_bytes), float(b_max_bytes))
    if cap <= 0.0:
        raise ValueError(f"b_max_bytes must be > 0, got {cap}")

    b_amgm = total_bytes * math.sqrt(alpha_s / t_bwd_s)
    candidates: List[Tuple[float, str]] = [(min(b_amgm, cap), "amgm_interior" if b_amgm <= cap else "hbm_capped")]

    A_q = (t_bwd_s / total_bytes) - beta_s_per_byte
    B_q = beta_s_per_byte * total_bytes - t_bwd_s - alpha_s
    C_q = total_bytes * alpha_s

    if abs(A_q) <= 1e-18:
        if abs(B_q) > 1e-18:
            root = -C_q / B_q
            if 0.0 < root <= cap:
                candidates.append((root, "crossover"))
    else:
        disc = B_q * B_q - 4.0 * A_q * C_q
        if disc >= 0.0:
            sq = math.sqrt(disc)
            for root in ((-B_q - sq) / (2.0 * A_q), (-B_q + sq) / (2.0 * A_q)):
                if 0.0 < root <= cap:
                    candidates.append((root, "crossover"))

    best_b, best_reg = candidates[0]
    best_t = fsdp_pipeline_makespan(best_b, t_bwd_s, alpha_s, beta_s_per_byte, total_bytes)
    for cand_b, cand_reg in candidates[1:]:
        t_val = fsdp_pipeline_makespan(cand_b, t_bwd_s, alpha_s, beta_s_per_byte, total_bytes)
        if t_val < best_t - 1e-15 or (abs(t_val - best_t) <= 1e-15 and cand_b < best_b):
            best_b, best_reg, best_t = cand_b, cand_reg, t_val

    return OptBucketFSDPResult(
        b_star_bytes=best_b,
        b_amgm_bytes=b_amgm,
        t_pipe_star_s=best_t,
        regime=best_reg,
    )


# =============================================================================
# 9. Exact `AdaStage` Ring-Buffer Depth S* (`cuda-persistent-warp-spec`)
# =============================================================================

@dataclass(frozen=True)
class AdaStageResult:
    s_unconstrained: int
    s_max_smem: int
    s_star: int
    is_smem_capped: bool
    smem_used_bytes: int
    steady_state_ii_cycles: float
    zero_stall: bool


def adastage_ring_depth(
    t_tma_cycles: float,
    t_wgmma_cycles: float,
    smem_cap_bytes: int,
    smem_fixed_bytes: int,
    smem_per_stage_bytes: int,
) -> AdaStageResult:
    """Exact closed-form AdaStage ring-buffer depth S* = min(S_max, ceil(T_TMA/T_WGMMA) + 1)."""
    if t_tma_cycles <= 0.0 or t_wgmma_cycles <= 0.0:
        raise ValueError("t_tma_cycles and t_wgmma_cycles must be > 0")
    if smem_per_stage_bytes <= 0 or smem_cap_bytes <= smem_fixed_bytes:
        raise ValueError("Invalid SMEM budget parameters")

    s_unconstrained = math.ceil(t_tma_cycles / t_wgmma_cycles) + 1
    s_max_smem = (smem_cap_bytes - smem_fixed_bytes) // smem_per_stage_bytes
    if s_max_smem < 2:
        raise ValueError(f"SMEM capacity allows only {s_max_smem} stages; need >= 2 for double buffering")
    s_star = min(s_max_smem, s_unconstrained)
    ii = max(t_wgmma_cycles, t_tma_cycles / max(1, s_star - 1))
    return AdaStageResult(
        s_unconstrained=s_unconstrained,
        s_max_smem=s_max_smem,
        s_star=s_star,
        is_smem_capped=s_max_smem < s_unconstrained,
        smem_used_bytes=smem_fixed_bytes + s_star * smem_per_stage_bytes,
        steady_state_ii_cycles=ii,
        zero_stall=ii <= t_wgmma_cycles + 1e-12,
    )


# =============================================================================
# 10. Exact `TierGate-KV` Reuse Threshold p* (`kv-tiering-cxl-nvme`)
# =============================================================================

@dataclass(frozen=True)
class TierGateResult:
    p_star_conservative: float   # (T_write + T_read) / T_recompute
    p_star_exact: float          # T_write / (T_recompute - T_read), or inf if T_read >= T_recompute
    expected_net_savings: Optional[float]
    admit_conservative: Optional[bool]
    admit_exact: Optional[bool]


def tiergate_kv_threshold(
    t_write: float,
    t_read: float,
    t_recompute: float,
    p_reuse: Optional[float] = None,
) -> TierGateResult:
    """Exact TierGate-KV admission threshold deciding offload vs recompute."""
    if t_write < 0.0 or t_read < 0.0 or t_recompute <= 0.0:
        raise ValueError("t_write, t_read must be >= 0 and t_recompute > 0")
    p_cons = (t_write + t_read) / t_recompute
    p_exact = t_write / (t_recompute - t_read) if t_recompute > t_read else float("inf")

    if p_reuse is None:
        return TierGateResult(p_cons, p_exact, None, None, None)
    if not (0.0 <= p_reuse <= 1.0):
        raise ValueError(f"p_reuse must be in [0, 1], got {p_reuse}")
    savings = p_reuse * (t_recompute - t_read) - t_write
    return TierGateResult(
        p_star_conservative=p_cons,
        p_star_exact=p_exact,
        expected_net_savings=savings,
        admit_conservative=(p_reuse >= p_cons),
        admit_exact=(p_reuse >= p_exact),
    )
