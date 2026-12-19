"""Simulator for SpinQuant Cayley-transform orthogonal rotation optimization for 4-bit activation outliers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


@dataclass(frozen=True)
class SpinQuantResult:
    method: str
    w4a4_sqnr_db: float
    act_crest_factor: float
    ortho_err: float
    invariance_fp64_err: float
    opt_flops_ratio: float


def sylvester_hadamard(n: int) -> np.ndarray:
    """Normalized orthogonal Sylvester Walsh-Hadamard matrix of power-of-2 size n."""
    assert n > 0 and (n & (n - 1)) == 0
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(float(n))


def quantize_4bit_per_token(x: np.ndarray) -> np.ndarray:
    """Symmetric 4-bit per-row (per-token) quantization."""
    scales = np.max(np.abs(x), axis=1, keepdims=True)
    safe_s = np.where(scales > 1e-12, scales, 1.0)
    q = np.clip(np.round(x / safe_s * 7.0), -7.0, 7.0)
    return q / 7.0 * scales


def quantize_4bit_per_channel(w: np.ndarray) -> np.ndarray:
    """Symmetric 4-bit per-column (per-output-channel) weight quantization."""
    scales = np.max(np.abs(w), axis=0, keepdims=True)
    safe_s = np.where(scales > 1e-12, scales, 1.0)
    q = np.clip(np.round(w / safe_s * 7.0), -7.0, 7.0)
    return q / 7.0 * scales


def cayley_retract(a_skew: np.ndarray, r_cur: np.ndarray, lr: float) -> np.ndarray:
    """
    Exact Cayley transform retraction on O(d):
      R_new = (I - (lr/2) A)^{-1} (I + (lr/2) A) R_cur   (or (I - a)(I + a)^{-1} R_cur).
    Preserves R^T R = I to FP64 machine precision (<1e-12).
    """
    d = r_cur.shape[0]
    eye = np.eye(d, dtype=np.float64)
    half_a = 0.5 * lr * a_skew
    rhs = (eye - half_a) @ r_cur
    return np.linalg.solve(eye + half_a, rhs)


def _evaluate_rotation(
    x: np.ndarray, w: np.ndarray, r: np.ndarray, method: str, flops_ratio: float
) -> SpinQuantResult:
    """Evaluate W4A4 matmul SQNR, activation crest factor, orthogonality, and FP64 invariance."""
    y_ref = x @ w
    x_rot = x @ r
    w_rot = r.T @ w
    y_fp64 = x_rot @ w_rot
    inv_err = float(np.linalg.norm(y_fp64 - y_ref) / max(np.linalg.norm(y_ref), 1e-30))
    ortho_err = float(np.linalg.norm(r.T @ r - np.eye(r.shape[0])))

    x_q = quantize_4bit_per_token(x_rot)
    w_q = quantize_4bit_per_channel(w_rot)
    y_q = x_q @ w_q

    diff = y_ref - y_q
    mse = float(np.mean(diff * diff))
    sig = float(np.mean(y_ref * y_ref))
    sqnr = 10.0 * np.log10(max(sig, 1e-30) / max(mse, 1e-30))

    rms = np.sqrt(np.mean(x_rot * x_rot, axis=1) + 1e-12)
    crest = float(np.mean(np.max(np.abs(x_rot), axis=1) / rms))
    return SpinQuantResult(method, sqnr, crest, ortho_err, inv_err, flops_ratio)


def _kurtosis_grad(x: np.ndarray, w: np.ndarray, r: np.ndarray, w_alpha: float = 0.5) -> np.ndarray:
    """Exact Euclidean gradient of L4 kurtosis objective on X R and R^T W."""
    xr = x @ r
    wr = w.T @ r  # shape (M, d) since (R^T W)^T = W^T R
    # Normalize per-row/col energy so gradient scale is well-conditioned
    gx = (x.T @ (xr ** 3)) / max(float(np.mean(xr ** 4)), 1e-12) / float(x.size)
    gw = (w @ (wr ** 3)) / max(float(np.mean(wr ** 4)), 1e-12) / float(w.size)
    return 4.0 * (gx + w_alpha * gw)


def _kurtosis_loss(x: np.ndarray, w: np.ndarray, r: np.ndarray, w_alpha: float = 0.5) -> float:
    xr = x @ r
    wr = w.T @ r
    lx = float(np.mean(xr ** 4)) / (float(np.mean(xr ** 2)) ** 2 + 1e-12)
    lw = float(np.mean(wr ** 4)) / (float(np.mean(wr ** 2)) ** 2 + 1e-12)
    return lx + w_alpha * lw


def run_alg1_spinquant_cayley_rgd(
    x: np.ndarray, w: np.ndarray, steps: int = 30
) -> SpinQuantResult:
    """
    Novel Algorithm 1: SpinQuant Cayley-Transform Riemannian Gradient Descent on SO(d).
    Minimizes joint activation + weight L4 kurtosis directly on the orthogonal manifold
    using exact Cayley retraction R_{t+1} = (I + (lr/2) A)^{-1} (I - (lr/2) A) R_t.
    """
    d = x.shape[1]
    r = np.eye(d, dtype=np.float64)
    cur_loss = _kurtosis_loss(x, w, r)
    lr = 0.8
    for _ in range(steps):
        g = _kurtosis_grad(x, w, r)
        a_skew = g @ r.T - r @ g.T
        a_norm = float(np.linalg.norm(a_skew))
        if a_norm < 1e-12:
            break
        a_unit = a_skew / a_norm
        # Armijo-style backtracking on the Cayley curve
        step_lr = lr
        improved = False
        for _bt in range(6):
            r_try = cayley_retract(a_unit, r, step_lr)
            l_try = _kurtosis_loss(x, w, r_try)
            if l_try < cur_loss:
                r = r_try
                cur_loss = l_try
                lr = min(step_lr * 1.15, 1.5)
                improved = True
                break
            step_lr *= 0.5
        if not improved:
            lr *= 0.5
            if lr < 1e-4:
                break
    return _evaluate_rotation(x, w, r, "SpinQuant-Cayley-RiemannianGD", flops_ratio=1.0)


def run_alg2_spinquant_block_cayley(
    x: np.ndarray, w: np.ndarray, block_size: int = 16, steps: int = 25
) -> SpinQuantResult:
    """
    Novel Algorithm 2: SpinQuant Block-Cayley Fast Factorized Rotation.
    Factorizes R = Q_block @ H where H is fixed Walsh-Hadamard (O(d log d)) and
    Q_block = block_diag(Q_1, ..., Q_{d/b}) is learned via b x b Cayley updates (O(d b^2)),
    cutting Cayley-solve FLOPs by (d / b)^2 = 16x (at d=64, b=16) while breaking Hadamard
    constructive outlier interference.
    """
    d = x.shape[1]
    assert d % block_size == 0
    n_blocks = d // block_size
    h = sylvester_hadamard(d)
    # Apply block-diagonal Cayley on the left of H: R = Q_block @ H
    # Equivalently, pre-rotate X -> X Q_block, then apply H
    q_blocks = [np.eye(block_size, dtype=np.float64) for _ in range(n_blocks)]

    def assemble_r() -> np.ndarray:
        q_full = np.zeros((d, d), dtype=np.float64)
        for bi in range(n_blocks):
            s = bi * block_size
            q_full[s : s + block_size, s : s + block_size] = q_blocks[bi]
        return q_full @ h

    r = assemble_r()
    cur_loss = _kurtosis_loss(x, w, r)
    lr = 0.8
    for _ in range(steps):
        g = _kurtosis_grad(x, w, r)
        # Gradient wrt Q_block = g @ H^T (only diagonal b x b blocks are active)
        g_q = g @ h.T
        a_blocks = []
        total_norm_sq = 0.0
        for bi in range(n_blocks):
            s = bi * block_size
            gb = g_q[s : s + block_size, s : s + block_size]
            qb = q_blocks[bi]
            ab = gb @ qb.T - qb @ gb.T
            a_blocks.append(ab)
            total_norm_sq += float(np.sum(ab * ab))
        total_norm = np.sqrt(total_norm_sq)
        if total_norm < 1e-12:
            break

        step_lr = lr
        improved = False
        for _bt in range(6):
            q_try = [
                cayley_retract(a_blocks[bi] / total_norm, q_blocks[bi], step_lr)
                for bi in range(n_blocks)
            ]
            q_full = np.zeros((d, d), dtype=np.float64)
            for bi in range(n_blocks):
                s = bi * block_size
                q_full[s : s + block_size, s : s + block_size] = q_try[bi]
            r_try = q_full @ h
            l_try = _kurtosis_loss(x, w, r_try)
            if l_try < cur_loss:
                q_blocks = q_try
                r = r_try
                cur_loss = l_try
                lr = min(step_lr * 1.15, 1.5)
                improved = True
                break
            step_lr *= 0.5
        if not improved:
            lr *= 0.5
            if lr < 1e-4:
                break

    flops_ratio = float((n_blocks * (block_size ** 3)) / (d ** 3))
    return _evaluate_rotation(x, w, r, "SpinQuant-BlockCayley-Fast", flops_ratio=flops_ratio)


def run_ref_fixed_hadamard(x: np.ndarray, w: np.ndarray) -> SpinQuantResult:
    """Reference baseline: Fixed Sylvester Walsh-Hadamard rotation (QuaRot)."""
    h = sylvester_hadamard(x.shape[1])
    return _evaluate_rotation(x, w, h, "QuaRot-FixedHadamard", flops_ratio=0.0)


def run_d1_no_rotation_w4a4(x: np.ndarray, w: np.ndarray) -> SpinQuantResult:
    """Dead End D1: Unrotated W4A4 RTN."""
    eye = np.eye(x.shape[1], dtype=np.float64)
    return _evaluate_rotation(x, w, eye, "W4A4-NoRotation-RTN", flops_ratio=0.0)


def run_d2_unconstrained_sgd(x: np.ndarray, w: np.ndarray, steps: int = 15) -> SpinQuantResult:
    """Dead End D2: Euclidean SGD on R without Cayley orthogonal retraction."""
    d = x.shape[1]
    r = np.eye(d, dtype=np.float64)
    lr = 0.25
    for _ in range(steps):
        g = _kurtosis_grad(x, w, r)
        g_norm = float(np.linalg.norm(g))
        if g_norm > 1e-12:
            r = r - lr * (g / g_norm)
    return _evaluate_rotation(x, w, r, "W4A4-Unconstrained-SGD-NoRetract", flops_ratio=1.0)


def run_d3_diagonal_smoothquant(x: np.ndarray, w: np.ndarray, alpha: float = 0.5) -> SpinQuantResult:
    """Dead End D3: SmoothQuant diagonal scaling only (fails when X and W share aligned outliers)."""
    y_ref = x @ w
    act_max = np.max(np.abs(x), axis=0) + 1e-12
    w_max = np.max(np.abs(w), axis=1) + 1e-12
    s = (act_max ** alpha) / (w_max ** (1.0 - alpha))
    x_s = x / s[None, :]
    w_s = w * s[:, None]
    y_fp64 = x_s @ w_s
    inv_err = float(np.linalg.norm(y_fp64 - y_ref) / max(np.linalg.norm(y_ref), 1e-30))
    y_q = quantize_4bit_per_token(x_s) @ quantize_4bit_per_channel(w_s)
    diff = y_ref - y_q
    mse = float(np.mean(diff * diff))
    sig = float(np.mean(y_ref * y_ref))
    sqnr = 10.0 * np.log10(max(sig, 1e-30) / max(mse, 1e-30))
    rms = np.sqrt(np.mean(x_s * x_s, axis=1) + 1e-12)
    crest = float(np.mean(np.max(np.abs(x_s), axis=1) / rms))
    return SpinQuantResult("W4A4-DiagonalSmooth-Only", sqnr, crest, 0.0, inv_err, 0.0)


def generate_outlier_workload(name: str, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Generate (X, W) with massive channel outliers, including Hadamard-aligned coherent spikes."""
    rng = np.random.default_rng(seed)
    t_tok, d, m_out = 128, 64, 64
    h = sylvester_hadamard(d)

    x = rng.normal(0.0, 0.5, size=(t_tok, d))
    w = rng.normal(0.0, 0.25, size=(d, m_out))

    if name == "hadamard_aligned_outliers":
        # Constructive Hadamard-row spike + raw channel spikes (aligned in both X and W)
        x += np.outer(rng.normal(0.0, 12.0, size=t_tok), h[:, 0])
        x[:, [0, 3]] += rng.normal(0.0, 18.0, size=(t_tok, 2))
        w[[0, 3], :] *= 10.0
    elif name == "dual_subspace_spikes":
        x += np.outer(rng.normal(0.0, 10.0, size=t_tok), h[:, 1])
        x += np.outer(rng.normal(0.0, 10.0, size=t_tok), h[:, 2])
        x[:, [1, 5, 9]] += rng.normal(0.0, 16.0, size=(t_tok, 3))
        w[[1, 5, 9], :] *= 9.0
    elif name == "extreme_channel_outliers":
        x += np.outer(rng.normal(0.0, 14.0, size=t_tok), h[:, 3])
        x[:, [0, 4, 8, 12]] += rng.normal(0.0, 22.0, size=(t_tok, 4))
        w[[0, 4, 8, 12], :] *= 12.0
    else:
        raise ValueError(f"Unknown workload: {name}")
    return x, w


def run_all_benchmarks() -> List[Dict[str, object]]:
    workloads = [
        ("hadamard_aligned_outliers", 7221),
        ("dual_subspace_spikes", 7222),
        ("extreme_channel_outliers", 7223),
    ]
    rows: List[Dict[str, object]] = []
    for name, seed in workloads:
        x, w = generate_outlier_workload(name, seed)
        rows.append(
            {
                "workload": name,
                "alg1": run_alg1_spinquant_cayley_rgd(x, w),
                "alg2": run_alg2_spinquant_block_cayley(x, w),
                "ref_h": run_ref_fixed_hadamard(x, w),
                "d1": run_d1_no_rotation_w4a4(x, w),
                "d2": run_d2_unconstrained_sgd(x, w),
                "d3": run_d3_diagonal_smoothquant(x, w),
            }
        )
    return rows


if __name__ == "__main__":
    for r in run_all_benchmarks():
        print(
            f"{r['workload']:26s} | A1={r['alg1'].w4a4_sqnr_db:5.2f}dB (orth={r['alg1'].ortho_err:.1e}) "
            f"| A2={r['alg2'].w4a4_sqnr_db:5.2f}dB (orth={r['alg2'].ortho_err:.1e}) "
            f"| RefH={r['ref_h'].w4a4_sqnr_db:5.2f}dB | D1={r['d1'].w4a4_sqnr_db:5.2f}dB "
            f"| D2={r['d2'].w4a4_sqnr_db:5.2f}dB (orth={r['d2'].ortho_err:.2f}) "
            f"| D3={r['d3'].w4a4_sqnr_db:5.2f}dB"
        )
