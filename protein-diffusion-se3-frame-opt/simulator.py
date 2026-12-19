"""
Simulator & Kernel Reference for `protein-diffusion-se3-frame-opt/`
(Wave 48-49: Fused SE(3)-Equivariant Frame-Attention & Invariant-Point-Attention (IPA)
Kernels for De Novo Protein Backbone Diffusion Generation).

Implements:
  - Reference dense SE(3) Invariant Point Attention (IPA) in FP64
  - Novel Algorithm 1 (`Fused-FlashIPA-SRAM`): Exact norm-expanded online-softmax tiled IPA
    avoiding O(H * N^2 * P * 3) HBM pairwise displacement materialization
  - Novel Algorithm 2 (`LocalFrame-Cayley-BlockSparse-IPA`): Exact radius-graph sparse IPA
    with relative-frame caching and exact closed-form Cayley SO(3) retraction
  - Falsified Baseline 1 (`Unfused-Dense-IPA-HBM`): Materializing (H, N, N, P, 3) in HBM
  - Falsified Baseline 2 (`Naive-Euler-SO3-Update`): Unprojected R' = R + eta * Omega @ R
  - Falsified Baseline 3 (`FP16-Unscaled-Coord-IPA`): Uncentered FP16 norm expansion overflow
  - Hardware Roofline Model (NVIDIA B200 8 TB/s, 2250 TFLOP/s BF16; H100 SXM 3.35 TB/s, 989 TFLOP/s)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


def skew_symmetric(w: np.ndarray) -> np.ndarray:
    """Convert 3-vector(s) (..., 3) to skew-symmetric matrix (..., 3, 3) in so(3)."""
    wx, wy, wz = w[..., 0], w[..., 1], w[..., 2]
    zeros = np.zeros_like(wx)
    return np.stack(
        [
            np.stack([zeros, -wz, wy], axis=-1),
            np.stack([wz, zeros, -wx], axis=-1),
            np.stack([-wy, wx, zeros], axis=-1),
        ],
        axis=-2,
    )


def cayley_so3(w: np.ndarray) -> np.ndarray:
    """Exact closed-form Cayley retraction so(3) -> SO(3): (I + 0.5*W)(I - 0.5*W)^{-1}."""
    W = 0.5 * skew_symmetric(w)
    I = np.broadcast_to(np.eye(3, dtype=w.dtype), W.shape)
    return np.linalg.solve(I - W, I + W)


def random_so3(rng: np.random.Generator, shape: Tuple[int, ...]) -> np.ndarray:
    """Generate deterministic random SO(3) rotation matrices via Cayley map."""
    w = rng.standard_normal((*shape, 3))
    return cayley_so3(w)


def apply_se3(R: np.ndarray, t: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Transform local points pts (..., P, 3) by rigid frame (R (..., 3, 3), t (..., 3))."""
    return np.einsum("...ab,...pb->...pa", R, pts) + t[..., None, :]


def apply_se3_inv(R: np.ndarray, t: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Inverse rigid frame transform T^{-1}(pts) = R^T (pts - t)."""
    diff = pts - t[..., None, :]
    return np.einsum("...ba,...pb->...pa", R, diff)


def make_protein_backbone_instance(
    n_res: int = 32,
    n_heads: int = 4,
    d_scalar: int = 16,
    n_pts: int = 4,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Generate a synthetic SE(3) protein backbone diffusion instance."""
    rng = np.random.default_rng(seed)
    R = random_so3(rng, (n_res,))
    # Polymer-like C-alpha trace (~3.8 A steps)
    steps = rng.standard_normal((n_res, 3))
    steps /= np.linalg.norm(steps, axis=-1, keepdims=True) + 1e-12
    t = np.cumsum(3.8 * steps, axis=0)

    q_s = rng.standard_normal((n_heads, n_res, d_scalar))
    k_s = rng.standard_normal((n_heads, n_res, d_scalar))
    v_s = rng.standard_normal((n_heads, n_res, d_scalar))
    b_pair = rng.standard_normal((n_heads, n_res, n_res)) * 0.5

    q_p = rng.standard_normal((n_heads, n_res, n_pts, 3)) * 1.5
    k_p = rng.standard_normal((n_heads, n_res, n_pts, 3)) * 1.5
    v_p = rng.standard_normal((n_heads, n_res, n_pts, 3)) * 1.5
    gamma = rng.uniform(0.5, 1.5, size=(n_heads,))
    return {
        "R": R,
        "t": t,
        "q_s": q_s,
        "k_s": k_s,
        "v_s": v_s,
        "b_pair": b_pair,
        "q_p": q_p,
        "k_p": k_p,
        "v_p": v_p,
        "gamma": gamma,
    }


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def ipa_dense_reference(
    inst: Dict[str, np.ndarray], mask: np.ndarray | None = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact FP64 Unfused Reference IPA (materializing (H, N, N, P, 3) displacements).
    Returns: (logits (H, N, N), out_scalar (H, N, d), out_pts_local (H, N, P, 3))
    """
    R, t = inst["R"], inst["t"]
    q_s, k_s, v_s, b_pair = inst["q_s"], inst["k_s"], inst["v_s"], inst["b_pair"]
    q_p, k_p, v_p, gamma = inst["q_p"], inst["k_p"], inst["v_p"], inst["gamma"]
    H, N, d = q_s.shape
    P = q_p.shape[2]

    # Transform query, key, value points to global frame
    q_g = apply_se3(R[None], t[None], q_p)  # (H, N, P, 3)
    k_g = apply_se3(R[None], t[None], k_p)
    v_g = apply_se3(R[None], t[None], v_p)

    # Materialize pairwise 3D displacements (H, N, N, P, 3) -- HBM bottleneck
    diff = q_g[:, :, None, :, :] - k_g[:, None, :, :, :]
    sq_dist = np.sum(diff * diff, axis=(-2, -1))  # (H, N, N)

    w_L = 1.0 / math.sqrt(3.0)
    w_C = math.sqrt(2.0 / (9.0 * P))
    scalar_term = np.einsum("hid,hjd->hij", q_s, k_s) / math.sqrt(d)
    point_term = -0.5 * (gamma[:, None, None] * w_C) * sq_dist
    logits = w_L * (scalar_term + b_pair + point_term)

    if mask is not None:
        logits = np.where(mask[None, :, :], logits, -1e30)

    attn = _softmax(logits, axis=-1)
    out_s = np.einsum("hij,hjd->hid", attn, v_s)
    out_p_g = np.einsum("hij,hjpc->hipc", attn, v_g)
    out_p_local = apply_se3_inv(R[None], t[None], out_p_g)
    return logits, out_s, out_p_local


def ipa_fused_flash_sram(
    inst: Dict[str, np.ndarray],
    block_q: int = 8,
    block_kv: int = 8,
    mask: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Novel Algorithm 1: Fused-FlashIPA-SRAM.
    Uses centered global coordinates + exact Euclidean norm expansion
    ||u - w||^2 = ||u||^2 + ||w||^2 - 2 u^T w inside an online-softmax tiled loop,
    completely eliminating the (H, N, N, P, 3) HBM intermediate tensor.
    """
    R, t = inst["R"], inst["t"]
    # Translation-invariant centering preserves exact FP64 & prevents norm overflow
    t_center = np.mean(t, axis=0, keepdims=True)
    t_rel = t - t_center

    q_s, k_s, v_s, b_pair = inst["q_s"], inst["k_s"], inst["v_s"], inst["b_pair"]
    q_p, k_p, v_p, gamma = inst["q_p"], inst["k_p"], inst["v_p"], inst["gamma"]
    H, N, d = q_s.shape
    P = q_p.shape[2]

    q_g = apply_se3(R[None], t_rel[None], q_p).reshape(H, N, 3 * P)
    k_g = apply_se3(R[None], t_rel[None], k_p).reshape(H, N, 3 * P)
    v_g = apply_se3(R[None], t_rel[None], v_p).reshape(H, N, 3 * P)

    q_norm2 = np.sum(q_g * q_g, axis=-1)  # (H, N)
    k_norm2 = np.sum(k_g * k_g, axis=-1)  # (H, N)

    w_L = 1.0 / math.sqrt(3.0)
    w_C = math.sqrt(2.0 / (9.0 * P))
    inv_sqrt_d = 1.0 / math.sqrt(d)

    out_s = np.zeros((H, N, d), dtype=np.float64)
    out_p_g = np.zeros((H, N, 3 * P), dtype=np.float64)
    logits_full = np.zeros((H, N, N), dtype=np.float64)

    for i0 in range(0, N, block_q):
        i1 = min(i0 + block_q, N)
        m_i = np.full((H, i1 - i0), -np.inf, dtype=np.float64)
        l_i = np.zeros((H, i1 - i0), dtype=np.float64)
        acc_s = np.zeros((H, i1 - i0, d), dtype=np.float64)
        acc_p = np.zeros((H, i1 - i0, 3 * P), dtype=np.float64)

        qs_b = q_s[:, i0:i1, :]
        qg_b = q_g[:, i0:i1, :]
        qn_b = q_norm2[:, i0:i1]

        for j0 in range(0, N, block_kv):
            j1 = min(j0 + block_kv, N)
            ks_b = k_s[:, j0:j1, :]
            kg_b = k_g[:, j0:j1, :]
            kn_b = k_norm2[:, j0:j1]

            # Single fused GEMM-equivalent dot product in SRAM (no 5D tensor)
            s_dot = np.einsum("hid,hjd->hij", qs_b, ks_b) * inv_sqrt_d
            p_dot = np.einsum("hic,hjc->hij", qg_b, kg_b)
            sq_dist = qn_b[:, :, None] + kn_b[:, None, :] - 2.0 * p_dot
            coeff = -0.5 * (gamma[:, None, None] * w_C)
            tile_logits = w_L * (s_dot + b_pair[:, i0:i1, j0:j1] + coeff * sq_dist)

            if mask is not None:
                tile_logits = np.where(mask[None, i0:i1, j0:j1], tile_logits, -1e30)
            logits_full[:, i0:i1, j0:j1] = tile_logits

            # Online softmax update (Milakov-Gimelshein / FlashAttention-2)
            tile_max = np.max(tile_logits, axis=-1)
            m_new = np.maximum(m_i, tile_max)
            alpha = np.exp(m_i - m_new)
            p_tilde = np.exp(tile_logits - m_new[:, :, None])
            l_i = l_i * alpha + np.sum(p_tilde, axis=-1)

            acc_s = acc_s * alpha[:, :, None] + np.einsum("hij,hjd->hid", p_tilde, v_s[:, j0:j1, :])
            acc_p = acc_p * alpha[:, :, None] + np.einsum("hij,hjc->hic", p_tilde, v_g[:, j0:j1, :])
            m_i = m_new

        out_s[:, i0:i1, :] = acc_s / l_i[:, :, None]
        out_p_g[:, i0:i1, :] = acc_p / l_i[:, :, None]

    out_p_local = apply_se3_inv(R[None], t_rel[None], out_p_g.reshape(H, N, P, 3))
    return logits_full, out_s, out_p_local


def ipa_local_frame_block_sparse(
    inst: Dict[str, np.ndarray], k_neighbors: int = 12
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Novel Algorithm 2: LocalFrame-Cayley-BlockSparse-IPA.
    Builds exact k-nearest spatial backbone graph per residue and computes
    relative-frame transforms T_ij = T_i^{-1} T_j directly in local coordinates.
    Returns: (mask (N, N), out_scalar (H, N, d), out_pts_local (H, N, P, 3))
    """
    R, t = inst["R"], inst["t"]
    q_s, k_s, v_s, b_pair = inst["q_s"], inst["k_s"], inst["v_s"], inst["b_pair"]
    q_p, k_p, v_p, gamma = inst["q_p"], inst["k_p"], inst["v_p"], inst["gamma"]
    H, N, d = q_s.shape
    P = q_p.shape[2]
    k_eff = min(k_neighbors, N)

    # Exact k-NN spatial graph on C-alpha translations
    dmat = np.sum((t[:, None, :] - t[None, :, :]) ** 2, axis=-1)
    knn_idx = np.argsort(dmat, axis=-1)[:, :k_eff]  # (N, k_eff)
    mask = np.zeros((N, N), dtype=bool)
    rows = np.arange(N)[:, None]
    mask[rows, knn_idx] = True

    w_L = 1.0 / math.sqrt(3.0)
    w_C = math.sqrt(2.0 / (9.0 * P))
    inv_sqrt_d = 1.0 / math.sqrt(d)

    out_s = np.zeros((H, N, d), dtype=np.float64)
    out_p_local = np.zeros((H, N, P, 3), dtype=np.float64)

    for i in range(N):
        nbrs = knn_idx[i]  # (k_eff,)
        # Relative rigid transform T_ij = T_i^{-1} T_j
        R_i_T = R[i].T
        R_rel = np.einsum("ab,kbc->kac", R_i_T, R[nbrs])  # (k_eff, 3, 3)
        t_rel = np.einsum("ab,kb->ka", R_i_T, t[nbrs] - t[i])  # (k_eff, 3)

        # Transform neighbor key & value points into residue i's local frame
        k_in_i = np.einsum("kab,hkpb->hkpa", R_rel, k_p[:, nbrs]) + t_rel[None, :, None, :]
        v_in_i = np.einsum("kab,hkpb->hkpa", R_rel, v_p[:, nbrs]) + t_rel[None, :, None, :]

        diff = q_p[:, i : i + 1, :, :] - k_in_i  # (H, k_eff, P, 3)
        sq_dist = np.sum(diff * diff, axis=(-2, -1))  # (H, k_eff)

        s_dot = np.einsum("hd,hkd->hk", q_s[:, i], k_s[:, nbrs]) * inv_sqrt_d
        logits = w_L * (s_dot + b_pair[:, i, nbrs] - 0.5 * (gamma[:, None] * w_C) * sq_dist)
        attn = _softmax(logits, axis=-1)  # (H, k_eff)

        out_s[:, i, :] = np.einsum("hk,hkd->hd", attn, v_s[:, nbrs])
        out_p_local[:, i, :, :] = np.einsum("hk,hkpa->hpa", attn, v_in_i)

    return mask, out_s, out_p_local


def verify_se3_equivariance(
    inst: Dict[str, np.ndarray], seed: int = 123
) -> Dict[str, float]:
    """Verify exact SE(3) invariance of logits and local-frame outputs under global (R_0, t_0)."""
    rng = np.random.default_rng(seed)
    R0 = random_so3(rng, ())
    t0 = rng.standard_normal(3) * 100.0

    _, out_s_orig, out_p_orig = ipa_fused_flash_sram(inst)
    inst_rot = dict(inst)
    inst_rot["R"] = np.einsum("ab,nbc->nac", R0, inst["R"])
    inst_rot["t"] = np.einsum("ab,nb->na", R0, inst["t"]) + t0[None, :]
    _, out_s_rot, out_p_rot = ipa_fused_flash_sram(inst_rot)

    return {
        "scalar_invariance_err": float(np.max(np.abs(out_s_orig - out_s_rot))),
        "point_local_invariance_err": float(np.max(np.abs(out_p_orig - out_p_rot))),
    }


def benchmark_so3_retraction_drift(
    n_steps: int = 100, step_size: float = 0.08, n_frames: int = 32, seed: int = 42
) -> Dict[str, float]:
    """
    Compare Cayley SO(3) retraction vs Falsified Baseline 2 (Naive-Euler-SO3-Update)
    over reverse diffusion steps.
    """
    rng = np.random.default_rng(seed)
    R_cayley = random_so3(rng, (n_frames,))
    R_euler = R_cayley.copy()
    I3 = np.eye(3)

    for _ in range(n_steps):
        omega = rng.standard_normal((n_frames, 3)) * step_size
        # Exact Cayley update on SO(3)
        R_cayley = np.einsum("nab,nbc->nac", R_cayley, cayley_so3(omega))
        # Falsified naive Euler update: R' = R + R @ skew(omega)
        R_euler = R_euler + np.einsum("nab,nbc->nac", R_euler, skew_symmetric(omega))

    cayley_orth_err = float(
        np.max(np.linalg.norm(np.einsum("nba,nbc->nac", R_cayley, R_cayley) - I3, axis=(-2, -1)))
    )
    cayley_det_err = float(np.max(np.abs(np.linalg.det(R_cayley) - 1.0)))

    euler_orth_err = float(
        np.max(np.linalg.norm(np.einsum("nba,nbc->nac", R_euler, R_euler) - I3, axis=(-2, -1)))
    )
    euler_det_err = float(np.max(np.abs(np.linalg.det(R_euler) - 1.0)))

    return {
        "cayley_orth_err": cayley_orth_err,
        "cayley_det_err": cayley_det_err,
        "euler_orth_err": euler_orth_err,
        "euler_det_err": euler_det_err,
    }


def falsify_fp16_unscaled_coord_ipa(
    inst: Dict[str, np.ndarray], translation_offset: float = 500.0
) -> Dict[str, float]:
    """
    Falsified Baseline 3: Uncentered FP16 norm expansion under large global translation.
    Demonstrates FP16 overflow (t_0^2 = 250000 > 65504 -> inf/NaN).
    """
    R = inst["R"]
    t_shifted = inst["t"] + translation_offset
    q_p = inst["q_p"]
    q_g_fp16 = apply_se3(R[None], t_shifted[None], q_p).astype(np.float16)
    q_norm2_fp16 = np.sum(q_g_fp16 * q_g_fp16, axis=(-2, -1))
    n_nonfinite = int(np.sum(~np.isfinite(q_norm2_fp16)))
    frac_nonfinite = float(n_nonfinite / q_norm2_fp16.size)
    return {
        "translation_offset": translation_offset,
        "fp16_nonfinite_fraction": frac_nonfinite,
        "fp16_nonfinite_count": float(n_nonfinite),
    }


@dataclass(frozen=True)
class RooflineResult:
    name: str
    flops: float
    hbm_bytes: float
    arithmetic_intensity: float
    b200_ms: float
    h100_ms: float


def roofline_ipa_analysis(
    n_res: int = 1024,
    n_heads: int = 12,
    d_scalar: int = 16,
    n_pts: int = 4,
    k_neighbors: int = 32,
    elem_bytes: int = 2,
) -> Dict[str, RooflineResult]:
    """
    Deterministic hardware roofline model for BF16 IPA kernels on NVIDIA B200 & H100 SXM.
    B200: 2250 TFLOP/s BF16, 8.0 TB/s HBM3e.
    H100 SXM: 989 TFLOP/s BF16, 3.35 TB/s HBM3.
    """
    b200_peak, b200_bw = 2250e12, 8.0e12
    h100_peak, h100_bw = 989e12, 3.35e12

    dim_fused = d_scalar + 3 * n_pts  # 16 + 12 = 28

    # 1. Unfused Dense IPA: materializes (H, N, N, P, 3) displacements + (H, N, N) logits/attn
    flops_unfused = n_heads * (n_res**2) * (2 * d_scalar + 9 * n_pts + 2 * (d_scalar + 3 * n_pts))
    bytes_unfused = elem_bytes * (
        3 * n_heads * n_res * dim_fused
        + 2 * n_heads * (n_res**2) * n_pts * 3  # write + read 5D displacement tensor
        + 3 * n_heads * (n_res**2)  # pair bias + logits + attn
    )

    # 2. Fused-FlashIPA-SRAM: zero 5D HBM tensor; only streams Q,K,V,O and pair bias
    flops_fused = n_heads * (n_res**2) * (2 * dim_fused + 2 * dim_fused + 6)
    bytes_fused = elem_bytes * (
        4 * n_heads * n_res * dim_fused + n_heads * (n_res**2)  # pair bias read once
    )

    # 3. LocalFrame-Cayley-BlockSparse-IPA: k-NN sparse neighbors
    flops_sparse = n_heads * n_res * k_neighbors * (4 * dim_fused + 18 * n_pts)
    bytes_sparse = elem_bytes * (
        4 * n_heads * n_res * dim_fused + n_heads * n_res * k_neighbors
    )

    def _make(name: str, f: float, b: float) -> RooflineResult:
        ai = f / b
        b200_t = max(f / b200_peak, b / b200_bw) * 1e3
        h100_t = max(f / h100_peak, b / h100_bw) * 1e3
        return RooflineResult(name, f, b, ai, b200_t, h100_t)

    return {
        "unfused_dense": _make("Unfused-Dense-IPA-HBM", flops_unfused, bytes_unfused),
        "fused_flash_ipa": _make("Fused-FlashIPA-SRAM", flops_fused, bytes_fused),
        "block_sparse_ipa": _make("LocalFrame-Cayley-BlockSparse-IPA", flops_sparse, bytes_sparse),
    }


def run_all_benchmarks(seed: int = 42) -> Dict[str, object]:
    """Run all parity, equivariance, falsification, and roofline benchmarks."""
    inst = make_protein_backbone_instance(n_res=32, n_heads=4, d_scalar=16, n_pts=4, seed=seed)

    # Parity: Fused-FlashIPA-SRAM vs dense reference
    ref_logits, ref_s, ref_p = ipa_dense_reference(inst)
    fus_logits, fus_s, fus_p = ipa_fused_flash_sram(inst, block_q=8, block_kv=8)

    # Parity: LocalFrame-Cayley-BlockSparse-IPA vs masked dense reference
    sp_mask, sp_s, sp_p = ipa_local_frame_block_sparse(inst, k_neighbors=12)
    _, mref_s, mref_p = ipa_dense_reference(inst, mask=sp_mask)

    equiv = verify_se3_equivariance(inst, seed=seed + 81)
    retract = benchmark_so3_retraction_drift(n_steps=100, step_size=0.08, n_frames=32, seed=seed)
    fp16_fail = falsify_fp16_unscaled_coord_ipa(inst, translation_offset=500.0)

    rf_1024 = roofline_ipa_analysis(n_res=1024, n_heads=12, d_scalar=16, n_pts=4, k_neighbors=32)
    rf_2048 = roofline_ipa_analysis(n_res=2048, n_heads=12, d_scalar=16, n_pts=4, k_neighbors=32)

    return {
        "fused_logits_err": float(np.max(np.abs(ref_logits - fus_logits))),
        "fused_scalar_err": float(np.max(np.abs(ref_s - fus_s))),
        "fused_point_err": float(np.max(np.abs(ref_p - fus_p))),
        "sparse_scalar_err": float(np.max(np.abs(mref_s - sp_s))),
        "sparse_point_err": float(np.max(np.abs(mref_p - sp_p))),
        "equivariance": equiv,
        "retraction": retract,
        "fp16_fail": fp16_fail,
        "roofline_1024": rf_1024,
        "roofline_2048": rf_2048,
    }


if __name__ == "__main__":
    res = run_all_benchmarks()
    print(f"Fused-FlashIPA-SRAM parity: scalar={res['fused_scalar_err']:.3e}, point={res['fused_point_err']:.3e}")
    print(f"LocalFrame-Sparse parity:   scalar={res['sparse_scalar_err']:.3e}, point={res['sparse_point_err']:.3e}")
    print(f"SE(3) equivariance err:     {res['equivariance']}")
    print(f"SO(3) retraction drift:     {res['retraction']}")
    print(f"FP16 unscaled overflow:     {res['fp16_fail']}")
    for n_label, rf in [("N=1024", res["roofline_1024"]), ("N=2048", res["roofline_2048"])]:
        u, f, s = rf["unfused_dense"], rf["fused_flash_ipa"], rf["block_sparse_ipa"]
        print(
            f"{n_label}: Unfused={u.b200_ms:.3f}ms (AI={u.arithmetic_intensity:.1f}) | "
            f"Fused={f.b200_ms:.3f}ms ({u.b200_ms/f.b200_ms:.2f}x, AI={f.arithmetic_intensity:.1f}) | "
            f"Sparse={s.b200_ms:.3f}ms ({u.b200_ms/s.b200_ms:.2f}x)"
        )
