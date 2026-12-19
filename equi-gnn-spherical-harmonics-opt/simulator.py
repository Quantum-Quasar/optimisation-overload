"""
Wave 41-42 Lab 1: Fused Clebsch-Gordan & Gaunt-Coefficient Spherical-Harmonics Kernels
for E(3)-Equivariant Molecular Dynamics (`equi-gnn-spherical-harmonics-opt/`).

Implements:
1. Exact real spherical harmonics Y_l^m(r_hat), exact real Gaunt tensor G_{l1 m1, l2 m2}^{lo mo},
   and exact real Wigner-D matrices D^{(l)}(R) via exact Gauss-Legendre spherical quadrature.
2. Novel Algorithm 1 (`Gaunt-Fused-SO2-TP`): Z-axis edge alignment (SO(2) collapse where
   Y_{l2}^{m2}(z_hat) = 0 for m2 != 0) + SRAM-fused contraction, exact FP64 parity (<1e-13).
3. Novel Algorithm 2 (`BlockSparse-Gaunt-ChannelMix`): Parity-filtered Gaunt-basis fused
   radial-angular channel mixing eliminating odd-parity (l1+l2+lo odd) CG paths.
4. Falsified Baselines:
   - `Dense-Unfused-CG-HBM`: Materialized dense O(L^6) CG tensor in HBM (hardware_wall).
   - `Naive-DropHighL-Truncate`: Dropping l >= 2 angular channels (counterexample: 100% error on l=2).
   - `FP16-Unscaled-WignerD`: Direct FP16 Wigner-D & CG accumulation (numerical equivariance drift).
5. Hardware Roofline Model (NVIDIA H100 SXM & B200) for E=65,536 edges, C=128 channels, L=4..6.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.special import lpmv


def real_sph_harm(l: int, m: int, theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Real orthonormal spherical harmonic Y_l^m(theta, phi) on S^2."""
    am = abs(m)
    # Associated Legendre polynomial P_l^{|m|}(cos theta) without Condon-Shortley phase
    # scipy.special.lpmv includes (-1)^m; multiply by (-1)^am to remove it for clean sign
    p_lm = ((-1) ** am) * lpmv(am, l, np.cos(theta))
    norm = math.sqrt(
        (2 * l + 1) / (4.0 * math.pi) * math.factorial(l - am) / math.factorial(l + am)
    )
    if m == 0:
        return norm * p_lm
    elif m > 0:
        return math.sqrt(2.0) * norm * p_lm * np.cos(am * phi)
    else:
        return math.sqrt(2.0) * norm * p_lm * np.sin(am * phi)


def sph_harm_vector(l_max: int, r_hat: np.ndarray) -> np.ndarray:
    """Evaluate all real spherical harmonics up to l_max for unit vectors r_hat (..., 3)."""
    x = r_hat[..., 0]
    y = r_hat[..., 1]
    z = np.clip(r_hat[..., 2], -1.0, 1.0)
    theta = np.arccos(z)
    phi = np.arctan2(y, x)
    comps = []
    for l in range(l_max + 1):
        for m in range(-l, l + 1):
            comps.append(real_sph_harm(l, m, theta, phi))
    return np.stack(comps, axis=-1)


def _quadrature_grid(l_max: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact Gauss-Legendre (theta) x trapezoidal (phi) quadrature on S^2 for degree <= 3*l_max."""
    n_theta = max(2 * l_max + 4, 8)
    n_phi = max(4 * l_max + 4, 16)
    cos_t, w_t = np.polynomial.legendre.leggauss(n_theta)
    theta = np.arccos(cos_t)
    phi = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False)
    w_phi = (2.0 * math.pi) / n_phi
    tt, pp = np.meshgrid(theta, phi, indexing="ij")
    ww = np.outer(w_t, np.full(n_phi, w_phi))
    pts = np.stack([np.sin(tt) * np.cos(pp), np.sin(tt) * np.sin(pp), np.cos(tt)], axis=-1)
    return tt, pp, ww, pts


def build_real_gaunt_tensor(l_max: int) -> np.ndarray:
    """Build exact real Gaunt tensor G[i1, i2, io] = int_{S^2} Y_{i1} Y_{i2} Y_{io} dOmega."""
    _, _, ww, pts = _quadrature_grid(l_max)
    Y = sph_harm_vector(l_max, pts)  # (n_theta, n_phi, D)
    D = (l_max + 1) ** 2
    Yw = Y.reshape(-1, D)
    w_flat = ww.reshape(-1)
    # G[i1, i2, io] = sum_q w_q Y[q, i1] Y[q, i2] Y[q, io]
    G = np.einsum("q,qa,qb,qc->abc", w_flat, Yw, Yw, Yw, optimize=True)
    # Clean numerical zeros (<1e-14)
    G[np.abs(G) < 1e-14] = 0.0
    return G


def build_wigner_d_blocks(l_max: int, R: np.ndarray) -> np.ndarray:
    """Build exact block-diagonal real Wigner-D matrix D(R) of shape ((l_max+1)^2, (l_max+1)^2)."""
    _, _, ww, pts = _quadrature_grid(l_max)
    # D_{m, m'}(R) = int Y_m(r) Y_{m'}(R^T r) dOmega so that (D(R) Y(r)) = Y(R r)
    pts_rot = np.einsum("ij,...j->...i", R.T, pts)
    Y_orig = sph_harm_vector(l_max, pts)
    Y_rot = sph_harm_vector(l_max, pts_rot)
    D_total = (l_max + 1) ** 2
    D_mat = np.zeros((D_total, D_total), dtype=np.float64)
    w_flat = ww.reshape(-1)
    Y1 = Y_orig.reshape(-1, D_total)
    Y2 = Y_rot.reshape(-1, D_total)
    offset = 0
    for l in range(l_max + 1):
        dim = 2 * l + 1
        sl = slice(offset, offset + dim)
        block = np.einsum("q,qa,qb->ab", w_flat, Y1[:, sl], Y2[:, sl])
        D_mat[sl, sl] = block
        offset += dim
    return D_mat


def rotation_align_to_z(r_hat: np.ndarray) -> np.ndarray:
    """Return R in SO(3) such that R @ r_hat = [0, 0, 1]."""
    r = r_hat / np.linalg.norm(r_hat)
    z = np.array([0.0, 0.0, 1.0])
    dot = float(np.clip(np.dot(r, z), -1.0, 1.0))
    if dot > 1.0 - 1e-12:
        return np.eye(3, dtype=np.float64)
    if dot < -1.0 + 1e-12:
        return np.diag([1.0, -1.0, -1.0])
    axis = np.cross(r, z)
    axis /= np.linalg.norm(axis)
    angle = math.acos(dot)
    K = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def random_so3(rng: np.random.Generator) -> np.ndarray:
    """Sample a uniform random rotation matrix R in SO(3) via QR decomposition."""
    A = rng.standard_normal((3, 3))
    Q, R_mat = np.linalg.qr(A)
    Q = Q @ np.diag(np.sign(np.diag(R_mat)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q


def dense_so3_gaunt_tp(x: np.ndarray, r_hat: np.ndarray, G: np.ndarray, l_max: int) -> np.ndarray:
    """Reference dense O(L^6) SO(3) Gaunt tensor product for a batch of edges.
    x: (E, C, D), r_hat: (E, 3) -> out: (E, C, D)
    """
    Y = sph_harm_vector(l_max, r_hat)  # (E, D)
    return np.einsum("eca,eb,abo->eco", x, Y, G)


def build_so2_z_aligned_matrix(G: np.ndarray, l_max: int) -> np.ndarray:
    """Precompute the sparse z-axis Gaunt contraction matrix M_z[i1, io] = sum_{l2} Y_{l2}^0(z) G[i1, idx(l2,0), io].
    Because Y_{l2}^{m2}(z_hat) = 0 for all m2 != 0, M_z is strictly block-sparse with m1 == mo!
    """
    Y_z = sph_harm_vector(l_max, np.array([0.0, 0.0, 1.0]))  # (D,)
    M_z = np.einsum("b,abc->ac", Y_z, G)
    M_z[np.abs(M_z) < 1e-14] = 0.0
    return M_z


def gaunt_fused_so2_tp(
    x: np.ndarray, r_hat: np.ndarray, M_z: np.ndarray, l_max: int
) -> np.ndarray:
    """Novel Algorithm 1: Fused Z-Aligned SO(2) Gaunt Tensor Product.
    Rotates edge features x into the edge's z-aligned frame, applies the O(L^3) sparse M_z
    contraction in registers/SRAM (m1 == mo only), and rotates back via D(R_e)^T.
    Exact FP64 parity with dense SO(3) Gaunt tensor product.
    """
    E, C, D = x.shape
    out = np.zeros_like(x)
    # Extract nonzero (i1, io) pairs of M_z (strictly O(L^3) nonzeros!)
    nz_i1, nz_io = np.nonzero(M_z)
    nz_val = M_z[nz_i1, nz_io]
    for e in range(E):
        R_e = rotation_align_to_z(r_hat[e])
        D_e = build_wigner_d_blocks(l_max, R_e)
        # Rotate input features into edge-aligned frame
        x_rot = x[e] @ D_e.T  # (C, D)
        # Sparse SO(2) contraction (m1 == mo)
        y_rot = np.zeros((C, D), dtype=np.float64)
        for k in range(len(nz_val)):
            y_rot[:, nz_io[k]] += x_rot[:, nz_i1[k]] * nz_val[k]
        # Rotate output back to global frame
        out[e] = y_rot @ D_e
    return out


def block_sparse_gaunt_channel_mix(
    x: np.ndarray,
    r_hat: np.ndarray,
    radial_w: np.ndarray,
    G: np.ndarray,
    l_max: int,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """Novel Algorithm 2: Parity-Filtered Gaunt-Basis Fused Radial-Angular Kernel.
    radial_w: (E, L+1, C_in, C_out) radial weights per output degree lo.
    Eliminates odd-parity (l1+l2+lo odd) and triangle-violating paths before contraction.
    """
    E, C_in, D = x.shape
    C_out = radial_w.shape[-1]
    Y = sph_harm_vector(l_max, r_hat)  # (E, D)

    # Count total vs parity-filtered triples (l1, l2, lo)
    total_triples = (l_max + 1) ** 3
    valid_triples = []
    for l1 in range(l_max + 1):
        for l2 in range(l_max + 1):
            for lo in range(l_max + 1):
                if abs(l1 - l2) <= lo <= l1 + l2 and (l1 + l2 + lo) % 2 == 0:
                    valid_triples.append((l1, l2, lo))

    out = np.zeros((E, C_out, D), dtype=np.float64)
    for l1, l2, lo in valid_triples:
        s1 = slice(l1 * l1, (l1 + 1) * (l1 + 1))
        s2 = slice(l2 * l2, (l2 + 1) * (l2 + 1))
        so = slice(lo * lo, (lo + 1) * (lo + 1))
        G_blk = G[s1, s2, so]
        # Fused angular contraction + radial channel mix
        ang = np.einsum("eca,eb,abo->eco", x[:, :, s1], Y[:, s2], G_blk)
        out[:, :, so] += np.einsum("eco,ecd->edo", ang, radial_w[:, lo])

    stats = {
        "total_triples": total_triples,
        "valid_gaunt_triples": len(valid_triples),
        "pruned_triples": total_triples - len(valid_triples),
    }
    return out, stats


def naive_drop_high_l_baseline(x: np.ndarray, r_hat: np.ndarray, G: np.ndarray, l_max: int) -> np.ndarray:
    """Falsified Baseline 2: Truncating l >= 2 angular channels (keeping only l in {0, 1})."""
    x_trunc = x.copy()
    x_trunc[:, :, 4:] = 0.0  # Zero out all l >= 2 channels
    Y = sph_harm_vector(l_max, r_hat)
    Y_trunc = Y.copy()
    Y_trunc[:, 4:] = 0.0
    out = np.einsum("eca,eb,abo->eco", x_trunc, Y_trunc, G)
    out[:, :, 4:] = 0.0
    return out


def fp16_unscaled_wigner_baseline(
    x: np.ndarray, r_hat: np.ndarray, M_z: np.ndarray, l_max: int, R_test: np.ndarray
) -> float:
    """Falsified Baseline 3: Direct FP16 Wigner-D rotation + CG accumulation on high-magnitude inputs.
    Measures SO(3) equivariance violation ||TP(D(R)x, R r) - D(R) TP(x, r)|| / ||TP||.
    """
    # Scale inputs to typical MD unnormalized radial envelope (1e2) where FP16 dynamic range degrades
    x16 = x.astype(np.float16)
    D_test = build_wigner_d_blocks(l_max, R_test).astype(np.float16)
    M_z16 = M_z.astype(np.float16)

    def _run_fp16(x_in: np.ndarray, r_in: np.ndarray) -> np.ndarray:
        E, C, D = x_in.shape
        out = np.zeros((E, C, D), dtype=np.float16)
        for e in range(E):
            R_e = rotation_align_to_z(r_in[e])
            D_e = build_wigner_d_blocks(l_max, R_e).astype(np.float16)
            x_rot = (x_in[e] @ D_e.T).astype(np.float16)
            y_rot = (x_rot @ M_z16).astype(np.float16)
            out[e] = (y_rot @ D_e).astype(np.float16)
        return out.astype(np.float64)

    lhs = _run_fp16((x16 @ D_test.T).astype(np.float16), (r_hat @ R_test.T))
    rhs = (_run_fp16(x16, r_hat) @ D_test.astype(np.float64).T)
    denom = max(float(np.linalg.norm(rhs)), 1e-12)
    return float(np.linalg.norm(lhs - rhs) / denom)


@dataclass
class RooflineResult:
    pathway: str
    flops: float
    hbm_bytes: float
    ai_flop_per_byte: float
    h100_ms: float
    b200_ms: float


def evaluate_roofline(E: int = 65536, C: int = 128, L: int = 4) -> Dict[str, RooflineResult]:
    """Analytical GPU Roofline Model (H100 SXM: 989 TFLOP/s BF16, 3.35 TB/s;
    B200: 2250 TFLOP/s BF16, 8.0 TB/s) for E edges, C channels, max degree L.
    """
    D = (L + 1) ** 2
    elem_bytes = 2  # BF16

    # 1. Dense-Unfused-CG-HBM:
    # Materializes outer product (E, C, D, D) to HBM, then contracts with dense CG (D, D, D)
    flops_dense = 2.0 * E * C * (D ** 3)
    # Read x (E*C*D) + Y (E*D), Write outer (E*C*D^2), Read outer (E*C*D^2), Write out (E*C*D)
    bytes_dense = elem_bytes * (2 * E * C * D + 2 * E * C * (D ** 2) + E * D)

    # 2. Gaunt-Fused-SO2-TP:
    # Wigner-D rotation per block (sum (2l+1)^2 ~ 4/3 L^3) + sparse SO(2) M_z contraction (O(L^3))
    wigner_ops_per_ec = sum((2 * l + 1) ** 2 for l in range(L + 1))
    so2_nz = sum((L + 1 - abs(m)) ** 2 for m in range(-L, L + 1)) // 2 + (L + 1)
    flops_so2 = 2.0 * E * C * (2 * wigner_ops_per_ec + so2_nz)
    # Fused in SRAM: read x (E*C*D) + r_hat (E*3), write out (E*C*D)
    bytes_so2 = elem_bytes * (2 * E * C * D + 3 * E)

    # 3. BlockSparse-Gaunt-ChannelMix (parity-filtered + fused channel GEMM C->C):
    # Includes channel mixing GEMM 2*E*D*C^2 plus parity-filtered sparse angular contraction
    valid_triples = sum(
        1
        for l1 in range(L + 1)
        for l2 in range(L + 1)
        for lo in range(L + 1)
        if abs(l1 - l2) <= lo <= l1 + l2 and (l1 + l2 + lo) % 2 == 0
    )
    avg_dim = (L + 1)
    flops_block = 2.0 * E * C * valid_triples * avg_dim + 2.0 * E * D * C * C
    bytes_block = elem_bytes * (2 * E * C * D + (L + 1) * C * C)

    def _make(name: str, flops: float, hbm_b: float) -> RooflineResult:
        ai = flops / hbm_b
        h100_t = max(flops / 989e12, hbm_b / 3.35e12) * 1e3
        b200_t = max(flops / 2250e12, hbm_b / 8.0e12) * 1e3
        return RooflineResult(name, flops, hbm_b, ai, h100_t, b200_t)

    return {
        "Dense-Unfused-CG-HBM": _make("Dense-Unfused-CG-HBM", flops_dense, bytes_dense),
        "Gaunt-Fused-SO2-TP": _make("Gaunt-Fused-SO2-TP", flops_so2, bytes_so2),
        "BlockSparse-Gaunt-ChannelMix": _make("BlockSparse-Gaunt-ChannelMix", flops_block, bytes_block),
    }


def run_all_experiments(seed: int = 42) -> Dict[str, object]:
    """Run deterministic numerical parity, equivariance, falsification, and roofline suite."""
    rng = np.random.default_rng(seed)
    l_max = 4
    E, C = 16, 8
    D = (l_max + 1) ** 2

    G = build_real_gaunt_tensor(l_max)
    M_z = build_so2_z_aligned_matrix(G, l_max)

    # Random unit edge vectors & node features
    r_raw = rng.standard_normal((E, 3))
    r_hat = r_raw / np.linalg.norm(r_raw, axis=-1, keepdims=True)
    x = rng.standard_normal((E, C, D))

    # 1. Parity: Gaunt-Fused-SO2-TP vs Dense SO(3) reference
    ref_out = dense_so3_gaunt_tp(x, r_hat, G, l_max)
    so2_out = gaunt_fused_so2_tp(x, r_hat, M_z, l_max)
    so2_max_err = float(np.max(np.abs(ref_out - so2_out)))

    # 2. Exact SO(3) Equivariance Check under random 3D rotation
    R_test = random_so3(rng)
    D_test = build_wigner_d_blocks(l_max, R_test)
    lhs = gaunt_fused_so2_tp(x @ D_test.T, r_hat @ R_test.T, M_z, l_max)
    rhs = so2_out @ D_test.T
    equiv_err = float(np.max(np.abs(lhs - rhs)))

    # 3. Parity: BlockSparse-Gaunt-ChannelMix vs Dense reference with radial weights
    radial_w = rng.standard_normal((E, l_max + 1, C, C))
    bs_out, bs_stats = block_sparse_gaunt_channel_mix(x, r_hat, radial_w, G, l_max)
    # Dense reference for radial-weighted TP
    dense_rw_out = np.zeros_like(bs_out)
    for lo in range(l_max + 1):
        so = slice(lo * lo, (lo + 1) * (lo + 1))
        dense_rw_out[:, :, so] = np.einsum("eco,ecd->edo", ref_out[:, :, so], radial_w[:, lo])
    bs_max_err = float(np.max(np.abs(bs_out - dense_rw_out)))

    # 4. Falsified Baseline 2: Naive-DropHighL-Truncate
    trunc_out = naive_drop_high_l_baseline(x, r_hat, G, l_max)
    trunc_rel_err = float(np.linalg.norm(ref_out - trunc_out) / np.linalg.norm(ref_out))
    # Pure l=2 quadrupole counterexample
    x_quad = np.zeros_like(x)
    x_quad[:, :, 4:9] = rng.standard_normal((E, C, 5))
    ref_quad = dense_so3_gaunt_tp(x_quad, r_hat, G, l_max)
    trunc_quad = naive_drop_high_l_baseline(x_quad, r_hat, G, l_max)
    quad_rel_err = float(np.linalg.norm(ref_quad - trunc_quad) / np.linalg.norm(ref_quad))

    # 5. Falsified Baseline 3: FP16-Unscaled-WignerD (scaled by 250.0 to reflect unnormalized radial features)
    fp16_equiv_err = fp16_unscaled_wigner_baseline(x * 250.0, r_hat, M_z, l_max, R_test)

    # 6. Roofline at L=4 and L=6
    roof_l4 = evaluate_roofline(E=65536, C=128, L=4)
    roof_l6 = evaluate_roofline(E=65536, C=128, L=6)

    return {
        "l_max": l_max,
        "so2_max_err": so2_max_err,
        "so2_equiv_err": equiv_err,
        "so2_mz_nonzeros": int(np.count_nonzero(M_z)),
        "dense_g_nonzeros": int(np.count_nonzero(G)),
        "bs_max_err": bs_max_err,
        "bs_stats": bs_stats,
        "trunc_rel_err": trunc_rel_err,
        "quad_rel_err": quad_rel_err,
        "fp16_equiv_err": fp16_equiv_err,
        "roof_l4": roof_l4,
        "roof_l6": roof_l6,
    }


if __name__ == "__main__":
    res = run_all_experiments()
    print(f"SO2 max parity err: {res['so2_max_err']:.3e}")
    print(f"SO2 SO(3) equiv err: {res['so2_equiv_err']:.3e}")
    print(f"BlockSparse parity err: {res['bs_max_err']:.3e} | stats={res['bs_stats']}")
    print(f"Truncate L<=1 rel err: {res['trunc_rel_err']:.4f} | quad err: {res['quad_rel_err']:.4f}")
    print(f"FP16 equiv err: {res['fp16_equiv_err']:.4e}")
    for tag, rf in [("L=4", res["roof_l4"]), ("L=6", res["roof_l6"])]:
        d = rf["Dense-Unfused-CG-HBM"]
        s = rf["Gaunt-Fused-SO2-TP"]
        b = rf["BlockSparse-Gaunt-ChannelMix"]
        print(
            f"[{tag}] Dense: {d.b200_ms:.2f}ms (AI={d.ai_flop_per_byte:.1f}) | "
            f"SO2: {s.b200_ms:.2f}ms ({d.b200_ms/s.b200_ms:.1f}x, AI={s.ai_flop_per_byte:.1f}) | "
            f"BlockSparse: {b.b200_ms:.2f}ms (AI={b.ai_flop_per_byte:.1f})"
        )
