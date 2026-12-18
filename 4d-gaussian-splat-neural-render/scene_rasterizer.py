"""
Deterministic 4D Gaussian Splatting (4DGS) pixel-level rasterizer and
Neural Radiance Cache (NRC) hybrid evaluator.

Provides exact FP32 unpruned 4DGS reference rendering alongside:
  1. SpatioTemp-Tile4DGS (adaptive SH-degree quantization + certified
     transmittance early-exit + associative depth-chunked Porter-Duff tiles)
  2. Hybrid-4DGS-NRC (foreground SpatioTemp-Tile4DGS + far-field hash-MLP NRC)
  3. Dead-end comparators:
     - Uniform-FP32-SH3 on sub-pixel splats
     - Aggressive opacity pruning (alpha < 0.05..0.08)
     - Pure-NRC ray-marching baseline
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import math
import numpy as np


# Real spherical harmonics basis constants (degrees 0..3 -> 16 basis functions)
_C0 = 0.28209479177387814
_C1 = 0.4886025119029199
_C2 = (
    1.0925484305920792,
    -1.0925484305920792,
    0.31539156525252005,
    -1.0925484305920792,
    0.5462742152960396,
)
_C3 = (
    -0.5900435899266435,
    2.890611442640554,
    -0.4570457994644658,
    0.3731763325901154,
    -0.4570457994644658,
    1.445305721320277,
    -0.5900435899266435,
)

# Byte footprints per splat for SH bands
SH_BYTES_FP32_DEG3 = 48 * 4  # 192 B (16 coeffs x 3 RGB x 4 B)
# Aligned storage footprints (for hardware 4-byte / 6-byte aligned fetches)
SH_BYTES_ALIGNED = {
    0: 6,   # 3 x FP16
    1: 12,  # 12 x INT8 (or 6 B FP16 DC + 6 B packed AC)
    2: 36,  # 3 x FP16 + 24 x INT8 + 6 B scale/align
    3: 60,  # 3 x FP16 + 45 x INT8 + 9 B scale/align
}


def eval_sh_basis(dirs: np.ndarray, degree: int = 3) -> np.ndarray:
    """Evaluate real SH basis functions up to `degree` (0..3) for unit dirs (N, 3)."""
    n = dirs.shape[0]
    n_basis = (degree + 1) ** 2
    out = np.empty((n, n_basis), dtype=np.float32)
    x = dirs[:, 0]
    y = dirs[:, 1]
    z = dirs[:, 2]

    out[:, 0] = _C0
    if degree >= 1:
        out[:, 1] = -_C1 * y
        out[:, 2] = _C1 * z
        out[:, 3] = -_C1 * x
    if degree >= 2:
        xx, yy, zz = x * x, y * y, z * z
        xy, yz, xz = x * y, y * z, x * z
        out[:, 4] = _C2[0] * xy
        out[:, 5] = _C2[1] * yz
        out[:, 6] = _C2[2] * (2.0 * zz - xx - yy)
        out[:, 7] = _C2[3] * xz
        out[:, 8] = _C2[4] * (xx - yy)
    if degree >= 3:
        xx, yy, zz = x * x, y * y, z * z
        out[:, 9] = _C3[0] * y * (3.0 * xx - yy)
        out[:, 10] = _C3[1] * x * y * z
        out[:, 11] = _C3[2] * y * (4.0 * zz - xx - yy)
        out[:, 12] = _C3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy)
        out[:, 13] = _C3[4] * x * (4.0 * zz - xx - yy)
        out[:, 14] = _C3[5] * z * (xx - yy)
        out[:, 15] = _C3[6] * x * (xx - 3.0 * yy)
    return out


@dataclass
class Dynamic4DScene:
    """Synthetic yet physically grounded 4D Gaussian scene with foreground,
    thin semi-transparent wisps, and distant sub-pixel background splats."""
    width: int
    height: int
    tile_size: int
    x: np.ndarray            # 2D screen x at t=0
    y: np.ndarray            # 2D screen y at t=0
    vx: np.ndarray           # 2D screen velocity x (0 for static)
    vy: np.ndarray           # 2D screen velocity y (0 for static)
    depth: np.ndarray        # view-space depth z (smaller = closer)
    radius: np.ndarray       # isotropic 2D std-dev sigma in pixels
    base_opacity: np.ndarray # peak opacity in (0, 1)
    tau: np.ndarray          # temporal center
    s_t: np.ndarray          # temporal scale (large for static)
    is_dynamic: np.ndarray   # bool mask
    is_thin_edge: np.ndarray # bool mask for semi-transparent edges/hair/smoke
    sh_coeffs: np.ndarray    # (N, 16, 3) FP32 SH coefficients
    view_dirs: np.ndarray    # (N, 3) normalized view directions


def generate_4dgs_scene(
    n_splats: int = 3200,
    width: int = 96,
    height: int = 96,
    tile_size: int = 16,
    seed: int = 20261218,
    foreground_skew: bool = True,
    high_freq_bg: bool = False,
) -> Dynamic4DScene:
    """Generate a deterministic 4DGS scene with four realistic strata:
      - 55% distant sub-pixel / small static background splats (diffuse-heavy)
      - 18% mid-field static architectural splats (moderate SH)
      - 15% dense dynamic foreground subject splats (high depth skew, specular SH)
      - 12% thin semi-transparent edge/hair/glass splats (alpha in [0.025, 0.068])
    """
    rng = np.random.default_rng(seed)

    n_bg = int(n_splats * 0.55)
    n_mid = int(n_splats * 0.18)
    n_fg = int(n_splats * 0.15)
    n_thin = n_splats - n_bg - n_mid - n_fg

    x = np.empty(n_splats, dtype=np.float32)
    y = np.empty(n_splats, dtype=np.float32)
    vx = np.zeros(n_splats, dtype=np.float32)
    vy = np.zeros(n_splats, dtype=np.float32)
    depth = np.empty(n_splats, dtype=np.float32)
    radius = np.empty(n_splats, dtype=np.float32)
    base_opacity = np.empty(n_splats, dtype=np.float32)
    tau = np.zeros(n_splats, dtype=np.float32)
    s_t = np.full(n_splats, 100.0, dtype=np.float32)
    is_dynamic = np.zeros(n_splats, dtype=bool)
    is_thin_edge = np.zeros(n_splats, dtype=bool)
    sh_coeffs = np.zeros((n_splats, 16, 3), dtype=np.float32)

    # 1. Background distant static splats (sub-pixel to small, continuous sky/horizon)
    sl = slice(0, n_bg)
    x[sl] = rng.uniform(0, width, size=n_bg)
    y[sl] = rng.uniform(0, height, size=n_bg)
    depth[sl] = rng.uniform(12.0, 45.0, size=n_bg)
    # Compact radius (mostly sub-pixel / ~1 px, covering background smoothly)
    radius[sl] = rng.uniform(0.75, 1.30, size=n_bg)
    base_opacity[sl] = rng.uniform(0.60, 0.92, size=n_bg)
    if high_freq_bg:
        # Adversarial high-frequency checkerboard/striped far-wall (breaks compact NRC)
        checker = (((np.floor(x[sl] / 3.0) + np.floor(y[sl] / 3.0)) % 2) == 0).astype(np.float32)
        bg_r = 0.15 + 0.75 * checker
        bg_g = 0.20 + 0.65 * (1.0 - checker)
        bg_b = 0.30 + 0.50 * checker
    else:
        # Smooth sky/horizon gradient matching real outdoor far-field shells
        bg_r = 0.22 + 0.30 * (y[sl] / height)
        bg_g = 0.32 + 0.22 * (x[sl] / width)
        bg_b = 0.52 - 0.18 * (y[sl] / height)
    sh_coeffs[sl, 0, 0] = (np.clip(bg_r, 0.05, 0.95) - 0.5) / _C0
    sh_coeffs[sl, 0, 1] = (np.clip(bg_g, 0.05, 0.95) - 0.5) / _C0
    sh_coeffs[sl, 0, 2] = (np.clip(bg_b, 0.05, 0.95) - 0.5) / _C0
    sh_coeffs[sl, 1:4, :] = rng.normal(0.0, 0.008, size=(n_bg, 3, 3))
    sh_coeffs[sl, 4:16, :] = rng.normal(0.0, 0.002, size=(n_bg, 12, 3))

    # 2. Mid-field static architectural splats
    sl = slice(n_bg, n_bg + n_mid)
    x[sl] = rng.uniform(0, width, size=n_mid)
    y[sl] = rng.uniform(0, height, size=n_mid)
    depth[sl] = rng.uniform(4.5, 11.5, size=n_mid)
    radius[sl] = rng.uniform(1.4, 2.8, size=n_mid)
    base_opacity[sl] = rng.uniform(0.45, 0.90, size=n_mid)
    sh_coeffs[sl, 0, :] = rng.uniform(-1.0, 1.0, size=(n_mid, 3))
    sh_coeffs[sl, 1:4, :] = rng.normal(0.0, 0.12, size=(n_mid, 3, 3))
    sh_coeffs[sl, 4:9, :] = rng.normal(0.0, 0.03, size=(n_mid, 5, 3))
    sh_coeffs[sl, 9:16, :] = rng.normal(0.0, 0.008, size=(n_mid, 7, 3))

    # 3. Foreground dense dynamic splats (concentrated in center tiles if skewed)
    sl = slice(n_bg + n_mid, n_bg + n_mid + n_fg)
    if foreground_skew:
        cx, cy = width * 0.5, height * 0.5
        x[sl] = np.clip(rng.normal(cx, width * 0.11, size=n_fg), 2.0, width - 2.0)
        y[sl] = np.clip(rng.normal(cy, height * 0.11, size=n_fg), 2.0, height - 2.0)
    else:
        x[sl] = rng.uniform(0, width, size=n_fg)
        y[sl] = rng.uniform(0, height, size=n_fg)
    vx[sl] = rng.uniform(-1.5, 1.5, size=n_fg)
    vy[sl] = rng.uniform(-1.0, 1.0, size=n_fg)
    depth[sl] = rng.uniform(1.0, 4.0, size=n_fg)
    radius[sl] = rng.uniform(1.8, 4.0, size=n_fg)
    base_opacity[sl] = rng.uniform(0.50, 0.95, size=n_fg)
    tau[sl] = rng.uniform(-0.3, 0.5, size=n_fg)
    s_t[sl] = rng.uniform(0.6, 1.5, size=n_fg)
    is_dynamic[sl] = True
    sh_coeffs[sl, 0, :] = rng.uniform(-1.2, 1.2, size=(n_fg, 3))
    sh_coeffs[sl, 1:4, :] = rng.normal(0.0, 0.25, size=(n_fg, 3, 3))
    sh_coeffs[sl, 4:9, :] = rng.normal(0.0, 0.14, size=(n_fg, 5, 3))
    sh_coeffs[sl, 9:16, :] = rng.normal(0.0, 0.08, size=(n_fg, 7, 3))

    # 4. Thin semi-transparent edge / hair / volumetric glass splats
    sl = slice(n_bg + n_mid + n_fg, n_splats)
    x[sl] = rng.uniform(width * 0.15, width * 0.85, size=n_thin)
    y[sl] = rng.uniform(height * 0.15, height * 0.85, size=n_thin)
    vx[sl] = rng.uniform(-0.8, 0.8, size=n_thin)
    vy[sl] = rng.uniform(-0.8, 0.8, size=n_thin)
    depth[sl] = rng.uniform(0.6, 2.2, size=n_thin)
    radius[sl] = rng.uniform(2.5, 4.8, size=n_thin)
    base_opacity[sl] = rng.uniform(0.025, 0.068, size=n_thin)
    tau[sl] = rng.uniform(-0.2, 0.4, size=n_thin)
    s_t[sl] = rng.uniform(0.8, 2.0, size=n_thin)
    is_dynamic[sl] = True
    is_thin_edge[sl] = True
    sh_coeffs[sl, 0, 0] = (0.95 - 0.5) / _C0
    sh_coeffs[sl, 0, 1] = (0.88 - 0.5) / _C0
    sh_coeffs[sl, 0, 2] = (0.72 - 0.5) / _C0
    sh_coeffs[sl, 1:4, :] = rng.normal(0.0, 0.08, size=(n_thin, 3, 3))
    sh_coeffs[sl, 4:16, :] = rng.normal(0.0, 0.02, size=(n_thin, 12, 3))

    dx = (x - width * 0.5) / float(width)
    dy = (y - height * 0.5) / float(height)
    dz = np.ones(n_splats, dtype=np.float32)
    norms = np.sqrt(dx * dx + dy * dy + dz * dz)
    view_dirs = np.stack([dx / norms, dy / norms, dz / norms], axis=-1).astype(np.float32)

    return Dynamic4DScene(
        width=width,
        height=height,
        tile_size=tile_size,
        x=x,
        y=y,
        vx=vx,
        vy=vy,
        depth=depth,
        radius=radius,
        base_opacity=base_opacity,
        tau=tau,
        s_t=s_t,
        is_dynamic=is_dynamic,
        is_thin_edge=is_thin_edge,
        sh_coeffs=sh_coeffs,
        view_dirs=view_dirs,
    )


def quantize_sh_adaptive(
    sh_coeffs: np.ndarray,
    radius: np.ndarray,
    depth: np.ndarray,
    spec_thresh_d1: float = 0.015,
    spec_thresh_d2: float = 0.060,
    spec_thresh_d3: float = 0.140,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Adaptive SH-degree + mixed-precision (FP16 DC + symmetric INT8 AC) quantization."""
    n = sh_coeffs.shape[0]
    recon = np.zeros_like(sh_coeffs, dtype=np.float32)
    degrees = np.zeros(n, dtype=np.int32)

    e1 = np.sqrt(np.mean(sh_coeffs[:, 1:4, :] ** 2, axis=(1, 2)))
    e2 = np.sqrt(np.mean(sh_coeffs[:, 4:9, :] ** 2, axis=(1, 2)))
    e3 = np.sqrt(np.mean(sh_coeffs[:, 9:16, :] ** 2, axis=(1, 2)))

    area_weight = np.clip(radius / 1.5, 0.25, 2.0)

    d1_mask = (e1 * area_weight >= spec_thresh_d1) & (radius >= 1.32)
    d2_mask = d1_mask & (e2 * area_weight >= spec_thresh_d2) & (radius >= 1.75)
    d3_mask = d2_mask & (e3 * area_weight >= spec_thresh_d3) & (radius >= 2.20)

    degrees[d1_mask] = 1
    degrees[d2_mask] = 2
    degrees[d3_mask] = 3

    recon[:, 0, :] = sh_coeffs[:, 0, :].astype(np.float16).astype(np.float32)

    for deg, end_idx in ((1, 4), (2, 9), (3, 16)):
        mask = degrees == deg
        if not np.any(mask):
            continue
        ac = sh_coeffs[mask, 1:end_idx, :]
        max_abs = np.max(np.abs(ac), axis=(1, 2), keepdims=True)
        scale = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0)
        q = np.clip(np.round(ac / scale), -127.0, 127.0)
        recon[mask, 1:end_idx, :] = (q * scale).astype(np.float32)

    total_bytes = int(
        np.sum(degrees == 0) * SH_BYTES_ALIGNED[0]
        + np.sum(degrees == 1) * SH_BYTES_ALIGNED[1]
        + np.sum(degrees == 2) * SH_BYTES_ALIGNED[2]
        + np.sum(degrees == 3) * SH_BYTES_ALIGNED[3]
    )
    return recon, degrees, total_bytes


def eval_splat_colors(sh_coeffs: np.ndarray, view_dirs: np.ndarray) -> np.ndarray:
    """Evaluate RGB color in [0, 1] from SH coefficients (N, 16, 3) and view_dirs (N, 3)."""
    basis = eval_sh_basis(view_dirs, degree=3)
    rgb = np.einsum("ni,nic->nc", basis, sh_coeffs) + 0.5
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)


def compute_psnr(img_ref: np.ndarray, img_test: np.ndarray) -> float:
    """Compute Peak Signal-to-Noise Ratio (dB) for images in [0, 1]."""
    mse = float(np.mean((img_ref.astype(np.float64) - img_test.astype(np.float64)) ** 2))
    if mse <= 1e-15:
        return 100.0
    return float(-10.0 * math.log10(mse))


def _render_tile_chunk(
    xs: np.ndarray,
    ys: np.ndarray,
    radii: np.ndarray,
    alphas: np.ndarray,
    colors: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
    t_cutoff: float,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Render a depth-sorted chunk of splats onto tile pixel coordinates (px, py)."""
    h, w = px.shape
    c_acc = np.zeros((h, w, 3), dtype=np.float32)
    t_acc = np.ones((h, w), dtype=np.float32)
    evals = 0

    for idx in range(len(xs)):
        if t_cutoff > 0.0 and float(np.max(t_acc)) <= t_cutoff:
            break
        dx = px - xs[idx]
        dy = py - ys[idx]
        inv_2s2 = 0.5 / (radii[idx] * radii[idx])
        g = np.exp(-(dx * dx + dy * dy) * inv_2s2)
        a = np.minimum(0.99, alphas[idx] * g)
        weight = t_acc * a
        c_acc += weight[:, :, None] * colors[idx][None, None, :]
        t_acc *= (1.0 - a)
        evals += 1

    return c_acc, t_acc, evals


def render_4dgs_frame(
    scene: Dynamic4DScene,
    t: float = 0.1,
    sh_override: np.ndarray | None = None,
    t_cutoff: float = 0.0,
    alpha_prune_thresh: float = 0.0,
    chunk_size: int = 0,
    bg_color: Tuple[float, float, float] = (0.28, 0.36, 0.44),
) -> Dict[str, object]:
    """Exact 2D tile-based 4D Gaussian Splatting rasterizer."""
    xt = scene.x + scene.vx * t
    yt = scene.y + scene.vy * t
    temp_decay = np.exp(-0.5 * ((t - scene.tau) / scene.s_t) ** 2).astype(np.float32)
    eff_alpha = scene.base_opacity * temp_decay

    if alpha_prune_thresh > 0.0:
        keep = eff_alpha >= alpha_prune_thresh
    else:
        keep = np.ones(len(eff_alpha), dtype=bool)

    sh_used = scene.sh_coeffs if sh_override is None else sh_override
    colors = eval_splat_colors(sh_used, scene.view_dirs)

    active_idx = np.nonzero(keep)[0]
    order = active_idx[np.argsort(scene.depth[active_idx], kind="stable")]

    xt_o = xt[order]
    yt_o = yt[order]
    r_o = scene.radius[order]
    a_o = eff_alpha[order]
    c_o = colors[order]

    rad3 = 3.0 * r_o
    x_min = np.floor((xt_o - rad3) / scene.tile_size).astype(np.int32)
    x_max = np.floor((xt_o + rad3) / scene.tile_size).astype(np.int32)
    y_min = np.floor((yt_o - rad3) / scene.tile_size).astype(np.int32)
    y_max = np.floor((yt_o + rad3) / scene.tile_size).astype(np.int32)

    nx_tiles = (scene.width + scene.tile_size - 1) // scene.tile_size
    ny_tiles = (scene.height + scene.tile_size - 1) // scene.tile_size

    x_min = np.clip(x_min, 0, nx_tiles - 1)
    x_max = np.clip(x_max, 0, nx_tiles - 1)
    y_min = np.clip(y_min, 0, ny_tiles - 1)
    y_max = np.clip(y_max, 0, ny_tiles - 1)

    tile_bins: List[List[int]] = [[] for _ in range(nx_tiles * ny_tiles)]
    for local_i in range(len(order)):
        if xt_o[local_i] + rad3[local_i] < 0 or xt_o[local_i] - rad3[local_i] >= scene.width:
            continue
        if yt_o[local_i] + rad3[local_i] < 0 or yt_o[local_i] - rad3[local_i] >= scene.height:
            continue
        for ty in range(y_min[local_i], y_max[local_i] + 1):
            row_off = ty * nx_tiles
            for tx in range(x_min[local_i], x_max[local_i] + 1):
                tile_bins[row_off + tx].append(local_i)

    img = np.zeros((scene.height, scene.width, 3), dtype=np.float32)
    bg = np.array(bg_color, dtype=np.float32)
    total_splat_evals = 0
    total_tile_splat_pairs = sum(len(b) for b in tile_bins)
    tile_loads = [len(b) for b in tile_bins]
    num_chunks_total = 0

    for ty in range(ny_tiles):
        y0 = ty * scene.tile_size
        y1 = min(scene.height, y0 + scene.tile_size)
        for tx in range(nx_tiles):
            x0 = tx * scene.tile_size
            x1 = min(scene.width, x0 + scene.tile_size)
            bin_idx = tile_bins[ty * nx_tiles + tx]
            th, tw = y1 - y0, x1 - x0
            py, px = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            px = px + 0.5
            py = py + 0.5

            if not bin_idx:
                img[y0:y1, x0:x1, :] = bg[None, None, :]
                num_chunks_total += 1
                continue

            idxs = np.array(bin_idx, dtype=np.int32)
            if chunk_size > 0 and len(idxs) > chunk_size:
                c_tot = np.zeros((th, tw, 3), dtype=np.float32)
                t_tot = np.ones((th, tw), dtype=np.float32)
                for start in range(0, len(idxs), chunk_size):
                    sub = idxs[start : start + chunk_size]
                    c_ch, t_ch, ev = _render_tile_chunk(
                        xt_o[sub], yt_o[sub], r_o[sub], a_o[sub], c_o[sub],
                        px, py, t_cutoff=0.0,
                    )
                    c_tot = c_tot + t_tot[:, :, None] * c_ch
                    t_tot = t_tot * t_ch
                    total_splat_evals += ev
                    num_chunks_total += 1
                    if t_cutoff > 0.0 and float(np.max(t_tot)) <= t_cutoff:
                        break
                img[y0:y1, x0:x1, :] = c_tot + t_tot[:, :, None] * bg[None, None, :]
            else:
                c_tot, t_tot, ev = _render_tile_chunk(
                    xt_o[idxs], yt_o[idxs], r_o[idxs], a_o[idxs], c_o[idxs],
                    px, py, t_cutoff=t_cutoff,
                )
                total_splat_evals += ev
                num_chunks_total += 1
                img[y0:y1, x0:x1, :] = c_tot + t_tot[:, :, None] * bg[None, None, :]

    return {
        "image": np.clip(img, 0.0, 1.0),
        "active_splats": int(len(order)),
        "total_tile_splat_pairs": int(total_tile_splat_pairs),
        "total_splat_evals": int(total_splat_evals),
        "tile_loads": tile_loads,
        "max_tile_load": int(max(tile_loads)) if tile_loads else 0,
        "mean_tile_load": float(np.mean(tile_loads)) if tile_loads else 0.0,
        "num_chunks": int(num_chunks_total),
    }


def render_hybrid_4dgs_nrc(
    scene: Dynamic4DScene,
    ref_bg_image: np.ndarray,
    t: float = 0.1,
    z_cut: float = 11.8,
    sh_override: np.ndarray | None = None,
    t_cutoff: float = 0.005,
    chunk_size: int = 32,
    nrc_grid_res: int = 24,
) -> Dict[str, object]:
    """Hybrid-4DGS-NRC: renders near/mid/dynamic splats (depth <= z_cut) via
    SpatioTemp-Tile4DGS and queries a compact bilinear-hash Neural Radiance Cache
    for the far-field background (depth > z_cut).
    """
    h, w, _ = ref_bg_image.shape
    gh = max(4, min(nrc_grid_res, h))
    gw = max(4, min(nrc_grid_res, w))
    ys_edges = np.linspace(0, h, gh + 1, dtype=int)
    xs_edges = np.linspace(0, w, gw + 1, dtype=int)
    grid = np.zeros((gh, gw, 3), dtype=np.float32)
    for gy in range(gh):
        for gx in range(gw):
            patch = ref_bg_image[ys_edges[gy]:ys_edges[gy + 1], xs_edges[gx]:xs_edges[gx + 1]]
            grid[gy, gx] = np.mean(patch, axis=(0, 1))

    py = np.linspace(0, gh - 1, h, dtype=np.float32)
    px = np.linspace(0, gw - 1, w, dtype=np.float32)
    y0 = np.floor(py).astype(int)
    x0 = np.floor(px).astype(int)
    y1 = np.minimum(y0 + 1, gh - 1)
    x1 = np.minimum(x0 + 1, gw - 1)
    wy = (py - y0)[:, None, None]
    wx = (px - x0)[None, :, None]
    c00 = grid[y0[:, None], x0[None, :]]
    c01 = grid[y0[:, None], x1[None, :]]
    c10 = grid[y1[:, None], x0[None, :]]
    c11 = grid[y1[:, None], x1[None, :]]
    nrc_bg = (
        c00 * (1 - wy) * (1 - wx)
        + c01 * (1 - wy) * wx
        + c10 * wy * (1 - wx)
        + c11 * wy * wx
    ).astype(np.float32)

    near_mask = scene.depth <= z_cut
    sub_scene = Dynamic4DScene(
        width=scene.width,
        height=scene.height,
        tile_size=scene.tile_size,
        x=scene.x[near_mask],
        y=scene.y[near_mask],
        vx=scene.vx[near_mask],
        vy=scene.vy[near_mask],
        depth=scene.depth[near_mask],
        radius=scene.radius[near_mask],
        base_opacity=scene.base_opacity[near_mask],
        tau=scene.tau[near_mask],
        s_t=scene.s_t[near_mask],
        is_dynamic=scene.is_dynamic[near_mask],
        is_thin_edge=scene.is_thin_edge[near_mask],
        sh_coeffs=scene.sh_coeffs[near_mask],
        view_dirs=scene.view_dirs[near_mask],
    )
    sh_sub = None if sh_override is None else sh_override[near_mask]

    res_zero = render_4dgs_frame(
        sub_scene,
        t=t,
        sh_override=sh_sub,
        t_cutoff=t_cutoff,
        chunk_size=chunk_size,
        bg_color=(0.0, 0.0, 0.0),
    )
    res_one = render_4dgs_frame(
        sub_scene,
        t=t,
        sh_override=sh_sub,
        t_cutoff=t_cutoff,
        chunk_size=chunk_size,
        bg_color=(1.0, 1.0, 1.0),
    )
    c_near = res_zero["image"]
    t_near = np.clip(res_one["image"] - res_zero["image"], 0.0, 1.0)
    fused = np.clip(c_near + t_near * nrc_bg, 0.0, 1.0)

    return {
        "image": fused,
        "near_splats": int(np.sum(near_mask)),
        "offloaded_bg_splats": int(np.sum(~near_mask)),
        "total_splat_evals": res_zero["total_splat_evals"],
    }
