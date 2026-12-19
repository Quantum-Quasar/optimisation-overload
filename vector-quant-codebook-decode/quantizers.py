"""Numerical Vector Quantization (E8P-SRAM-VecQ), Hadamard RHT, and W4A16 kernels.

Implements:
1. Fast Walsh-Hadamard Randomized Incoherence Transform (FWHT + sign flip): exact
   orthogonal O(d log d) transform crushing +-12 sigma outliers to isotropic sub-Gaussian coordinates.
2. Universal 2-stage 8-bit E8-inspired residual codebook (d_g=8, 2 x 256 FP16 centroids = 8 KB
   total, strictly resident in 32 KB L1d and 64 KB SMEM, 2.0 bpw).
3. `E8PSRAMQuantizer`: fused Hadamard RHT + universal 8 KB codebook + exact codebook-gather GEMV.
4. `UnrotatedVQQuantizer`: identical universal 8 KB codebook WITHOUT Hadamard rotation
   (graveyard baseline demonstrating severe distortion collapse on +-12 sigma outliers).
5. `W4A16Quantizer`: group-wise (g=128) scalar INT4 symmetric quantization baseline.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


def fwht_last_axis(x: np.ndarray) -> np.ndarray:
    """Exact normalized Fast Walsh-Hadamard Transform along the last axis (power-of-2 dim)."""
    n = x.shape[-1]
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"FWHT requires power-of-2 last dimension, got {n}")
    out = np.array(x, dtype=np.float64, copy=True)
    h = 1
    while h < n:
        out = out.reshape(*x.shape[:-1], -1, 2 * h)
        a = out[..., :h].copy()
        b = out[..., h:].copy()
        out[..., :h] = a + b
        out[..., h:] = a - b
        out = out.reshape(x.shape)
        h *= 2
    out /= math.sqrt(float(n))
    return out


def make_rht_signs(dim: int, seed: int = 42) -> np.ndarray:
    """Deterministic +-1 diagonal sign vector for Randomized Hadamard Transform."""
    rng = np.random.default_rng(seed)
    return rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=dim)


def apply_rht(x: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """Apply orthogonal RHT: H (x * signs). Inverse is (H y) * signs."""
    return fwht_last_axis(x * signs)


def invert_rht(y: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """Exact inverse of apply_rht: (H y) * signs (since H^T = H and D^2 = I)."""
    return fwht_last_axis(y) * signs


def _nearest_indices(vectors: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Exact nearest-centroid index lookup."""
    v_norm2 = np.sum(vectors * vectors, axis=1, keepdims=True)
    c_norm2 = np.sum(centroids * centroids, axis=1, keepdims=True).T
    dists = v_norm2 + c_norm2 - 2.0 * (vectors @ centroids.T)
    return np.argmin(dists, axis=1).astype(np.uint8)


def _kmeans_codebook(vectors: np.ndarray, num_centroids: int = 256, iters: int = 8, seed: int = 42) -> np.ndarray:
    """Deterministic Lloyd's k-means on 8D isotropic Gaussian blocks."""
    rng = np.random.default_rng(seed)
    n_vecs, _ = vectors.shape
    init_idx = rng.choice(n_vecs, size=min(num_centroids, n_vecs), replace=False)
    centroids = vectors[init_idx].copy()
    v_norm2 = np.sum(vectors * vectors, axis=1, keepdims=True)
    for _ in range(iters):
        c_norm2 = np.sum(centroids * centroids, axis=1, keepdims=True).T
        dists = v_norm2 + c_norm2 - 2.0 * (vectors @ centroids.T)
        labels = np.argmin(dists, axis=1)
        for c in range(num_centroids):
            mask = labels == c
            if np.any(mask):
                centroids[c] = vectors[mask].mean(axis=0)
    return centroids


_UNIVERSAL_CB_CACHE: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = {}


def build_universal_e8p_codebooks(
    group_dim: int = 8,
    num_centroids: int = 256,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Build universal 2-stage 8-bit FP16 codebooks for isotropic N(0, 1) 8D blocks (8 KB total).

    Analogous to QuIP# E8P's fixed universal E8 lattice codebook: shared across all layers
    with zero per-layer codebook retraining, fitting strictly inside 32 KB L1d / 64 KB SMEM.
    """
    key = (group_dim, num_centroids, seed)
    if key in _UNIVERSAL_CB_CACHE:
        return _UNIVERSAL_CB_CACHE[key]

    rng = np.random.default_rng(seed)
    train_blocks = rng.standard_normal((8192, group_dim)).astype(np.float64)
    cb1 = _kmeans_codebook(train_blocks, num_centroids=num_centroids, iters=8, seed=seed)
    cb1 = cb1.astype(np.float16).astype(np.float64)
    idx1 = _nearest_indices(train_blocks, cb1)
    residual = train_blocks - cb1[idx1]

    cb2 = _kmeans_codebook(residual, num_centroids=num_centroids, iters=8, seed=seed + 1)
    cb2 = cb2.astype(np.float16).astype(np.float64)

    _UNIVERSAL_CB_CACHE[key] = (cb1, cb2)
    return cb1, cb2


@dataclass(frozen=True)
class VQCompressedMatrix:
    """Compressed 2-stage 8-bit residual VQ weight matrix (8 KB total FP16 codebook)."""

    rows: int
    cols: int
    group_dim: int
    codebook1: np.ndarray      # (256, d_g) FP64 representation of FP16 centroids
    codebook2: np.ndarray      # (256, d_g) FP64 representation of FP16 centroids
    idx1: np.ndarray           # (rows, cols // d_g) uint8
    idx2: np.ndarray           # (rows, cols // d_g) uint8
    row_scales: np.ndarray     # (rows,) FP64 per-row scale
    rht_signs: np.ndarray | None  # (cols,) +-1 signs if Hadamard-rotated, else None

    @property
    def codebook_bytes_fp16(self) -> int:
        return int((self.codebook1.size + self.codebook2.size) * 2)

    def dequantize_dense(self) -> np.ndarray:
        """Reconstruct full dense (rows, cols) weight matrix."""
        w_rot = (self.codebook1[self.idx1] + self.codebook2[self.idx2]).reshape(self.rows, self.cols)
        w_rot = w_rot * self.row_scales[:, None]
        if self.rht_signs is not None:
            return invert_rht(w_rot, self.rht_signs)
        return w_rot

    def decode_gemv_lookup(self, x: np.ndarray) -> np.ndarray:
        """Exact codebook-lookup GEMV without materializing the dense weight matrix.

        For Hadamard-rotated weights W_hat = W_rot * H_D, uses orthogonality:
          W_hat @ x = (W_rot * H_D) @ x = W_rot @ (H_D @ x)
        where H_D @ x = apply_rht(x, signs) is O(K log K).
        """
        x_eff = apply_rht(x, self.rht_signs) if self.rht_signs is not None else np.asarray(x, dtype=np.float64)
        g = self.cols // self.group_dim
        x_g = x_eff.reshape(g, self.group_dim)
        lut1 = x_g @ self.codebook1.T  # (g, 256)
        lut2 = x_g @ self.codebook2.T  # (g, 256)
        group_arange = np.arange(g)[None, :]
        acc = np.sum(lut1[group_arange, self.idx1] + lut2[group_arange, self.idx2], axis=1)
        return acc * self.row_scales


def quantize_residual_vq(
    weight: np.ndarray,
    use_hadamard: bool = True,
    group_dim: int = 8,
    num_centroids: int = 256,
    seed: int = 42,
) -> VQCompressedMatrix:
    """Quantize a (rows, cols) matrix using universal 2-stage 8-bit E8P codebook (2.0 bpw, 8 KB)."""
    rows, cols = weight.shape
    if cols % group_dim != 0:
        raise ValueError(f"cols={cols} must be divisible by group_dim={group_dim}")

    signs = make_rht_signs(cols, seed=seed) if use_hadamard else None
    w_work = apply_rht(weight, signs) if signs is not None else np.asarray(weight, dtype=np.float64)

    # Per-row RMS normalization aligns isotropic rotated weights to universal N(0,1) codebook
    row_scales = np.sqrt(np.mean(w_work * w_work, axis=1)) + 1e-12
    w_norm = w_work / row_scales[:, None]
    blocks = w_norm.reshape(-1, group_dim)

    cb1, cb2 = build_universal_e8p_codebooks(group_dim=group_dim, num_centroids=num_centroids, seed=2025)
    idx1 = _nearest_indices(blocks, cb1)
    residual = blocks - cb1[idx1]
    idx2 = _nearest_indices(residual, cb2)

    g = cols // group_dim
    return VQCompressedMatrix(
        rows=rows,
        cols=cols,
        group_dim=group_dim,
        codebook1=cb1,
        codebook2=cb2,
        idx1=idx1.reshape(rows, g),
        idx2=idx2.reshape(rows, g),
        row_scales=row_scales,
        rht_signs=signs,
    )


def quantize_w4a16_int4(weight: np.ndarray, group_size: int = 128) -> np.ndarray:
    """Group-wise symmetric scalar INT4 quantization baseline (range [-7, 7])."""
    rows, cols = weight.shape
    w_g = weight.reshape(rows, cols // group_size, group_size)
    max_abs = np.max(np.abs(w_g), axis=-1, keepdims=True) + 1e-12
    scale = max_abs / 7.0
    q = np.clip(np.round(w_g / scale), -7.0, 7.0)
    return (q * scale).reshape(rows, cols)


def generate_outlier_weight_matrix(
    rows: int = 256,
    cols: int = 256,
    outlier_sigma: float = 12.0,
    outlier_frac: float = 0.01,
    seed: int = 42,
) -> np.ndarray:
    """Generate deterministic LLM weight matrix with +-outlier_sigma heavy-tailed outliers."""
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((rows, cols)).astype(np.float64)
    if outlier_sigma > 0.0 and outlier_frac > 0.0:
        n_outliers = max(1, int(round(rows * cols * outlier_frac)))
        flat_idx = rng.choice(rows * cols, size=n_outliers, replace=False)
        signs = rng.choice(np.array([-1.0, 1.0]), size=n_outliers)
        w.ravel()[flat_idx] = signs * outlier_sigma
    return w


@dataclass(frozen=True)
class AccuracyMetrics:
    """Quantization fidelity and exact codebook-lookup GEMV parity metrics."""

    method: str
    weight_mse: float
    rel_l2_error: float
    gemv_cosine_sim: float
    lookup_parity_max_abs_err: float
    codebook_bytes_fp16: int


def evaluate_quantizer_accuracy(
    weight: np.ndarray,
    x_vec: np.ndarray,
    method: str,
    seed: int = 42,
) -> AccuracyMetrics:
    """Evaluate weight MSE, GEMV output cosine similarity, and exact lookup parity."""
    y_ref = weight @ x_vec
    y_ref_norm = float(np.linalg.norm(y_ref)) + 1e-12
    w_norm = float(np.linalg.norm(weight)) + 1e-12

    if method == "w4a16_int4":
        w_hat = quantize_w4a16_int4(weight, group_size=128)
        y_hat = w_hat @ x_vec
        parity_err = 0.0
        cb_bytes = 0
    elif method == "unrotated_vq":
        comp = quantize_residual_vq(weight, use_hadamard=False, seed=seed)
        w_hat = comp.dequantize_dense()
        y_dense = w_hat @ x_vec
        y_hat = comp.decode_gemv_lookup(x_vec)
        parity_err = float(np.max(np.abs(y_dense - y_hat)))
        cb_bytes = comp.codebook_bytes_fp16
    elif method == "e8p_sram_vecq":
        comp = quantize_residual_vq(weight, use_hadamard=True, seed=seed)
        w_hat = comp.dequantize_dense()
        y_dense = w_hat @ x_vec
        y_hat = comp.decode_gemv_lookup(x_vec)
        parity_err = float(np.max(np.abs(y_dense - y_hat)))
        cb_bytes = comp.codebook_bytes_fp16
    else:
        raise ValueError(f"Unknown quantizer method: {method}")

    mse = float(np.mean((weight - w_hat) ** 2))
    rel_l2 = float(np.linalg.norm(weight - w_hat) / w_norm)
    cos = float(np.dot(y_ref, y_hat) / (y_ref_norm * (float(np.linalg.norm(y_hat)) + 1e-12)))
    return AccuracyMetrics(
        method=method,
        weight_mse=mse,
        rel_l2_error=rel_l2,
        gemv_cosine_sim=cos,
        lookup_parity_max_abs_err=parity_err,
        codebook_bytes_fp16=cb_bytes,
    )
