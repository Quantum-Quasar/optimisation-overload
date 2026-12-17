"""RaBitQ (1-bit & Extended Multi-Bit) with JL rotation, certified error bounds,
FastScan 4-bit LUTs, and MSB-first progressive refinement.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


def fwht_rows(x: np.ndarray) -> np.ndarray:
    """Fast Walsh-Hadamard Transform along the last axis (power-of-2 length, orthonormal)."""
    out = x.astype(np.float32, copy=True)
    d = out.shape[-1]
    h = 1
    while h < d:
        out = out.reshape(*out.shape[:-1], d // (2 * h), 2, h)
        a = out[..., 0, :].copy()
        b = out[..., 1, :]
        out[..., 0, :] = a + b
        out[..., 1, :] = a - b
        out = out.reshape(*x.shape)
        h *= 2
    out /= np.sqrt(float(d))
    return out


class OrthogonalRotation:
    """Random orthogonal rotation: either dense Haar O(D^2) or structured Hadamard O(D log D)."""

    def __init__(self, dim: int, mode: str = "dense", seed: int = 123):
        self.dim = dim
        self.mode = mode
        rng = np.random.default_rng(seed)
        if mode == "dense":
            g = rng.normal(0.0, 1.0, size=(dim, dim)).astype(np.float64)
            q, r = np.linalg.qr(g)
            signs = np.sign(np.diag(r))
            signs[signs == 0] = 1.0
            q = q * signs[None, :]
            self.P = q.astype(np.float32)
            self.rot_dim = dim
        elif mode == "hadamard":
            self.rot_dim = _next_pow2(dim)
            self.d1 = rng.choice([-1.0, 1.0], size=(self.rot_dim,)).astype(np.float32)
            self.d2 = rng.choice([-1.0, 1.0], size=(self.rot_dim,)).astype(np.float32)
        else:
            raise ValueError(f"Unknown rotation mode: {mode}")

    def transform(self, x: np.ndarray) -> np.ndarray:
        single = x.ndim == 1
        arr = x[None, :] if single else x
        if self.mode == "dense":
            out = arr @ self.P.T
        else:
            if self.rot_dim > self.dim:
                padded = np.zeros((arr.shape[0], self.rot_dim), dtype=np.float32)
                padded[:, : self.dim] = arr
            else:
                padded = arr
            out = fwht_rows(fwht_rows(padded * self.d1) * self.d2)
        return out[0] if single else out


def _pack_nibbles(bits: np.ndarray) -> np.ndarray:
    """Pack boolean/uint8 bit matrix (N, D) into 4-bit nibble indices (N, D//4) in [0, 15]."""
    n, d = bits.shape
    assert d % 4 == 0
    b = bits.astype(np.uint8).reshape(n, d // 4, 4)
    return (b[:, :, 0] | (b[:, :, 1] << 1) | (b[:, :, 2] << 2) | (b[:, :, 3] << 3)).astype(np.uint8)


def _build_fastscan_lut(q_rot: np.ndarray) -> np.ndarray:
    """Build 16-entry per-nibble LUT for 1-bit signed {-1, +1} codes: shape (D//4, 16)."""
    d = q_rot.shape[0]
    m = d // 4
    q4 = q_rot.reshape(m, 4)
    patterns = np.array(
        [[1.0 if (p >> b) & 1 else -1.0 for b in range(4)] for p in range(16)],
        dtype=np.float32,
    )
    return q4 @ patterns.T


class RaBitQIndex:
    """Unified 1-bit and Extended Multi-Bit (B in {1, 2, 4}) RaBitQ Index.

    Exact inner-product decomposition around centroid c (with o = x - c, q_r = q - c):
        <x, q> = <c, q> + <o, c> + ||o||_2 * ||q_r||_2 * <o_bar, q_r_bar>
    """

    def __init__(
        self,
        bits: int = 1,
        rotation_mode: str = "dense",
        seed: int = 123,
    ):
        if bits not in (1, 2, 4):
            raise ValueError("bits must be 1, 2, or 4")
        self.bits = bits
        self.rotation_mode = rotation_mode
        self.seed = seed

        self.dim: int = 0
        self.rot_dim: int = 0
        self.n_docs: int = 0
        self.rot: Optional[OrthogonalRotation] = None
        self.centroid: Optional[np.ndarray] = None

        self.res_norms: Optional[np.ndarray] = None
        self.dot_oc: Optional[np.ndarray] = None
        self.msb_nibbles: Optional[np.ndarray] = None
        self.dot_xo_1: Optional[np.ndarray] = None
        self.err_factor_1: Optional[np.ndarray] = None

        self.mag_codes: Optional[np.ndarray] = None
        self.dot_xhat_o_B: Optional[np.ndarray] = None
        self.cos_xo_B: Optional[np.ndarray] = None
        self.err_factor_B: Optional[np.ndarray] = None

        self._nibble_idx: Optional[np.ndarray] = None

    def fit(self, docs: np.ndarray) -> "RaBitQIndex":
        docs = np.asarray(docs, dtype=np.float32)
        self.n_docs, self.dim = docs.shape
        self.rot = OrthogonalRotation(self.dim, mode=self.rotation_mode, seed=self.seed)
        self.rot_dim = self.rot.rot_dim

        self.centroid = docs.mean(axis=0).astype(np.float32)
        residuals = docs - self.centroid[None, :]
        self.dot_oc = (residuals @ self.centroid).astype(np.float32)
        self.res_norms = np.linalg.norm(residuals, axis=1).astype(np.float32)
        safe_norms = np.maximum(self.res_norms, 1e-12)
        unit_res = residuals / safe_norms[:, None]

        o_tilde = self.rot.transform(unit_res)

        msb = o_tilde >= 0.0
        self.msb_nibbles = _pack_nibbles(msb)
        self._nibble_idx = np.arange(self.rot_dim // 4, dtype=np.int32)

        inv_sqrt_d = 1.0 / np.sqrt(float(self.rot_dim))
        cos_1 = np.abs(o_tilde).sum(axis=1).astype(np.float32) * inv_sqrt_d
        cos_1 = np.clip(cos_1, 1e-6, 1.0 - 1e-7)
        self.dot_xo_1 = cos_1
        self.err_factor_1 = (
            np.sqrt(np.maximum(0.0, 1.0 - cos_1 ** 2)) / (cos_1 * np.sqrt(float(self.rot_dim - 1)))
        ).astype(np.float32)

        if self.bits > 1:
            max_mag = (1 << (self.bits - 1)) - 1
            abs_o = np.abs(o_tilde)
            base_t = (max_mag + 0.5) * np.sqrt(float(self.rot_dim))
            t_grid = np.linspace(0.22 * base_t, 0.72 * base_t, 16, dtype=np.float32)

            best_cos = np.full(self.n_docs, -1.0, dtype=np.float32)
            best_mag = np.zeros((self.n_docs, self.rot_dim), dtype=np.uint8)
            best_dot = np.ones(self.n_docs, dtype=np.float32)

            for t in t_grid:
                m_cand = np.clip(np.floor(abs_o * t), 0, max_mag).astype(np.uint8)
                levels = 2.0 * m_cand.astype(np.float32) + 1.0
                dot_cand = (levels * abs_o).sum(axis=1)
                norm_cand = np.sqrt((levels * levels).sum(axis=1))
                cos_cand = dot_cand / np.maximum(norm_cand, 1e-12)
                better = cos_cand > best_cos
                if np.any(better):
                    best_cos[better] = cos_cand[better]
                    best_mag[better] = m_cand[better]
                    best_dot[better] = dot_cand[better]

            self.mag_codes = best_mag
            self.dot_xhat_o_B = np.maximum(best_dot, 1e-6).astype(np.float32)
            best_cos = np.clip(best_cos, 1e-6, 1.0 - 1e-7)
            self.cos_xo_B = best_cos
            self.err_factor_B = (
                np.sqrt(np.maximum(0.0, 1.0 - best_cos ** 2))
                / (best_cos * np.sqrt(float(self.rot_dim - 1)))
            ).astype(np.float32)
        else:
            self.cos_xo_B = self.dot_xo_1
            self.err_factor_B = self.err_factor_1

        return self

    def bytes_per_doc(self) -> float:
        code_bytes = (self.rot_dim * self.bits) / 8.0
        meta_bytes = 12.0 if self.bits == 1 else 18.0
        return code_bytes + meta_bytes

    def _prepare_query(self, q: np.ndarray) -> Tuple[float, float, np.ndarray]:
        q_c_dot = float(np.dot(self.centroid, q))
        q_res = q - self.centroid
        q_norm = float(np.linalg.norm(q_res))
        if q_norm < 1e-12:
            return q_c_dot, 0.0, np.zeros(self.rot_dim, dtype=np.float32)
        q_rot = self.rot.transform(q_res / q_norm)
        return q_c_dot, q_norm, q_rot

    def score_1bit_fastscan(
        self,
        q: np.ndarray,
        quantized_lut: bool = False,
        c0: float = 3.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        q_c_dot, q_norm, q_rot = self._prepare_query(q)
        lut = _build_fastscan_lut(q_rot)

        if quantized_lut:
            lo = float(lut.min())
            hi = float(lut.max())
            scale = (hi - lo) / 255.0 if hi > lo else 1.0
            lut_u8 = np.round((lut - lo) / scale).astype(np.uint8)
            acc = lut_u8[self._nibble_idx, self.msb_nibbles].sum(axis=1, dtype=np.int32)
            raw_dot = (acc.astype(np.float32) * scale + lo * (self.rot_dim // 4)) / np.sqrt(float(self.rot_dim))
        else:
            raw_dot = lut[self._nibble_idx, self.msb_nibbles].sum(axis=1) / np.sqrt(float(self.rot_dim))

        est_cos = raw_dot / self.dot_xo_1
        est_ip = q_c_dot + self.dot_oc + (self.res_norms * q_norm) * est_cos
        eps_bound = (self.res_norms * q_norm) * (c0 * self.err_factor_1)
        return est_ip.astype(np.float32), eps_bound.astype(np.float32)

    def score_multibit_subset(
        self,
        q_c_dot: float,
        q_norm: float,
        q_rot: np.ndarray,
        cand_ids: np.ndarray,
        c0: float = 3.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.bits == 1:
            raise RuntimeError("Call score_1bit_fastscan for 1-bit index")
        nib = self.msb_nibbles[cand_ids]
        b0 = (nib & 1).astype(np.float32)
        b1 = ((nib >> 1) & 1).astype(np.float32)
        b2 = ((nib >> 2) & 1).astype(np.float32)
        b3 = ((nib >> 3) & 1).astype(np.float32)
        signs = np.stack([b0, b1, b2, b3], axis=2).reshape(len(cand_ids), self.rot_dim)
        signs = 2.0 * signs - 1.0

        mags = 2.0 * self.mag_codes[cand_ids].astype(np.float32) + 1.0
        x_hat = signs * mags
        raw_dot = x_hat @ q_rot
        est_cos = raw_dot / self.dot_xhat_o_B[cand_ids]
        est_ip = q_c_dot + self.dot_oc[cand_ids] + (self.res_norms[cand_ids] * q_norm) * est_cos
        eps_bound = (self.res_norms[cand_ids] * q_norm) * (c0 * self.err_factor_B[cand_ids])
        return est_ip.astype(np.float32), eps_bound.astype(np.float32)

    def score_all_multibit(self, q: np.ndarray, c0: float = 3.0) -> Tuple[np.ndarray, np.ndarray]:
        q_c_dot, q_norm, q_rot = self._prepare_query(q)
        if self.bits == 1:
            return self.score_1bit_fastscan(q, quantized_lut=False, c0=c0)
        all_ids = np.arange(self.n_docs, dtype=np.int32)
        return self.score_multibit_subset(q_c_dot, q_norm, q_rot, all_ids, c0=c0)

    def search(
        self,
        queries: np.ndarray,
        k: int = 10,
        rerank_k: int = 100,
        raw_docs: Optional[np.ndarray] = None,
        quantized_lut: bool = False,
        progressive_msb: bool = True,
        c0: float = 3.0,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        n_q = queries.shape[0]
        out_idx = np.zeros((n_q, k), dtype=np.int32)
        total_refined = 0

        for qi in range(n_q):
            q = queries[qi]
            q_c_dot, q_norm, q_rot = self._prepare_query(q)
            lut = _build_fastscan_lut(q_rot)
            if quantized_lut:
                lo = float(lut.min())
                hi = float(lut.max())
                scale = (hi - lo) / 255.0 if hi > lo else 1.0
                lut_u8 = np.round((lut - lo) / scale).astype(np.uint8)
                acc = lut_u8[self._nibble_idx, self.msb_nibbles].sum(axis=1, dtype=np.int32)
                raw_dot = (acc.astype(np.float32) * scale + lo * (self.rot_dim // 4)) / np.sqrt(float(self.rot_dim))
            else:
                raw_dot = lut[self._nibble_idx, self.msb_nibbles].sum(axis=1) / np.sqrt(float(self.rot_dim))

            est_1 = q_c_dot + self.dot_oc + (self.res_norms * q_norm) * (raw_dot / self.dot_xo_1)

            if self.bits == 1 and raw_docs is None:
                top_ids = np.argpartition(-est_1, k)[:k]
                top_ids = top_ids[np.argsort(-est_1[top_ids], kind="stable")]
                out_idx[qi] = top_ids
            elif self.bits > 1 and progressive_msb and raw_docs is None:
                r = min(rerank_k, self.n_docs)
                cand = np.argpartition(-est_1, r)[:r]
                total_refined += r
                est_b, _ = self.score_multibit_subset(q_c_dot, q_norm, q_rot, cand, c0=c0)
                top_local = np.argpartition(-est_b, k)[:k]
                top_local = top_local[np.argsort(-est_b[top_local], kind="stable")]
                out_idx[qi] = cand[top_local]
            elif raw_docs is not None:
                r = min(rerank_k, self.n_docs)
                cand = np.argpartition(-est_1, r)[:r]
                total_refined += r
                exact_sc = raw_docs[cand] @ q
                top_local = np.argpartition(-exact_sc, k)[:k]
                top_local = top_local[np.argsort(-exact_sc[top_local], kind="stable")]
                out_idx[qi] = cand[top_local]
            else:
                est_b, _ = self.score_all_multibit(q, c0=c0)
                total_refined += self.n_docs
                top_ids = np.argpartition(-est_b, k)[:k]
                top_ids = top_ids[np.argsort(-est_b[top_ids], kind="stable")]
                out_idx[qi] = top_ids

        stats = {"avg_refined_per_query": total_refined / max(n_q, 1)}
        return out_idx, stats


def audit_rabitq_bounds(
    index: RaBitQIndex,
    docs: np.ndarray,
    queries: np.ndarray,
    c0_values: Tuple[float, ...] = (1.9, 3.0, 4.0),
    max_queries: int = 50,
) -> Dict[str, object]:
    """Empirically verify RaBitQ unbiasedness, error-bound coverage, and tightness."""
    n_q = min(max_queries, queries.shape[0])
    all_signed_err = []
    all_abs_err = []
    all_unit_bound = []

    for qi in range(n_q):
        q = queries[qi]
        true_ip = docs @ q
        est_ip, eps_1 = index.score_all_multibit(q, c0=1.0)
        err = est_ip - true_ip
        all_signed_err.append(err)
        all_abs_err.append(np.abs(err))
        all_unit_bound.append(eps_1)

    signed = np.concatenate(all_signed_err)
    abs_err = np.concatenate(all_abs_err)
    unit_b = np.concatenate(all_unit_bound)

    coverage = {}
    for c0 in c0_values:
        bound = c0 * unit_b
        viol_rate = float(np.mean(abs_err > bound))
        theo_upper = float(2.0 * np.exp(-0.5 * c0 * c0))
        tightness_mean = float(np.mean(abs_err) / np.maximum(np.mean(bound), 1e-12))
        tightness_p99 = float(np.percentile(abs_err, 99) / np.maximum(np.percentile(bound, 99), 1e-12))
        coverage[f"c0={c0:.1f}"] = {
            "empirical_violation_rate": viol_rate,
            "theoretical_levy_upper_bound": theo_upper,
            "within_theoretical_bound": viol_rate <= theo_upper + 1e-3,
            "mean_err_to_bound_ratio": tightness_mean,
            "p99_err_to_bound_ratio": tightness_p99,
        }

    return {
        "bits": index.bits,
        "rotation_mode": index.rotation_mode,
        "n_pairs_evaluated": int(signed.size),
        "mean_signed_bias": float(np.mean(signed)),
        "rmse": float(np.sqrt(np.mean(signed ** 2))),
        "mae": float(np.mean(abs_err)),
        "p99_abs_err": float(np.percentile(abs_err, 99)),
        "coverage": coverage,
    }
