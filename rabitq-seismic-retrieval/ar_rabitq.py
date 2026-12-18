"""Novel Method 1: Anisotropic Residual-Subspace RaBitQ (AR-RaBitQ).

Decomposes centered residuals o = x - c orthogonally into:
  o = U_r alpha_x + o_perp,   where U_r in R^{D x r} spans the top-r principal
  directions of the residual covariance and o_perp in S_r^perp (dim D - r).

Applies energy-allocated split-precision quantization:
  1. Principal subspace (R^r): Unbiased stochastic-rounded b_hi-bit scalar quantization
     (b_hi in {4, 8}), giving E[alpha_hat_x] = alpha_x and Hoeffding sub-Gaussian error.
  2. Orthogonal complement (S_r^perp, dim D - r): Haar-random orthogonal 1-bit RaBitQ
     strictly within S_r^perp, giving exact unbiasedness and Levy concentration scaled
     by ||o_perp||_2 ||q_perp||_2 = sqrt((1 - eta_x)(1 - eta_q)) ||o||_2 ||q_r||_2.

See PROOFS.md for full theorems (Unbiasedness, Exact Variance Reduction Ratio,
Certified Concentration Bound, and Exact Isotropic Crossover Condition).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from rabitq import _build_fastscan_lut, _pack_nibbles


class AnisotropicResidualRaBitQ:
    """Anisotropic Residual-Subspace RaBitQ (AR-RaBitQ)."""

    def __init__(
        self,
        r_principal: int = 108,
        b_hi: int = 8,
        seed: int = 123,
        stochastic_rounding: bool = True,
    ):
        if b_hi not in (4, 8):
            raise ValueError("b_hi must be 4 or 8")
        if r_principal < 0:
            raise ValueError("r_principal must be >= 0")
        self.r = r_principal
        self.b_hi = b_hi
        self.seed = seed
        self.stochastic_rounding = stochastic_rounding

        self.dim: int = 0
        self.d_perp: int = 0
        self.n_docs: int = 0
        self.centroid: Optional[np.ndarray] = None
        self.U_r: Optional[np.ndarray] = None          # (D, r) orthonormal principal basis
        self.Q_perp: Optional[np.ndarray] = None       # (D, D-r) = V_perp @ P_perp.T

        self.dot_oc: Optional[np.ndarray] = None       # (N,)
        # Principal subspace quantized state
        self.alpha_q_codes: Optional[np.ndarray] = None   # (N, r) int8
        self.alpha_scale: Optional[np.ndarray] = None     # (N,) float32 step size s_x
        self.energy_captured_mean: float = 0.0

        # Complement 1-bit RaBitQ state
        self.perp_norms: Optional[np.ndarray] = None      # (N,) ||o_perp||_2
        self.msb_nibbles: Optional[np.ndarray] = None     # (N, d_perp // 4) uint8
        self.dot_xo_perp: Optional[np.ndarray] = None     # (N,) <x_bar_perp, o_tilde_perp>
        self.err_factor_perp: Optional[np.ndarray] = None # (N,)
        self._nibble_idx: Optional[np.ndarray] = None

    def fit(self, docs: np.ndarray, pca_sample: int = 4096) -> "AnisotropicResidualRaBitQ":
        docs = np.asarray(docs, dtype=np.float32)
        self.n_docs, self.dim = docs.shape
        self.d_perp = self.dim - self.r
        assert self.d_perp > 0 and self.d_perp % 4 == 0, (
            f"d_perp = D - r ({self.d_perp}) must be positive and divisible by 4"
        )

        rng = np.random.default_rng(self.seed)
        self.centroid = docs.mean(axis=0).astype(np.float32)
        residuals = docs - self.centroid[None, :]
        self.dot_oc = (residuals @ self.centroid).astype(np.float32)

        # 1. Full orthonormal eigenbasis of residual covariance on deterministic subsample
        n_samp = min(self.n_docs, pca_sample)
        samp_idx = rng.choice(self.n_docs, size=n_samp, replace=False) if n_samp < self.n_docs else np.arange(self.n_docs)
        res_samp = residuals[samp_idx].astype(np.float64)
        cov = (res_samp.T @ res_samp) / float(n_samp)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(-eigvals)
        eigvecs = eigvecs[:, order]  # columns are orthonormal eigenvectors descending by variance

        U_r = eigvecs[:, : self.r]          # (D, r)
        V_perp = eigvecs[:, self.r :]       # (D, D - r)

        # 2. Haar-random orthogonal rotation P_perp in O(D - r) strictly inside complement S_r^perp
        g = rng.normal(0.0, 1.0, size=(self.d_perp, self.d_perp)).astype(np.float64)
        q_mat, r_mat = np.linalg.qr(g)
        signs = np.sign(np.diag(r_mat))
        signs[signs == 0] = 1.0
        P_perp = q_mat * signs[None, :]

        # Combined projection matrix Q_perp = V_perp @ P_perp^T in R^{D x (D - r)}
        self.U_r = np.ascontiguousarray(U_r, dtype=np.float32)
        self.Q_perp = np.ascontiguousarray(V_perp @ P_perp.T, dtype=np.float32)

        # 3. Project residuals into principal subspace and quantize to b_hi bits (unbiased stochastic rounding)
        alpha = residuals @ self.U_r  # (N, r)
        q_max = float((1 << (self.b_hi - 1)) - 1)  # 127 for 8-bit, 7 for 4-bit
        max_abs = np.max(np.abs(alpha), axis=1).astype(np.float32)
        scale = np.maximum(max_abs / q_max, 1e-12).astype(np.float32)
        scaled = alpha / scale[:, None]

        if self.stochastic_rounding:
            lo = np.floor(scaled)
            prob = scaled - lo
            u = rng.uniform(0.0, 1.0, size=scaled.shape).astype(np.float32)
            q_int = lo + (u < prob).astype(np.float32)
        else:
            q_int = np.round(scaled)

        q_int = np.clip(q_int, -q_max, q_max).astype(np.int8)
        self.alpha_q_codes = np.ascontiguousarray(q_int, dtype=np.int8)
        self.alpha_scale = scale

        # Track empirical fraction of residual energy captured in top-r subspace
        total_e = np.sum(residuals * residuals, axis=1)
        par_e = np.sum(alpha * alpha, axis=1)
        self.energy_captured_mean = float(np.mean(par_e / np.maximum(total_e, 1e-12)))

        # 4. Project orthogonal complement directly via Q_perp (since U_r^T V_perp = 0, residuals @ Q_perp == o_perp @ Q_perp)
        o_perp_rot = residuals @ self.Q_perp  # (N, d_perp), exact rotated complement!
        self.perp_norms = np.linalg.norm(o_perp_rot, axis=1).astype(np.float32)
        safe_norms = np.maximum(self.perp_norms, 1e-12)
        o_tilde_perp = o_perp_rot / safe_norms[:, None]

        msb = o_tilde_perp >= 0.0
        self.msb_nibbles = _pack_nibbles(msb)
        self._nibble_idx = np.arange(self.d_perp // 4, dtype=np.int32)

        inv_sqrt_dp = 1.0 / np.sqrt(float(self.d_perp))
        cos_1 = np.abs(o_tilde_perp).sum(axis=1).astype(np.float32) * inv_sqrt_dp
        cos_1 = np.clip(cos_1, 1e-6, 1.0 - 1e-7)
        self.dot_xo_perp = cos_1
        self.err_factor_perp = (
            np.sqrt(np.maximum(0.0, 1.0 - cos_1 ** 2))
            / (cos_1 * np.sqrt(float(self.d_perp - 1)))
        ).astype(np.float32)

        return self

    def effective_bits_per_dim(self) -> float:
        return (self.r * self.b_hi + self.d_perp * 1.0) / float(self.dim)

    def bytes_per_doc(self) -> float:
        code_bytes = (self.r * self.b_hi + self.d_perp) / 8.0
        # Metadata: dot_oc (4B), perp_norm (4B), dot_xo_perp (4B), alpha_scale (4B) = 16 B/doc
        return code_bytes + 16.0

    def score_all(
        self,
        q: np.ndarray,
        c0: float = 3.0,
        bound_mode: str = "deterministic_plus_levy",
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Score all docs against query q and return (est_ip, certified_eps_bound).

        bound_mode:
          - 'deterministic_plus_levy': eps = s_x * ||alpha_q||_1 + c0 * sigma_perp
            (strictly obeys P(|err| > eps) <= 2 exp(-c0^2 / 2)).
          - 'subgaussian': eps = c0 * sqrt((0.5 * s_x * ||alpha_q||_2)^2 + sigma_perp^2)
            (tighter sub-Gaussian convolution bound).
        """
        q = np.asarray(q, dtype=np.float32)
        q_c_dot = float(np.dot(self.centroid, q))
        q_res = q - self.centroid

        # Principal subspace inner product (exact query alpha_q vs quantized alpha_hat_x)
        alpha_q = q_res @ self.U_r  # (r,)
        par_dot = (self.alpha_q_codes.astype(np.float32) @ alpha_q) * self.alpha_scale

        # Complement 1-bit RaBitQ inner product
        q_perp_rot = q_res @ self.Q_perp  # (d_perp,)
        q_perp_norm = float(np.linalg.norm(q_perp_rot))
        if q_perp_norm < 1e-12:
            perp_dot = np.zeros(self.n_docs, dtype=np.float32)
            sigma_perp = np.zeros(self.n_docs, dtype=np.float32)
        else:
            q_perp_unit = q_perp_rot / q_perp_norm
            lut = _build_fastscan_lut(q_perp_unit)
            raw_dot = lut[self._nibble_idx, self.msb_nibbles].sum(axis=1) / np.sqrt(float(self.d_perp))
            est_cos = raw_dot / self.dot_xo_perp
            perp_dot = (self.perp_norms * q_perp_norm) * est_cos
            sigma_perp = (self.perp_norms * q_perp_norm) * self.err_factor_perp

        est_ip = q_c_dot + self.dot_oc + par_dot + perp_dot

        if bound_mode == "deterministic_plus_levy":
            det_par_bound = self.alpha_scale * float(np.sum(np.abs(alpha_q)))
            eps_bound = det_par_bound + c0 * sigma_perp
        elif bound_mode == "subgaussian":
            sigma_par = 0.5 * self.alpha_scale * float(np.linalg.norm(alpha_q))
            eps_bound = c0 * np.sqrt(sigma_par ** 2 + sigma_perp ** 2)
        else:
            raise ValueError(f"Unknown bound_mode: {bound_mode}")

        return est_ip.astype(np.float32), eps_bound.astype(np.float32)

    def search(
        self,
        queries: np.ndarray,
        k: int = 10,
        rerank_k: int = 0,
        raw_docs: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        n_q = queries.shape[0]
        out = np.zeros((n_q, k), dtype=np.int32)
        for qi in range(n_q):
            est, _ = self.score_all(queries[qi], c0=1.0)
            if raw_docs is not None and rerank_k > 0:
                r = min(rerank_k, self.n_docs)
                cand = np.argpartition(-est, r)[:r]
                sc = raw_docs[cand] @ queries[qi]
                loc = np.argpartition(-sc, k)[:k]
                loc = loc[np.argsort(-sc[loc], kind="stable")]
                out[qi] = cand[loc]
            else:
                top_ids = np.argpartition(-est, k)[:k]
                top_ids = top_ids[np.argsort(-est[top_ids], kind="stable")]
                out[qi] = top_ids
        return out


def audit_ar_rabitq_bounds(
    index: AnisotropicResidualRaBitQ,
    docs: np.ndarray,
    queries: np.ndarray,
    c0_values: Tuple[float, ...] = (1.9, 3.0, 4.0),
    max_queries: int = 50,
    bound_mode: str = "deterministic_plus_levy",
) -> Dict[str, object]:
    """Verify AR-RaBitQ exact unbiasedness, RMSE, and certified concentration coverage."""
    n_q = min(max_queries, queries.shape[0])
    signed_list = []
    abs_list = []
    bounds_by_c0: Dict[float, list] = {c0: [] for c0 in c0_values}

    for qi in range(n_q):
        q = queries[qi]
        true_ip = docs @ q
        est_ip, eps_1 = index.score_all(q, c0=1.0, bound_mode=bound_mode)
        err = est_ip - true_ip
        signed_list.append(err)
        abs_list.append(np.abs(err))
        if bound_mode == "deterministic_plus_levy":
            alpha_q = (q - index.centroid) @ index.U_r
            det_par = index.alpha_scale * float(np.sum(np.abs(alpha_q)))
            sig_perp = np.maximum(eps_1 - det_par, 0.0)
            for c0 in c0_values:
                bounds_by_c0[c0].append(det_par + c0 * sig_perp)
        else:
            for c0 in c0_values:
                bounds_by_c0[c0].append(c0 * eps_1)

    signed = np.concatenate(signed_list)
    abs_err = np.concatenate(abs_list)

    coverage = {}
    for c0 in c0_values:
        b_all = np.concatenate(bounds_by_c0[c0])
        viol = float(np.mean(abs_err > b_all))
        theo = float(2.0 * np.exp(-0.5 * c0 * c0))
        coverage[f"c0={c0:.1f}"] = {
            "empirical_violation_rate": viol,
            "theoretical_upper_bound": theo,
            "within_theoretical_bound": viol <= theo + 1e-3,
            "mean_bound": float(np.mean(b_all)),
        }

    return {
        "r_principal": index.r,
        "b_hi": index.b_hi,
        "effective_bits_per_dim": round(index.effective_bits_per_dim(), 4),
        "bytes_per_doc": index.bytes_per_doc(),
        "energy_captured_mean": index.energy_captured_mean,
        "n_pairs_evaluated": int(signed.size),
        "mean_signed_bias": float(np.mean(signed)),
        "rmse": float(np.sqrt(np.mean(signed ** 2))),
        "mae": float(np.mean(abs_err)),
        "coverage": coverage,
    }
