"""Dense retrieval baselines & dead ends:
1. IVF-PQ (4-bit and 8-bit subspaces) with Asymmetric Distance Computation (ADC).
2. Unrotated 1-bit Binary Quantization (BQ) — [NOT PROMISING] dead end on anisotropic embeddings.
3. Matryoshka (MRL) prefix truncation + centered/rotated 1-bit binary rescoring vs naive truncation.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np


def _kmeans_lloyd(x: np.ndarray, k: int, n_iter: int = 12, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Fast deterministic k-means (k-means++ init + Lloyd iterations)."""
    rng = np.random.default_rng(seed)
    n, d = x.shape
    k = min(k, n)
    # Deterministic subsample init for speed + spread
    idx0 = rng.choice(n, size=k, replace=False)
    centroids = x[idx0].copy()

    labels = np.zeros(n, dtype=np.int32)
    x_norm2 = np.sum(x * x, axis=1, keepdims=True)
    for _ in range(n_iter):
        c_norm2 = np.sum(centroids * centroids, axis=1, keepdims=True).T
        dists = x_norm2 + c_norm2 - 2.0 * (x @ centroids.T)
        labels = np.argmin(dists, axis=1).astype(np.int32)
        for c in range(k):
            mask = labels == c
            if np.any(mask):
                centroids[c] = x[mask].mean(axis=0)
    return centroids.astype(np.float32), labels


class IVFPQIndex:
    """IVF-PQ with 4-bit (K_s=16) or 8-bit (K_s=256) subspaces and ADC lookup tables."""

    def __init__(
        self,
        n_lists: int = 64,
        n_subspaces: int = 96,
        subspace_bits: int = 4,
        seed: int = 77,
    ):
        if subspace_bits not in (4, 8):
            raise ValueError("subspace_bits must be 4 or 8")
        self.n_lists = n_lists
        self.n_subspaces = n_subspaces
        self.subspace_bits = subspace_bits
        self.k_sub = 1 << subspace_bits  # 16 or 256
        self.seed = seed

        self.dim: int = 0
        self.d_sub: int = 0
        self.coarse_centroids: Optional[np.ndarray] = None
        self.codebooks: Optional[np.ndarray] = None  # (M, k_sub, d_sub)
        self.lists_doc_ids: List[np.ndarray] = []
        self.lists_codes: List[np.ndarray] = []
        self._m_idx: Optional[np.ndarray] = None

    def fit(self, docs: np.ndarray, train_size: int = 4096) -> "IVFPQIndex":
        docs = np.asarray(docs, dtype=np.float32)
        n, self.dim = docs.shape
        assert self.dim % self.n_subspaces == 0
        self.d_sub = self.dim // self.n_subspaces
        self._m_idx = np.arange(self.n_subspaces, dtype=np.int32)

        rng = np.random.default_rng(self.seed)
        train_idx = rng.choice(n, size=min(train_size, n), replace=False)
        train_x = docs[train_idx]

        # 1. Coarse IVF quantizer
        self.coarse_centroids, _ = _kmeans_lloyd(train_x, self.n_lists, n_iter=10, seed=self.seed)

        # Assign all docs to nearest coarse centroid
        c_norm2 = np.sum(self.coarse_centroids ** 2, axis=1)[None, :]
        d_norm2 = np.sum(docs ** 2, axis=1)[:, None]
        coarse_ids = np.argmin(d_norm2 + c_norm2 - 2.0 * (docs @ self.coarse_centroids.T), axis=1)

        # Compute residuals
        residuals = docs - self.coarse_centroids[coarse_ids]
        train_res = residuals[train_idx]

        # 2. Train M subspace PQ codebooks on residuals
        self.codebooks = np.zeros((self.n_subspaces, self.k_sub, self.d_sub), dtype=np.float32)
        all_codes = np.zeros((n, self.n_subspaces), dtype=np.uint8)

        for m in range(self.n_subspaces):
            s = m * self.d_sub
            e = s + self.d_sub
            cb, _ = _kmeans_lloyd(train_res[:, s:e], self.k_sub, n_iter=8, seed=self.seed + m + 1)
            self.codebooks[m] = cb
            # Encode all docs for subspace m
            sub_x = residuals[:, s:e]
            cb_n2 = np.sum(cb * cb, axis=1)[None, :]
            x_n2 = np.sum(sub_x * sub_x, axis=1)[:, None]
            all_codes[:, m] = np.argmin(x_n2 + cb_n2 - 2.0 * (sub_x @ cb.T), axis=1).astype(np.uint8)

        # 3. Build inverted lists
        self.lists_doc_ids = []
        self.lists_codes = []
        for lid in range(self.n_lists):
            ids = np.where(coarse_ids == lid)[0].astype(np.int32)
            self.lists_doc_ids.append(ids)
            self.lists_codes.append(all_codes[ids])

        return self

    def bytes_per_doc(self) -> float:
        """Packed PQ code bytes + 4-byte doc ID per posting."""
        code_bytes = (self.n_subspaces * self.subspace_bits) / 8.0
        return code_bytes + 4.0

    def search(
        self,
        queries: np.ndarray,
        k: int = 10,
        nprobe: int = 8,
        rerank_k: int = 0,
        raw_docs: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """IVF-PQ search via ADC inner-product lookup tables."""
        n_q = queries.shape[0]
        out_idx = np.zeros((n_q, k), dtype=np.int32)
        c_norm2 = np.sum(self.coarse_centroids ** 2, axis=1)

        for qi in range(n_q):
            q = queries[qi]
            q_dots_c = self.coarse_centroids @ q
            # Nearest coarse centroids by L2 (equivalent to max IP on unit sphere, but general)
            q_c_dists = c_norm2 - 2.0 * q_dots_c
            probe_lists = np.argpartition(q_c_dists, min(nprobe, self.n_lists - 1))[:nprobe]

            # Precompute query subspace LUT: <q_m, cb[m, j]> (exact for IP: <c + r, q> = <c, q> + sum_m <r_m, q_m>)
            q_sub = q.reshape(self.n_subspaces, self.d_sub)  # (M, d_sub)
            # (M, k_sub, d_sub) x (M, d_sub) -> (M, k_sub)
            adc_lut = np.einsum("mkd,md->mk", self.codebooks, q_sub)

            cand_ids_list = []
            cand_scores_list = []
            for lid in probe_lists:
                ids = self.lists_doc_ids[lid]
                if len(ids) == 0:
                    continue
                codes = self.lists_codes[lid]  # (L, M)
                res_scores = adc_lut[self._m_idx, codes].sum(axis=1)
                scores = float(q_dots_c[lid]) + res_scores
                cand_ids_list.append(ids)
                cand_scores_list.append(scores)

            all_ids = np.concatenate(cand_ids_list)
            all_scores = np.concatenate(cand_scores_list)

            if rerank_k > 0 and raw_docs is not None:
                r = min(rerank_k, len(all_ids))
                top_r = np.argpartition(-all_scores, r)[:r]
                cand_r = all_ids[top_r]
                exact_sc = raw_docs[cand_r] @ q
                top_k_loc = np.argpartition(-exact_sc, k)[:k]
                top_k_loc = top_k_loc[np.argsort(-exact_sc[top_k_loc], kind="stable")]
                out_idx[qi] = cand_r[top_k_loc]
            else:
                kk = min(k, len(all_ids))
                top_k_loc = np.argpartition(-all_scores, kk)[:kk]
                top_k_loc = top_k_loc[np.argsort(-all_scores[top_k_loc], kind="stable")]
                out_idx[qi, :kk] = all_ids[top_k_loc]

        return out_idx


class UnrotatedBinaryIndex:
    """[NOT PROMISING] Unrotated 1-bit Binary Quantization (sign(x) without centering/rotation).

    Demonstrates catastrophic Hamming collision on anisotropic narrow-cone embeddings.
    """

    def __init__(self, centered: bool = False):
        self.centered = centered
        self.mean: Optional[np.ndarray] = None
        self.packed_bits: Optional[np.ndarray] = None
        self.dim: int = 0
        self._popcnt_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

    def fit(self, docs: np.ndarray) -> "UnrotatedBinaryIndex":
        self.dim = docs.shape[1]
        if self.centered:
            self.mean = docs.mean(axis=0).astype(np.float32)
            x = docs - self.mean[None, :]
        else:
            self.mean = np.zeros(self.dim, dtype=np.float32)
            x = docs
        bits = (x >= 0.0).astype(np.uint8)
        self.packed_bits = np.packbits(bits, axis=1)
        return self

    def bytes_per_doc(self) -> float:
        return self.dim / 8.0

    def sign_collision_rate(self) -> float:
        """Fraction of coordinate-bit entries identical to the modal sign bit across the corpus."""
        bits = np.unpackbits(self.packed_bits, axis=1)[:, : self.dim]
        p1 = bits.mean(axis=0)
        return float(np.mean(np.maximum(p1, 1.0 - p1)))

    def search(self, queries: np.ndarray, k: int = 10, rerank_k: int = 0, raw_docs: Optional[np.ndarray] = None) -> np.ndarray:
        n_q = queries.shape[0]
        out_idx = np.zeros((n_q, k), dtype=np.int32)
        q_shifted = queries - self.mean[None, :]
        q_packed = np.packbits((q_shifted >= 0.0).astype(np.uint8), axis=1)

        for qi in range(n_q):
            xor = np.bitwise_xor(self.packed_bits, q_packed[qi][None, :])
            hamming = self._popcnt_lut[xor].sum(axis=1)
            if rerank_k > 0 and raw_docs is not None:
                r = min(rerank_k, len(hamming))
                cand = np.argpartition(hamming, r)[:r]
                sc = raw_docs[cand] @ queries[qi]
                top = np.argpartition(-sc, k)[:k]
                top = top[np.argsort(-sc[top], kind="stable")]
                out_idx[qi] = cand[top]
            else:
                top = np.argpartition(hamming, k)[:k]
                top = top[np.argsort(hamming[top], kind="stable")]
                out_idx[qi] = top
        return out_idx


class MRLRetriever:
    """Matryoshka (MRL) prefix retrieval with optional full-dim binary or FP32 rescoring."""

    def __init__(self, prefix_dim: int = 128):
        self.prefix_dim = prefix_dim
        self.docs_prefix: Optional[np.ndarray] = None
        self.docs_full: Optional[np.ndarray] = None
        self.full_mean: Optional[np.ndarray] = None
        self.full_bits: Optional[np.ndarray] = None
        self._popcnt_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

    def fit(self, docs: np.ndarray) -> "MRLRetriever":
        self.docs_full = docs.astype(np.float32)
        pref = docs[:, : self.prefix_dim].astype(np.float32)
        self.docs_prefix = pref / np.maximum(np.linalg.norm(pref, axis=1, keepdims=True), 1e-12)
        # Centered 1-bit binary codes over full dimension for lightweight rescoring
        self.full_mean = docs.mean(axis=0).astype(np.float32)
        self.full_bits = np.packbits((docs >= self.full_mean[None, :]).astype(np.uint8), axis=1)
        return self

    def bytes_per_doc(self, rescore_mode: str = "none") -> float:
        prefix_bytes = self.prefix_dim * 4.0
        if rescore_mode == "none":
            return prefix_bytes
        if rescore_mode == "binary":
            return prefix_bytes + self.docs_full.shape[1] / 8.0
        if rescore_mode == "fp32":
            return self.docs_full.shape[1] * 4.0
        raise ValueError(rescore_mode)

    def search(
        self,
        queries: np.ndarray,
        k: int = 10,
        rescore_mode: str = "none",
        shortlist_k: int = 100,
    ) -> np.ndarray:
        """Search using prefix_dim shortlist, optionally rescoring with full-dim binary or FP32."""
        q_pref = queries[:, : self.prefix_dim].astype(np.float32)
        q_pref = q_pref / np.maximum(np.linalg.norm(q_pref, axis=1, keepdims=True), 1e-12)
        coarse_scores = q_pref @ self.docs_prefix.T  # (Q, N)

        n_q = queries.shape[0]
        out_idx = np.zeros((n_q, k), dtype=np.int32)

        if rescore_mode == "binary":
            q_bits = np.packbits((queries >= self.full_mean[None, :]).astype(np.uint8), axis=1)

        for qi in range(n_q):
            sc = coarse_scores[qi]
            if rescore_mode == "none":
                top = np.argpartition(-sc, k)[:k]
                top = top[np.argsort(-sc[top], kind="stable")]
                out_idx[qi] = top
            elif rescore_mode == "binary":
                r = min(shortlist_k, sc.shape[0])
                cand = np.argpartition(-sc, r)[:r]
                xor = np.bitwise_xor(self.full_bits[cand], q_bits[qi][None, :])
                ham = self._popcnt_lut[xor].sum(axis=1)
                top_loc = np.argpartition(ham, k)[:k]
                top_loc = top_loc[np.argsort(ham[top_loc], kind="stable")]
                out_idx[qi] = cand[top_loc]
            elif rescore_mode == "fp32":
                r = min(shortlist_k, sc.shape[0])
                cand = np.argpartition(-sc, r)[:r]
                exact_sc = self.docs_full[cand] @ queries[qi]
                top_loc = np.argpartition(-exact_sc, k)[:k]
                top_loc = top_loc[np.argsort(-exact_sc[top_loc], kind="stable")]
                out_idx[qi] = cand[top_loc]
            else:
                raise ValueError(f"Unknown rescore_mode: {rescore_mode}")

        return out_idx
