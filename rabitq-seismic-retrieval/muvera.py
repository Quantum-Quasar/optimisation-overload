"""Multi-vector retrieval:
1. ExactMaxSimIndex: Exact ColBERT Chamfer/MaxSim baseline.
2. MuveraFDEIndex (NeurIPS 2024): Fixed-Dimensional Encodings via SimHash space partitioning,
   empty-cluster Hamming fill, optional per-bucket projection, single-vector MIPS, and exact MaxSim reranking.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from workloads import exact_chamfer_scores


class ExactMaxSimIndex:
    """Exact brute-force ColBERT MaxSim (Chamfer) baseline."""

    def __init__(self, docs: np.ndarray):
        self.docs = docs.astype(np.float32)  # (N, Ld, D)
        self.n_docs, self.doc_len, self.dim = self.docs.shape

    def bytes_per_doc(self) -> float:
        return float(self.doc_len * self.dim * 4)

    def search(self, queries: np.ndarray, k: int = 10) -> np.ndarray:
        n_q = queries.shape[0]
        out = np.zeros((n_q, k), dtype=np.int32)
        for qi in range(n_q):
            sc = exact_chamfer_scores(self.docs, queries[qi])
            idx = np.argpartition(-sc, k)[:k]
            idx = idx[np.argsort(-sc[idx], kind="stable")]
            out[qi] = idx
        return out


class MuveraFDEIndex:
    """MUVERA Fixed-Dimensional Encoding (FDE) index for multi-vector Chamfer similarity.

    Maps each variable-length document D = {x_1, ..., x_m} and query Q = {q_1, ..., q_l}
    into single vectors FDE(D), FDE(Q) in R^(n_reps * 2^k_sim * d_proj) such that
        <FDE(Q), FDE(D)> approx Chamfer(Q, D) = sum_{q in Q} max_{x in D} <q, x>.
    """

    def __init__(
        self,
        n_reps: int = 8,
        k_sim: int = 4,
        d_proj: Optional[int] = 16,
        fill_empty: bool = True,
        seed: int = 2024,
    ):
        self.n_reps = n_reps
        self.k_sim = k_sim
        self.n_buckets = 1 << k_sim
        self.d_proj = d_proj
        self.fill_empty = fill_empty
        self.seed = seed

        self.dim: int = 0
        self.eff_proj: int = 0
        self.fde_dim: int = 0
        self.hyperplanes: Optional[np.ndarray] = None   # (R, k_sim, D)
        self.proj_mats: Optional[np.ndarray] = None     # (R, D, d_proj) or None
        self.doc_fdes: Optional[np.ndarray] = None      # (N, fde_dim) float32
        self.raw_docs: Optional[np.ndarray] = None      # (N, Ld, D) float32 for exact reranking

        # Precompute Hamming distance table between all bucket pairs [0, B) x [0, B)
        b_arr = np.arange(self.n_buckets, dtype=np.int32)
        xor_mat = b_arr[:, None] ^ b_arr[None, :]
        self._hamming_table = np.array(
            [[bin(int(v)).count("1") for v in row] for row in xor_mat],
            dtype=np.int32,
        )

    def _hash_tokens(self, tokens: np.ndarray, rep: int) -> np.ndarray:
        """Hash tokens (..., D) to SimHash bucket IDs in [0, 2^k_sim)."""
        # (..., D) @ (D, k_sim) -> (..., k_sim)
        proj = tokens @ self.hyperplanes[rep].T
        bits = (proj >= 0.0).astype(np.int32)
        powers = (1 << np.arange(self.k_sim, dtype=np.int32))
        return (bits * powers).sum(axis=-1)

    def encode_docs(self, docs: np.ndarray) -> np.ndarray:
        """Encode (N, Ld, D) multi-vector documents into (N, fde_dim) single-vector FDEs."""
        n_docs, doc_len, dim = docs.shape
        out = np.zeros((n_docs, self.n_reps, self.n_buckets, self.eff_proj), dtype=np.float32)

        for r in range(self.n_reps):
            # Project tokens first (linear, commutes with bucket averaging!)
            if self.proj_mats is not None:
                tok_proj = docs @ self.proj_mats[r]  # (N, Ld, eff_proj)
            else:
                tok_proj = docs

            buckets = self._hash_tokens(docs, r)  # (N, Ld) in [0, B)
            for i in range(n_docs):
                b_ids = buckets[i]  # (Ld,)
                counts = np.bincount(b_ids, minlength=self.n_buckets)
                # Accumulate sums per bucket
                sums = np.zeros((self.n_buckets, self.eff_proj), dtype=np.float32)
                np.add.at(sums, b_ids, tok_proj[i])

                non_empty = counts > 0
                out[i, r, non_empty] = sums[non_empty] / counts[non_empty, None]

                if self.fill_empty and not np.all(non_empty):
                    empty_b = np.where(~non_empty)[0]
                    # For each empty bucket, find document token with minimum Hamming distance
                    # hamming_table[empty_b][:, b_ids] -> (n_empty, Ld)
                    h_dists = self._hamming_table[empty_b][:, b_ids]
                    nearest_tok = np.argmin(h_dists, axis=1)
                    out[i, r, empty_b] = tok_proj[i, nearest_tok]

        return out.reshape(n_docs, self.fde_dim)

    def encode_queries(self, queries: np.ndarray) -> np.ndarray:
        """Encode (Q, Lq, D) multi-vector queries into (Q, fde_dim) single-vector FDEs."""
        n_q = queries.shape[0]
        out = np.zeros((n_q, self.n_reps, self.n_buckets, self.eff_proj), dtype=np.float32)

        for r in range(self.n_reps):
            if self.proj_mats is not None:
                tok_proj = queries @ self.proj_mats[r]  # (Q, Lq, eff_proj)
            else:
                tok_proj = queries

            buckets = self._hash_tokens(queries, r)  # (Q, Lq)
            for qi in range(n_q):
                np.add.at(out[qi, r], buckets[qi], tok_proj[qi])

        out /= float(self.n_reps)
        return out.reshape(n_q, self.fde_dim)

    def fit(self, docs: np.ndarray) -> "MuveraFDEIndex":
        docs = np.asarray(docs, dtype=np.float32)
        self.raw_docs = docs
        self.dim = docs.shape[2]
        self.eff_proj = self.dim if self.d_proj is None else self.d_proj
        self.fde_dim = self.n_reps * self.n_buckets * self.eff_proj

        rng = np.random.default_rng(self.seed)
        self.hyperplanes = rng.normal(0.0, 1.0, size=(self.n_reps, self.k_sim, self.dim)).astype(np.float32)
        if self.d_proj is not None:
            # Random +/- 1 / sqrt(d_proj) AMS/JL projection matrix per repetition
            self.proj_mats = (
                rng.choice([-1.0, 1.0], size=(self.n_reps, self.dim, self.d_proj)).astype(np.float32)
                / np.sqrt(float(self.d_proj))
            )
        else:
            self.proj_mats = None

        self.doc_fdes = self.encode_docs(docs)
        return self

    def fde_bytes_per_doc(self, quantized_int8: bool = False) -> float:
        """Memory footprint of the single-vector FDE index (FP32 or INT8-quantized)."""
        return float(self.fde_dim * (1 if quantized_int8 else 4))

    def search(
        self,
        queries: np.ndarray,
        k: int = 10,
        rerank_k: int = 50,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Retrieve via single-vector MIPS on FDEs, optionally reranking top-rerank_k with exact MaxSim."""
        q_fdes = self.encode_queries(queries)
        fde_scores = q_fdes @ self.doc_fdes.T  # (Q, N)

        n_q = queries.shape[0]
        out = np.zeros((n_q, k), dtype=np.int32)

        for qi in range(n_q):
            sc = fde_scores[qi]
            if rerank_k > 0:
                r = min(rerank_k, sc.shape[0])
                cand = np.argpartition(-sc, r)[:r]
                exact_sc = exact_chamfer_scores(self.raw_docs[cand], queries[qi])
                top_loc = np.argpartition(-exact_sc, k)[:k]
                top_loc = top_loc[np.argsort(-exact_sc[top_loc], kind="stable")]
                out[qi] = cand[top_loc]
            else:
                top = np.argpartition(-sc, k)[:k]
                top = top[np.argsort(-sc[top], kind="stable")]
                out[qi] = top

        return out, {"fde_dim": float(self.fde_dim), "rerank_k": float(rerank_k)}

    def audit_chamfer_correlation(self, queries: np.ndarray, max_queries: int = 30) -> Dict[str, float]:
        """Measure Pearson correlation and relative MAE between FDE inner product and exact Chamfer."""
        n_q = min(max_queries, queries.shape[0])
        q_fdes = self.encode_queries(queries[:n_q])
        fde_scores = q_fdes @ self.doc_fdes.T

        corrs = []
        rel_errs = []
        for qi in range(n_q):
            true_sc = exact_chamfer_scores(self.raw_docs, queries[qi])
            est_sc = fde_scores[qi]
            c = float(np.corrcoef(true_sc, est_sc)[0, 1])
            corrs.append(c)
            rel_errs.append(float(np.mean(np.abs(est_sc - true_sc)) / np.maximum(np.mean(np.abs(true_sc)), 1e-8)))

        return {
            "fde_dim": int(self.fde_dim),
            "mean_pearson_r": float(np.mean(corrs)),
            "mean_relative_mae": float(np.mean(rel_errs)),
        }
