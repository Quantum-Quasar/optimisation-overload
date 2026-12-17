#!/usr/bin/env python3
"""
Hybrid Block-Max WAND (Hybrid BMW) with Certified Dense Upper Bounds.

Implements exact full-corpus hybrid sparse+dense top-k retrieval:
    s(q, d) = alpha * s_sparse(q, d) + (1 - alpha) * s_dense(q, d)

Supports six mathematically certified dense block upper bounds:
  1. trivial   : ||q||_2 * max_{d in B} ||v_d||_2         (= 1.0 for unit vectors)
  2. ball      : q^T c_B + ||q||_2 * R_B                  (Centroid + Euclidean Radius)
  3. cap       : cos(max(0, theta_q - theta_B))           (Spherical Cap / Geodesic)
  4. box       : q^T c_B + sum_i max(q_i r_min_i, q_i r_max_i) (Per-Coordinate Residual Box)
  5. subspace  : q^T c_B + box(V_B^T q, z_min, z_max) + ||P_B^perp q||_2 * R_{B,perp}
                 (Per-Block Local Rank-r Orthogonal Residual-Subspace Bound)
  6. min_env   : min(ball, cap, subspace)                 (Certified Min-Envelope)

Guarantees 100.0% exact full-corpus top-k retrieval (zero false skips) via:
  - Phase 1: Hybrid Block-Max WAND over the query's sparse posting lists (D_q),
             using certified per-doc-block dense upper bounds + suffix-maxes.
  - Phase 2: Certified Dense-Only Closure over remaining corpus blocks (D \\ D_q),
             skipping any block G_g with (1 - alpha) * U_dense(q, G_g) < theta.
"""

from __future__ import annotations

import heapq
import json
import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse

# Conservative IEEE-754 float64 safety margin to prevent floating-point rounding
# from ever causing a false skip.
FP_SAFETY_EPS = 1e-11


# =============================================================================
# 1. Synthetic Corpus Generator (Correlated vs. Orthogonal Sparse/Dense)
# =============================================================================

@dataclass
class HybridCorpus:
    """Synthetic hybrid corpus with sparse TF-IDF/BM25 and dense unit vectors."""
    name: str
    n_docs: int
    vocab_size: int
    dense_dim: int
    sparse_csr: sparse.csr_matrix      # shape (n_docs, vocab_size), float64, L2-normalized rows
    dense_vecs: np.ndarray             # shape (n_docs, dense_dim), float64, unit L2 norm
    queries_sparse: List[Dict[int, float]]
    queries_dense: np.ndarray          # shape (n_queries, dense_dim), float64, unit L2 norm
    dense_topics: np.ndarray           # ground-truth dense topic IDs
    sparse_topics: np.ndarray          # ground-truth sparse topic IDs


def generate_synthetic_corpus(
    regime: str = "correlated",
    n_docs: int = 10_000,
    vocab_size: int = 4_000,
    dense_dim: int = 128,
    n_topics: int = 64,
    n_queries: int = 100,
    seed: int = 42,
) -> HybridCorpus:
    """
    Generate a realistic synthetic hybrid corpus.

    Regimes:
      - 'correlated': Each document's sparse vocabulary and dense embedding are
        generated from the same semantic topic (realistic BEIR / MS MARCO proxy),
        with a decaying low-rank dense manifold + intra-topic spread.
      - 'orthogonal': Sparse and dense topics are drawn independently (zero
        mutual information), testing the audit's adversarial falsification case.
    """
    assert regime in ("correlated", "orthogonal")
    rng = np.random.default_rng(seed)

    # --- Dense topic geometry (realistic decaying spectrum / manifold) ---
    basis_q, _ = np.linalg.qr(rng.standard_normal((dense_dim, dense_dim)))
    dim_scales = np.exp(-np.linspace(0.0, 2.2, dense_dim))
    dim_scales /= np.linalg.norm(dim_scales)

    topic_centers = rng.standard_normal((n_topics, dense_dim)) * dim_scales[None, :]
    topic_centers = topic_centers @ basis_q.T
    topic_centers /= np.linalg.norm(topic_centers, axis=1, keepdims=True)

    # Assign topics
    dense_topics = rng.integers(0, n_topics, size=n_docs)
    if regime == "correlated":
        sparse_topics = dense_topics.copy()
    else:
        sparse_topics = rng.integers(0, n_topics, size=n_docs)

    # Generate dense document embeddings around topic centers (intra-topic cos ~ 0.80)
    noise = rng.standard_normal((n_docs, dense_dim)) * dim_scales[None, :]
    noise = noise @ basis_q.T
    noise /= np.linalg.norm(noise, axis=1, keepdims=True)
    noise_weight = rng.uniform(0.45, 0.70, size=(n_docs, 1))
    dense_vecs = topic_centers[dense_topics] + noise_weight * noise
    dense_vecs /= np.linalg.norm(dense_vecs, axis=1, keepdims=True)

    # --- Sparse lexical geometry (topic Zipfian terms + shared background terms) ---
    n_bg_terms = max(200, vocab_size // 10)
    n_topic_terms = vocab_size - n_bg_terms
    terms_per_topic = max(30, n_topic_terms // n_topics)

    topic_zipf = 1.0 / (np.arange(1, terms_per_topic + 1) ** 0.85)
    topic_zipf /= topic_zipf.sum()
    bg_zipf = 1.0 / (np.arange(1, n_bg_terms + 1) ** 1.05)
    bg_zipf /= bg_zipf.sum()

    topic_vocab = np.zeros((n_topics, terms_per_topic), dtype=np.int32)
    for t in range(n_topics):
        start = (t * (n_topic_terms // n_topics)) % n_topic_terms
        idxs = (start + np.arange(terms_per_topic)) % n_topic_terms
        topic_vocab[t] = n_bg_terms + idxs

    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []

    doc_lens_topic = rng.integers(14, 28, size=n_docs)
    doc_lens_bg = rng.integers(6, 14, size=n_docs)

    for d in range(n_docs):
        st = sparse_topics[d]
        t_terms = rng.choice(topic_vocab[st], size=doc_lens_topic[d], replace=True, p=topic_zipf)
        b_terms = rng.choice(n_bg_terms, size=doc_lens_bg[d], replace=True, p=bg_zipf)
        all_t = np.concatenate([t_terms, b_terms])
        uniq, counts = np.unique(all_t, return_counts=True)
        k1 = 1.2
        tf_sat = (k1 + 1.0) * counts / (counts + k1)
        rows.extend([d] * len(uniq))
        cols.extend(uniq.tolist())
        vals.extend(tf_sat.tolist())

    mat = sparse.csr_matrix(
        (np.array(vals, dtype=np.float64), (np.array(rows, dtype=np.int32), np.array(cols, dtype=np.int32))),
        shape=(n_docs, vocab_size),
    )

    df = np.bincount(mat.indices, minlength=vocab_size).astype(np.float64)
    idf = np.log((n_docs + 1.0) / (df + 1.0)) + 1.0
    mat = mat.multiply(idf[None, :]).tocsr()
    row_norms = np.sqrt(np.asarray(mat.multiply(mat).sum(axis=1)).ravel())
    row_norms[row_norms == 0.0] = 1.0
    mat = sparse.diags(1.0 / row_norms).dot(mat).tocsr()

    # --- Generate Queries ---
    queries_sparse: List[Dict[int, float]] = []
    queries_dense = np.zeros((n_queries, dense_dim), dtype=np.float64)

    for qi in range(n_queries):
        q_dense_topic = int(rng.integers(0, n_topics))
        if regime == "correlated":
            q_sparse_topic = q_dense_topic
        else:
            anchor_doc = int(rng.integers(0, n_docs))
            q_dense_topic = int(dense_topics[anchor_doc])
            q_sparse_topic = int(sparse_topics[anchor_doc])

        q_noise = rng.standard_normal(dense_dim) * dim_scales
        q_noise = q_noise @ basis_q.T
        q_noise /= np.linalg.norm(q_noise)
        qv = topic_centers[q_dense_topic] + 0.40 * q_noise
        qv /= np.linalg.norm(qv)
        queries_dense[qi] = qv

        n_qt = int(rng.integers(3, 6))
        n_qb = int(rng.integers(0, 2))
        qt = rng.choice(topic_vocab[q_sparse_topic], size=n_qt, replace=False, p=topic_zipf)
        if n_qb > 0:
            qb = rng.choice(n_bg_terms, size=n_qb, replace=False, p=bg_zipf)
            q_terms = np.concatenate([qt, qb])
        else:
            q_terms = qt
        q_weights = idf[q_terms]
        q_weights = q_weights / np.linalg.norm(q_weights)
        queries_sparse.append({int(t): float(w) for t, w in zip(q_terms, q_weights)})

    return HybridCorpus(
        name=f"synthetic_{regime}",
        n_docs=n_docs,
        vocab_size=vocab_size,
        dense_dim=dense_dim,
        sparse_csr=mat,
        dense_vecs=dense_vecs,
        queries_sparse=queries_sparse,
        queries_dense=queries_dense,
        dense_topics=dense_topics,
        sparse_topics=sparse_topics,
    )


# =============================================================================
# 2. Document Ordering & Co-Clustering (Unclustered vs. Jointly Co-Clustered)
# =============================================================================

def _spherical_kmeans(X: np.ndarray, n_clusters: int, n_iters: int = 15, seed: int = 0) -> np.ndarray:
    """Fast vectorized spherical k-means++ returning cluster assignments in [0, n_clusters)."""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    Xn = X / norms

    centroids = np.empty((n_clusters, d), dtype=np.float64)
    idx0 = int(rng.integers(0, n))
    centroids[0] = Xn[idx0]
    min_dist_sq = np.maximum(0.0, 2.0 - 2.0 * (Xn @ centroids[0]))

    for c in range(1, n_clusters):
        s = min_dist_sq.sum()
        if s <= 1e-12:
            idx = int(rng.integers(0, n))
        else:
            idx = int(rng.choice(n, p=min_dist_sq / s))
        centroids[c] = Xn[idx]
        dist_sq = np.maximum(0.0, 2.0 - 2.0 * (Xn @ centroids[c]))
        min_dist_sq = np.minimum(min_dist_sq, dist_sq)

    labels = np.zeros(n, dtype=np.int32)
    for _ in range(n_iters):
        sims = Xn @ centroids.T
        new_labels = np.argmax(sims, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(n_clusters):
            mask = labels == c
            if np.any(mask):
                mu = Xn[mask].mean(axis=0)
                nm = np.linalg.norm(mu)
                centroids[c] = mu / nm if nm > 1e-12 else Xn[int(rng.integers(0, n))]
            else:
                centroids[c] = Xn[int(rng.integers(0, n))]
    return labels


def compute_doc_ordering(
    corpus: HybridCorpus,
    layout: str = "coclustered",
    n_clusters: int = 128,
    lexical_weight: float = 0.35,
    seed: int = 42,
) -> np.ndarray:
    """
    Compute a permutation `perm` of [0, n_docs) where new_doc_id = i corresponds
    to original document `perm[i]`.

    Layouts:
      - 'unclustered' : Random permutation (baseline).
      - 'dense_only'  : Spherical k-means on dense embeddings only.
      - 'coclustered' : Joint lexical + dense co-clustering via randomized
                        truncated SVD of the sparse matrix concatenated with
                        dense embeddings, followed by within-cluster 1D
                        principal-axis sorting for contiguous sub-block coherence.
    """
    rng = np.random.default_rng(seed)
    n = corpus.n_docs

    if layout == "unclustered":
        return rng.permutation(n).astype(np.int32)

    if layout == "dense_only":
        features = corpus.dense_vecs
    elif layout == "coclustered":
        proj_dim = 32
        omega = rng.standard_normal((corpus.vocab_size, proj_dim)) / math.sqrt(proj_dim)
        Y = corpus.sparse_csr.dot(omega)
        Q, _ = np.linalg.qr(Y)
        B = corpus.sparse_csr.T.dot(Q)
        Y2 = corpus.sparse_csr.dot(B)
        lex_emb, _ = np.linalg.qr(Y2)
        ln = np.linalg.norm(lex_emb, axis=1, keepdims=True)
        ln[ln == 0.0] = 1.0
        lex_emb = lex_emb / ln

        features = np.hstack([
            math.sqrt(lexical_weight) * lex_emb,
            math.sqrt(1.0 - lexical_weight) * corpus.dense_vecs,
        ])
    else:
        raise ValueError(f"Unknown layout: {layout}")

    labels = _spherical_kmeans(features, n_clusters=n_clusters, n_iters=15, seed=seed)

    cluster_indices = [np.where(labels == c)[0] for c in range(n_clusters)]
    non_empty = [c for c in range(n_clusters) if len(cluster_indices[c]) > 0]

    # Greedy nearest-centroid ordering of clusters
    c_means = np.array([corpus.dense_vecs[cluster_indices[c]].mean(axis=0) for c in non_empty])
    c_norms = np.linalg.norm(c_means, axis=1, keepdims=True)
    c_norms[c_norms == 0.0] = 1.0
    c_means /= c_norms

    visited = np.zeros(len(non_empty), dtype=bool)
    curr = 0
    visited[0] = True
    ordered_c = [non_empty[0]]
    for _ in range(1, len(non_empty)):
        sims = c_means @ c_means[curr]
        sims[visited] = -np.inf
        nxt = int(np.argmax(sims))
        visited[nxt] = True
        ordered_c.append(non_empty[nxt])
        curr = nxt

    order_chunks: List[np.ndarray] = []
    for c in ordered_c:
        idxs = cluster_indices[c]
        if len(idxs) > 2:
            sub = corpus.dense_vecs[idxs]
            centered = sub - sub.mean(axis=0, keepdims=True)
            v = centered[0] if np.linalg.norm(centered[0]) > 1e-12 else rng.standard_normal(centered.shape[1])
            for _ in range(4):
                v = centered.T @ (centered @ v)
                nv = np.linalg.norm(v)
                if nv > 1e-12:
                    v /= nv
            idxs = idxs[np.argsort(centered @ v)]
        order_chunks.append(idxs.astype(np.int32))

    return np.concatenate(order_chunks)


# =============================================================================
# 3. Certified Dense Block Summaries & Upper Bounds
# =============================================================================

class DenseBlockBounds:
    """
    Precomputed certified dense upper-bound envelopes for contiguous doc-blocks
    G_g = [g * block_size, min((g+1) * block_size, n_docs)).
    """

    def __init__(
        self,
        dense_vecs: np.ndarray,
        block_size: int = 64,
        subspace_rank: int = 4,
    ) -> None:
        self.n_docs, self.dim = dense_vecs.shape
        self.block_size = block_size
        self.n_blocks = (self.n_docs + block_size - 1) // block_size
        self.subspace_rank = min(subspace_rank, self.dim)

        self.block_starts = np.arange(self.n_blocks, dtype=np.int32) * block_size
        self.block_ends = np.minimum(self.block_starts + block_size, self.n_docs) - 1  # inclusive

        self.max_norms = np.zeros(self.n_blocks, dtype=np.float64)
        self.centroids = np.zeros((self.n_blocks, self.dim), dtype=np.float64)
        self.radii = np.zeros(self.n_blocks, dtype=np.float64)

        # Spherical cap summaries (for unit vectors)
        self.unit_centroids = np.zeros((self.n_blocks, self.dim), dtype=np.float64)
        self.cos_theta_B = np.zeros(self.n_blocks, dtype=np.float64)
        self.sin_theta_B = np.zeros(self.n_blocks, dtype=np.float64)

        # Per-coordinate residual box summaries
        self.r_min = np.zeros((self.n_blocks, self.dim), dtype=np.float64)
        self.r_max = np.zeros((self.n_blocks, self.dim), dtype=np.float64)

        # Per-block local rank-r orthogonal residual-subspace summaries
        self.V_local = np.zeros((self.n_blocks, self.dim, self.subspace_rank), dtype=np.float64)
        self.z_min = np.zeros((self.n_blocks, self.subspace_rank), dtype=np.float64)
        self.z_max = np.zeros((self.n_blocks, self.subspace_rank), dtype=np.float64)
        self.r_perp = np.zeros(self.n_blocks, dtype=np.float64)

        for g in range(self.n_blocks):
            lo = int(self.block_starts[g])
            hi = int(self.block_ends[g]) + 1
            B_vecs = dense_vecs[lo:hi]

            norms = np.linalg.norm(B_vecs, axis=1)
            self.max_norms[g] = float(norms.max())

            c = B_vecs.mean(axis=0)
            self.centroids[g] = c
            res = B_vecs - c[None, :]
            self.radii[g] = float(np.linalg.norm(res, axis=1).max())

            # Spherical cap
            c_norm = float(np.linalg.norm(c))
            if c_norm > 1e-12:
                c_hat = c / c_norm
                self.unit_centroids[g] = c_hat
                cos_vals = np.clip(B_vecs @ c_hat, -1.0, 1.0)
                min_cos = float(cos_vals.min())
                self.cos_theta_B[g] = min_cos
                self.sin_theta_B[g] = math.sqrt(max(0.0, 1.0 - min_cos * min_cos))
            else:
                self.cos_theta_B[g] = -1.0
                self.sin_theta_B[g] = 0.0

            # Residual coordinate box
            self.r_min[g] = res.min(axis=0)
            self.r_max[g] = res.max(axis=0)

            # Per-block local rank-r SVD: res = (res @ V_g) @ V_g^T + res_perp
            _, _, Vt = np.linalg.svd(res, full_matrices=False)
            r_eff = min(self.subspace_rank, Vt.shape[0])
            Vg = np.zeros((self.dim, self.subspace_rank), dtype=np.float64)
            Vg[:, :r_eff] = Vt[:r_eff].T
            self.V_local[g] = Vg
            Z = res @ Vg  # (|B|, r)
            self.z_min[g] = Z.min(axis=0)
            self.z_max[g] = Z.max(axis=0)
            res_perp = res - Z @ Vg.T
            self.r_perp[g] = float(np.linalg.norm(res_perp, axis=1).max())

    def compute_block_bounds(self, q: np.ndarray, bound_type: str) -> np.ndarray:
        """
        Compute certified dense upper bounds U_dense(q, G_g) for all blocks g = 0..M-1.
        Adds FP_SAFETY_EPS to guarantee zero false skips under float64 rounding.
        """
        q_norm = float(np.linalg.norm(q))

        if bound_type == "trivial":
            return self.max_norms * q_norm + FP_SAFETY_EPS

        q_dot_c = self.centroids @ q  # (M,)

        if bound_type == "ball":
            return q_dot_c + q_norm * self.radii + FP_SAFETY_EPS

        if bound_type == "cap":
            q_hat = q / q_norm if q_norm > 1e-12 else q
            cos_q = np.clip(self.unit_centroids @ q_hat, -1.0, 1.0)
            sin_q = np.sqrt(np.maximum(0.0, 1.0 - cos_q * cos_q))
            raw = cos_q * self.cos_theta_B + sin_q * self.sin_theta_B
            ub = np.where(cos_q >= self.cos_theta_B, 1.0, raw)
            return ub * (q_norm * self.max_norms) + FP_SAFETY_EPS

        if bound_type == "box":
            q_pos = np.maximum(q, 0.0)
            q_neg = np.minimum(q, 0.0)
            box_term = self.r_max @ q_pos + self.r_min @ q_neg
            return q_dot_c + box_term + FP_SAFETY_EPS

        if bound_type == "subspace":
            # q_par[g, j] = (V_local[g]^T q)_j, shape (M, r)
            q_par = np.einsum("mdr,d->mr", self.V_local, q)
            q_par_norm_sq = np.sum(q_par * q_par, axis=1)
            q_perp_norm = np.sqrt(np.maximum(0.0, q_norm * q_norm - q_par_norm_sq))
            sub_box = np.sum(np.maximum(q_par * self.z_min, q_par * self.z_max), axis=1)
            return q_dot_c + sub_box + q_perp_norm * self.r_perp + FP_SAFETY_EPS

        if bound_type == "min_env":
            u_ball = q_dot_c + q_norm * self.radii

            q_hat = q / q_norm if q_norm > 1e-12 else q
            cos_q = np.clip(self.unit_centroids @ q_hat, -1.0, 1.0)
            sin_q = np.sqrt(np.maximum(0.0, 1.0 - cos_q * cos_q))
            u_cap = np.where(cos_q >= self.cos_theta_B, 1.0, cos_q * self.cos_theta_B + sin_q * self.sin_theta_B)
            u_cap = u_cap * (q_norm * self.max_norms)

            q_par = np.einsum("mdr,d->mr", self.V_local, q)
            q_par_norm_sq = np.sum(q_par * q_par, axis=1)
            q_perp_norm = np.sqrt(np.maximum(0.0, q_norm * q_norm - q_par_norm_sq))
            sub_box = np.sum(np.maximum(q_par * self.z_min, q_par * self.z_max), axis=1)
            u_sub = q_dot_c + sub_box + q_perp_norm * self.r_perp

            return np.minimum(np.minimum(u_ball, u_cap), u_sub) + FP_SAFETY_EPS

        raise ValueError(f"Unknown bound_type: {bound_type}")

    def memory_bytes_per_doc(self, bound_type: str, float_bytes: int = 4) -> float:
        """Index metadata overhead in bytes per document (assuming FP32 metadata)."""
        B = self.block_size
        m = self.dim
        r = self.subspace_rank
        if bound_type == "trivial":
            return float_bytes / B
        if bound_type == "ball":
            return (m + 1) * float_bytes / B
        if bound_type == "cap":
            return (m + 2) * float_bytes / B
        if bound_type == "box":
            return (2 * m) * float_bytes / B
        if bound_type == "subspace":
            # centroid (m) + local basis V_B (m*r) + z_min/z_max (2r) + r_perp (1)
            return ((m + m * r + 2 * r + 1) / B) * float_bytes
        if bound_type == "min_env":
            # centroid (m) + R_B (1) + cos/sin (2) + local V_B (m*r) + z_min/z_max (2r) + r_perp (1)
            return ((m + m * r + 2 * r + 4) / B) * float_bytes
        raise ValueError(f"Unknown bound_type: {bound_type}")


# =============================================================================
# 4. Inverted Index with Block-Max Sparse Postings
# =============================================================================

@dataclass
class PostingList:
    """Block-partitioned posting list for a single term."""
    doc_ids: np.ndarray        # sorted int32
    weights: np.ndarray        # float64
    block_max_doc: np.ndarray  # int32, last doc_id in each posting block
    block_max_w: np.ndarray    # float64, max weight in each posting block
    list_max_w: float          # global max weight in this list
    posting_block_size: int


class HybridBMWIndex:
    """
    Exact Hybrid Block-Max WAND index.

    Documents are stored in reordered docID space (0 .. n_docs - 1) so contiguous
    doc-blocks G_g = [g*B, (g+1)*B) are dense-coherent under co-clustering.
    """

    def __init__(
        self,
        corpus: HybridCorpus,
        doc_perm: np.ndarray,
        doc_block_size: int = 64,
        posting_block_size: int = 64,
        subspace_rank: int = 4,
    ) -> None:
        self.n_docs = corpus.n_docs
        self.vocab_size = corpus.vocab_size
        self.dense_dim = corpus.dense_dim
        self.doc_block_size = doc_block_size
        self.posting_block_size = posting_block_size

        self.perm = doc_perm.astype(np.int32)  # perm[new_id] = orig_id
        self.dense_vecs = np.ascontiguousarray(corpus.dense_vecs[self.perm])
        sparse_reordered = corpus.sparse_csr[self.perm].tocsc()

        self.postings: Dict[int, PostingList] = {}
        indptr = sparse_reordered.indptr
        indices = sparse_reordered.indices
        data = sparse_reordered.data

        for term in range(self.vocab_size):
            start, end = int(indptr[term]), int(indptr[term + 1])
            if start == end:
                continue
            dids = np.ascontiguousarray(indices[start:end], dtype=np.int32)
            ws = np.ascontiguousarray(data[start:end], dtype=np.float64)
            n_p = len(dids)
            n_pb = (n_p + posting_block_size - 1) // posting_block_size
            b_max_doc = np.empty(n_pb, dtype=np.int32)
            b_max_w = np.empty(n_pb, dtype=np.float64)
            for b in range(n_pb):
                lo = b * posting_block_size
                hi = min(lo + posting_block_size, n_p)
                b_max_doc[b] = dids[hi - 1]
                b_max_w[b] = ws[lo:hi].max()
            self.postings[term] = PostingList(
                doc_ids=dids,
                weights=ws,
                block_max_doc=b_max_doc,
                block_max_w=b_max_w,
                list_max_w=float(b_max_w.max()),
                posting_block_size=posting_block_size,
            )

        self.dense_bounds = DenseBlockBounds(
            self.dense_vecs,
            block_size=doc_block_size,
            subspace_rank=subspace_rank,
        )

    def search_bruteforce(
        self,
        q_sparse: Dict[int, float],
        q_dense: np.ndarray,
        alpha: float,
        k: int,
    ) -> List[Tuple[float, int]]:
        """
        Exact brute-force hybrid top-k over ALL n_docs documents.
        Returns list of (score, orig_doc_id) sorted descending by (score, -orig_doc_id).
        """
        scores = (1.0 - alpha) * (self.dense_vecs @ q_dense)
        for term, qw in q_sparse.items():
            pl = self.postings.get(term)
            if pl is not None:
                scores[pl.doc_ids] += (alpha * qw) * pl.weights

        if k < self.n_docs:
            kth_val = float(np.partition(scores, self.n_docs - k)[self.n_docs - k])
            top_idx = np.where(scores >= kth_val - 1e-12)[0]
        else:
            top_idx = np.arange(self.n_docs)

        items = [(float(scores[i]), int(self.perm[i])) for i in top_idx]
        items.sort(key=lambda x: (-x[0], x[1]))
        return items[:k]

    def search_hybrid_bmw(
        self,
        q_sparse: Dict[int, float],
        q_dense: np.ndarray,
        alpha: float,
        k: int,
        bound_type: str = "min_env",
        full_corpus_exact: bool = True,
    ) -> Tuple[List[Tuple[float, int]], Dict[str, int]]:
        """
        Exact Hybrid Block-Max WAND retrieval.

        If full_corpus_exact=True, executes:
          - Phase 1: Hybrid BMW over lexical union D_q with certified dense bounds.
          - Phase 2: Certified dense-only closure over D \\ D_q.
        Guarantees 100.0% exact match with full-corpus brute force.
        """
        n_docs = self.n_docs
        B = self.doc_block_size
        one_minus_alpha = 1.0 - alpha

        u_dense = self.dense_bounds.compute_block_bounds(q_dense, bound_type)
        suffix_dense = np.maximum.accumulate(u_dense[::-1])[::-1]

        heap: List[Tuple[float, int]] = []
        theta = -math.inf

        def heap_push(score: float, new_doc_id: int) -> None:
            nonlocal theta
            orig_id = int(self.perm[new_doc_id])
            entry = (score, -orig_id)
            if len(heap) < k:
                heapq.heappush(heap, entry)
                if len(heap) == k:
                    theta = heap[0][0]
            elif entry > heap[0]:
                heapq.heapreplace(heap, entry)
                theta = heap[0][0]

        scored_in_phase1 = np.zeros(n_docs, dtype=bool) if full_corpus_exact else None
        docs_scored_p1 = 0
        blocks_pruned_p1 = 0

        cursors = []
        total_sparse_list_ub = 0.0
        for term, qw in q_sparse.items():
            pl = self.postings.get(term)
            if pl is None:
                continue
            aqw = alpha * qw
            lmax = aqw * pl.list_max_w
            total_sparse_list_ub += lmax
            cursors.append([
                int(pl.doc_ids[0]),     # 0: cur_doc
                0,                      # 1: pos
                0,                      # 2: block_idx
                pl.doc_ids,             # 3: doc_ids
                pl.weights,             # 4: weights
                pl.block_max_doc,       # 5: block_max_doc
                pl.block_max_w,         # 6: block_max_w
                lmax,                   # 7: list UB
                aqw,                    # 8: alpha * qw
                pl.posting_block_size,  # 9: posting block size
                len(pl.doc_ids),        # 10: len(doc_ids)
                len(pl.block_max_doc),  # 11: num posting blocks
            ])

        def advance_cursor_geq(c: list, target: int) -> bool:
            if c[0] >= target:
                return True
            dids = c[3]
            n_p = c[10]
            b_idx = c[2]
            b_max_doc = c[5]
            n_pb = c[11]
            if b_max_doc[b_idx] < target:
                b_idx = int(np.searchsorted(b_max_doc, target, side="left"))
                if b_idx >= n_pb:
                    return False
                c[2] = b_idx
                lo = b_idx * c[9]
            else:
                lo = c[1]
            hi = min((b_idx + 1) * c[9], n_p)
            pos = lo + int(np.searchsorted(dids[lo:hi], target, side="left"))
            if pos >= n_p:
                return False
            c[1] = pos
            c[0] = int(dids[pos])
            return True

        def seek_block_for_doc(c: list, target: int) -> Tuple[float, int]:
            b_max_doc = c[5]
            b_idx = c[2]
            if b_max_doc[b_idx] < target:
                b_idx = int(np.searchsorted(b_max_doc, target, side="left"))
                if b_idx >= c[11]:
                    return 0.0, n_docs
            return c[8] * float(c[6][b_idx]), int(b_max_doc[b_idx])

        dense_vecs = self.dense_vecs
        block_ends = self.dense_bounds.block_ends

        # ---------------------------------------------------------------------
        # Phase 1: Hybrid Block-Max WAND over D_q
        # ---------------------------------------------------------------------
        while cursors:
            cursors.sort(key=lambda x: x[0])

            g_min = cursors[0][0] // B
            dense_suffix_ub = one_minus_alpha * float(suffix_dense[g_min])

            acc = dense_suffix_ub
            p_idx = -1
            for i, c in enumerate(cursors):
                acc += c[7]
                if acc >= theta:
                    p_idx = i
                    break

            if p_idx == -1:
                break

            pivot = cursors[p_idx][0]
            while p_idx + 1 < len(cursors) and cursors[p_idx + 1][0] == pivot:
                p_idx += 1

            g_p = pivot // B
            g_p_end = int(block_ends[g_p])
            dense_block_ub = one_minus_alpha * float(u_dense[g_p])

            # Fast doc-block rejection: even all query terms + block dense UB < theta
            if total_sparse_list_ub + dense_block_ub < theta:
                blocks_pruned_p1 += 1
                next_target = g_p_end + 1
                new_cursors = []
                for c in cursors:
                    if advance_cursor_geq(c, next_target):
                        new_cursors.append(c)
                cursors = new_cursors
                continue

            # Tight Block-Max refinement at pivot
            bm_sparse_ub = 0.0
            min_block_end = g_p_end
            for i in range(p_idx + 1):
                c_ub, c_bend = seek_block_for_doc(cursors[i], pivot)
                bm_sparse_ub += c_ub
                if c_bend < min_block_end:
                    min_block_end = c_bend

            if bm_sparse_ub + dense_block_ub < theta:
                blocks_pruned_p1 += 1
                d_next = min_block_end + 1
                if p_idx + 1 < len(cursors) and cursors[p_idx + 1][0] < d_next:
                    d_next = cursors[p_idx + 1][0]
                if d_next <= pivot:
                    d_next = pivot + 1

                new_cursors = []
                for i, c in enumerate(cursors):
                    if i <= p_idx:
                        if advance_cursor_geq(c, d_next):
                            new_cursors.append(c)
                    else:
                        new_cursors.append(c)
                cursors = new_cursors
                continue

            if cursors[0][0] == pivot:
                sparse_score = 0.0
                for i in range(p_idx + 1):
                    c = cursors[i]
                    sparse_score += c[8] * float(c[4][c[1]])
                dense_score = float(np.dot(dense_vecs[pivot], q_dense))
                total_score = sparse_score + one_minus_alpha * dense_score
                docs_scored_p1 += 1
                if scored_in_phase1 is not None:
                    scored_in_phase1[pivot] = True
                heap_push(total_score, pivot)

                next_target = pivot + 1
                new_cursors = []
                for i, c in enumerate(cursors):
                    if i <= p_idx:
                        if advance_cursor_geq(c, next_target):
                            new_cursors.append(c)
                    else:
                        new_cursors.append(c)
                cursors = new_cursors
            else:
                new_cursors = []
                for i, c in enumerate(cursors):
                    if i < p_idx and c[0] < pivot:
                        if advance_cursor_geq(c, pivot):
                            new_cursors.append(c)
                    else:
                        new_cursors.append(c)
                cursors = new_cursors

        # ---------------------------------------------------------------------
        # Phase 2: Certified Dense-Only Closure over D \ D_q
        # ---------------------------------------------------------------------
        docs_scored_p2 = 0
        blocks_pruned_p2 = 0

        if full_corpus_exact and (one_minus_alpha > 0.0 or len(heap) < k):
            dense_only_ubs = one_minus_alpha * u_dense
            candidate_blocks = np.where(dense_only_ubs >= theta)[0]
            blocks_pruned_p2 = self.dense_bounds.n_blocks - len(candidate_blocks)

            if len(candidate_blocks) > 0:
                order = candidate_blocks[np.argsort(-dense_only_ubs[candidate_blocks])]
                block_starts = self.dense_bounds.block_starts
                for idx_in_order, g in enumerate(order):
                    if float(dense_only_ubs[g]) < theta:
                        blocks_pruned_p2 += len(order) - idx_in_order
                        break
                    lo = int(block_starts[g])
                    hi = int(block_ends[g]) + 1
                    unscored_mask = ~scored_in_phase1[lo:hi]
                    if not np.any(unscored_mask):
                        continue
                    local_ids = np.where(unscored_mask)[0] + lo
                    d_scores = one_minus_alpha * (dense_vecs[local_ids] @ q_dense)
                    docs_scored_p2 += len(local_ids)
                    for doc_id, sc in zip(local_ids, d_scores):
                        sc_f = float(sc)
                        if len(heap) < k or sc_f >= theta:
                            heap_push(sc_f, int(doc_id))

        results = [(sc, -neg_orig) for sc, neg_orig in heap]
        results.sort(key=lambda x: (-x[0], x[1]))

        stats = {
            "docs_scored_phase1": docs_scored_p1,
            "docs_scored_phase2": docs_scored_p2,
            "docs_scored_total": docs_scored_p1 + docs_scored_p2,
            "blocks_pruned_phase1": blocks_pruned_p1,
            "blocks_pruned_phase2": blocks_pruned_p2,
        }
        return results, stats


# =============================================================================
# 5. Empirical Bound Tightness & Full Benchmark Suite
# =============================================================================

def measure_bound_tightness(
    index: HybridBMWIndex,
    queries_dense: np.ndarray,
    bound_types: Sequence[str],
) -> Dict[str, Dict[str, float]]:
    """
    Measure exact excess (U_dense(q, G_g) - max_{d in G_g} q^T v_d) across all
    (query, doc-block) pairs and verify zero bound violations.
    """
    M = index.dense_bounds.n_blocks
    Q = len(queries_dense)

    all_dots = queries_dense @ index.dense_vecs.T  # (Q, N)
    exact_block_max = np.empty((Q, M), dtype=np.float64)
    for g in range(M):
        lo = int(index.dense_bounds.block_starts[g])
        hi = int(index.dense_bounds.block_ends[g]) + 1
        exact_block_max[:, g] = all_dots[:, lo:hi].max(axis=1)

    summary: Dict[str, Dict[str, float]] = {}
    for bt in bound_types:
        excesses = []
        violations = 0
        for qi in range(Q):
            ub = index.dense_bounds.compute_block_bounds(queries_dense[qi], bt)
            diff = ub - exact_block_max[qi]
            violations += int(np.sum(diff < 0.0))
            excesses.append(diff)
        arr = np.concatenate(excesses)
        summary[bt] = {
            "mean_excess": float(arr.mean()),
            "median_excess": float(np.median(arr)),
            "p95_excess": float(np.percentile(arr, 95)),
            "min_slack": float(arr.min()),
            "violations": violations,
            "meta_bytes_per_doc": index.dense_bounds.memory_bytes_per_doc(bt),
        }
    return summary


def run_benchmark(
    n_docs: int = 10_000,
    n_queries: int = 50,
    alphas: Sequence[float] = (0.1, 0.3, 0.5, 0.7, 0.9),
    ks: Sequence[int] = (10, 100),
    regimes: Sequence[str] = ("correlated", "orthogonal"),
    layouts: Sequence[str] = ("unclustered", "coclustered"),
    bounds: Sequence[str] = ("trivial", "ball", "cap", "box", "subspace", "min_env"),
    doc_block_size: int = 64,
    subspace_rank: int = 4,
    seed: int = 42,
    save_json: Optional[str] = "benchmark_results.json",
) -> Dict:
    """
    Run full empirical benchmark & exactness verification across regimes,
    layouts, bounds, alphas, and k values.
    """
    all_results: Dict = {}

    for regime in regimes:
        print(f"\n{'=' * 82}")
        print(f"REGIME: {regime.upper()} (N={n_docs}, Q={n_queries}, B={doc_block_size}, r_local={subspace_rank})")
        print(f"{'=' * 82}")
        corpus = generate_synthetic_corpus(
            regime=regime,
            n_docs=n_docs,
            n_queries=n_queries,
            seed=seed,
        )
        all_results[regime] = {}

        for layout in layouts:
            perm = compute_doc_ordering(corpus, layout=layout, n_clusters=128, seed=seed)
            index = HybridBMWIndex(
                corpus,
                doc_perm=perm,
                doc_block_size=doc_block_size,
                posting_block_size=64,
                subspace_rank=subspace_rank,
            )

            tightness = measure_bound_tightness(index, corpus.queries_dense, bounds)
            print(f"\n--- Layout: {layout} | Bound Tightness (excess over exact block max) ---")
            print(f"{'Bound':<12} {'MeanExcess':>11} {'MedExcess':>11} {'P95Excess':>11} {'Violations':>11} {'Meta B/doc':>11}")
            for bt in bounds:
                t = tightness[bt]
                assert t["violations"] == 0, f"CERTIFICATION FAILURE in {bt}!"
                print(
                    f"{bt:<12} {t['mean_excess']:>11.4f} {t['median_excess']:>11.4f} "
                    f"{t['p95_excess']:>11.4f} {t['violations']:>11d} {t['meta_bytes_per_doc']:>11.2f}"
                )

            bf_cache: Dict[Tuple[float, int], List[List[Tuple[float, int]]]] = {}
            bf_latencies: Dict[Tuple[float, int], Tuple[float, float]] = {}
            for alpha in alphas:
                for k in ks:
                    gt_list = []
                    lats = []
                    for qi in range(n_queries):
                        t0 = time.perf_counter()
                        gt = index.search_bruteforce(corpus.queries_sparse[qi], corpus.queries_dense[qi], alpha, k)
                        lats.append((time.perf_counter() - t0) * 1000.0)
                        gt_list.append(gt)
                    bf_cache[(alpha, k)] = gt_list
                    bf_latencies[(alpha, k)] = (float(np.mean(lats)), float(np.percentile(lats, 95)))

            layout_res = {"tightness": tightness, "runs": {}}

            print(f"\n--- Layout: {layout} | Exact Full-Corpus Hybrid BMW Results ---")
            print(
                f"{'alpha':>5} {'k':>4} {'Bound':<10} {'SkipRate':>9} {'P1Docs':>8} {'P2Docs':>8} "
                f"{'MeanMs':>8} {'P95Ms':>8} {'BF_Ms':>8} {'ExactRec':>9}"
            )

            for k in ks:
                for alpha in alphas:
                    gt_list = bf_cache[(alpha, k)]
                    bf_mean_ms, bf_p95_ms = bf_latencies[(alpha, k)]
                    for bt in bounds:
                        total_scored = 0
                        total_p1 = 0
                        total_p2 = 0
                        lats = []
                        exact_matches = 0

                        for qi in range(n_queries):
                            t0 = time.perf_counter()
                            res, st = index.search_hybrid_bmw(
                                corpus.queries_sparse[qi],
                                corpus.queries_dense[qi],
                                alpha=alpha,
                                k=k,
                                bound_type=bt,
                                full_corpus_exact=True,
                            )
                            lats.append((time.perf_counter() - t0) * 1000.0)
                            total_scored += st["docs_scored_total"]
                            total_p1 += st["docs_scored_phase1"]
                            total_p2 += st["docs_scored_phase2"]

                            gt = gt_list[qi]
                            assert len(res) == len(gt) == k
                            ok = True
                            for (s1, id1), (s2, id2) in zip(res, gt):
                                if abs(s1 - s2) > 1e-10 or (abs(s1 - s2) <= 1e-12 and id1 != id2):
                                    ok = False
                                    break
                            if ok:
                                exact_matches += 1

                        recall = exact_matches / n_queries
                        assert recall == 1.0, (
                            f"EXACTNESS FAILURE: regime={regime}, layout={layout}, "
                            f"alpha={alpha}, k={k}, bound={bt}, recall={recall}"
                        )
                        skip_rate = 1.0 - (total_scored / (n_queries * n_docs))
                        mean_ms = float(np.mean(lats))
                        p95_ms = float(np.percentile(lats, 95))
                        avg_p1 = total_p1 / n_queries
                        avg_p2 = total_p2 / n_queries

                        key = f"a={alpha}_k={k}_{bt}"
                        layout_res["runs"][key] = {
                            "alpha": alpha,
                            "k": k,
                            "bound": bt,
                            "skip_rate": skip_rate,
                            "avg_p1_docs": avg_p1,
                            "avg_p2_docs": avg_p2,
                            "mean_ms": mean_ms,
                            "p95_ms": p95_ms,
                            "bf_mean_ms": bf_mean_ms,
                            "bf_p95_ms": bf_p95_ms,
                            "exact_recall": recall,
                        }
                        print(
                            f"{alpha:>5.1f} {k:>4d} {bt:<10} {skip_rate*100:>8.2f}% {avg_p1:>8.1f} {avg_p2:>8.1f} "
                            f"{mean_ms:>8.2f} {p95_ms:>8.2f} {bf_mean_ms:>8.2f} {recall*100:>8.1f}%"
                        )

            all_results[regime][layout] = layout_res

    if save_json:
        with open(save_json, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2)
        print(f"\nSaved full benchmark results to {save_json}")

    return all_results


if __name__ == "__main__":
    run_benchmark()
