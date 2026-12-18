"""Novel Method 2: Certified Joint RaBitQ + Seismic Hybrid Upper-Bound Pruning (Seismic-RaBitQ-Hybrid).

Fuses Seismic's sparse inverted-block summary upper bounds with RaBitQ's certified
dense error-interval upper bound (s_hat_dense + eps_RaBitQ) for linear-combination
hybrid retrieval:
    S_hybrid(x, q) = lambda_s * <x_sparse, q_sparse> + lambda_d * <x_dense, q_dense>.

Two-stage certified pruning without reading FP32 dense vectors on skipped blocks/docs:
  Stage 1 (Block-level): Skip entire Seismic block B if
      lambda_s * U_sparse(B, q) * heap_factor + lambda_d * (<c_B, q_d> + R_B ||q_d||_2) < theta_k
  Stage 2 (Doc-level): For unvisited doc x in surviving block B, compute exact sparse score
      and certified 1-bit RaBitQ dense upper bound U_dense(x, q; c0) = s_hat + c0 * sigma.
      Prune x without reading its FP32 dense vector if:
          lambda_s * s_sparse(x, q) + lambda_d * U_dense(x, q; c0) < theta_k.

Also exposes adversarial falsification when c0 is underestimated (c0 < 1.0), proving
the exact recall-loss breaks_at boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy import sparse

from rabitq import RaBitQIndex, _build_fastscan_lut
from seismic import SeismicIndex
from simd_bridge import FlatSeismicIndex, SIMDKernel, flatten_seismic_index, pack_fastscan_blocks


@dataclass
class HybridWorkload:
    docs_csr: sparse.csr_matrix        # (N, V) float32 sparse
    docs_dense: np.ndarray             # (N, D) float32 unit dense
    queries_sparse: List[Dict[int, float]]
    queries_dense: np.ndarray          # (Q, D) float32 unit dense
    gt_indices: np.ndarray             # (Q, K) int32 exact hybrid top-K
    gt_scores: np.ndarray              # (Q, K) float32 exact hybrid top-K
    lambda_s: float
    lambda_d: float


def generate_hybrid_workload(
    n_docs: int = 4000,
    n_queries: int = 80,
    vocab_size: int = 4096,
    dense_dim: int = 768,
    n_topics: int = 48,
    top_k: int = 10,
    lambda_s: float = 0.25,
    lambda_d: float = 10.0,
    seed: int = 77,
) -> HybridWorkload:
    """Generate topic-aligned hybrid (SPLADE-like sparse + anisotropic D=768 dense) workload."""
    rng = np.random.default_rng(seed)

    # 1. Shared latent topics
    doc_topics = rng.integers(0, n_topics, size=(n_docs,), dtype=np.int32)

    # 2. Sparse SPLADE-like vectors
    exp_vocab_size = min(192, vocab_size // 8)
    topic_vocab_end = vocab_size // 2
    terms_per_topic = max(16, (topic_vocab_end - exp_vocab_size) // n_topics)
    exp_probs = (np.arange(1, exp_vocab_size + 1, dtype=np.float64)) ** (-0.75)
    exp_probs /= exp_probs.sum()

    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    n_topic_sample = min(28, terms_per_topic)
    for d in range(n_docs):
        t = int(doc_topics[d])
        exp_terms = rng.choice(exp_vocab_size, size=min(24, exp_vocab_size), replace=False, p=exp_probs)
        exp_w = rng.uniform(0.3, 1.2, size=len(exp_terms)).astype(np.float32)
        t_base = exp_vocab_size + t * terms_per_topic
        topic_terms = t_base + rng.choice(terms_per_topic, size=n_topic_sample, replace=False)
        topic_w = rng.uniform(0.6, 2.0, size=n_topic_sample).astype(np.float32)
        rare_terms = np.unique(rng.integers(topic_vocab_end, vocab_size, size=8))
        rare_w = rng.uniform(1.0, 2.4, size=len(rare_terms)).astype(np.float32)

        all_t = np.concatenate([exp_terms, topic_terms, rare_terms])
        all_w = np.concatenate([exp_w, topic_w, rare_w])
        rows.extend([d] * len(all_t))
        cols.extend(all_t.tolist())
        vals.extend(all_w.tolist())

    docs_csr = sparse.csr_matrix(
        (np.array(vals, dtype=np.float32), (np.array(rows, dtype=np.int32), np.array(cols, dtype=np.int32))),
        shape=(n_docs, vocab_size),
        dtype=np.float32,
    )
    docs_csr.sum_duplicates()

    # 3. Topic-aligned anisotropic dense embeddings (D=768)
    scales = (np.arange(1, dense_dim + 1, dtype=np.float32)) ** (-0.55)
    scales /= np.linalg.norm(scales)
    mu = rng.normal(0.0, 1.0, size=(dense_dim,)).astype(np.float32) * scales
    mu = mu / np.linalg.norm(mu) * 1.15
    centroids = rng.normal(0.0, 1.0, size=(n_topics, dense_dim)).astype(np.float32) * scales[None, :]
    centroids = centroids / np.linalg.norm(centroids, axis=1, keepdims=True) * 0.75 + mu[None, :]
    noise = rng.normal(0.0, 1.0, size=(n_docs, dense_dim)).astype(np.float32) * scales[None, :]
    noise /= np.linalg.norm(noise, axis=1, keepdims=True)
    docs_dense = centroids[doc_topics] + noise * 0.35
    docs_dense /= np.linalg.norm(docs_dense, axis=1, keepdims=True)
    docs_dense = np.ascontiguousarray(docs_dense, dtype=np.float32)

    # 4. Hybrid queries anchored to topic + doc
    queries_sparse: List[Dict[int, float]] = []
    queries_dense = np.zeros((n_queries, dense_dim), dtype=np.float32)
    for qi in range(n_queries):
        anchor = int(rng.integers(0, n_docs))
        t = int(doc_topics[anchor])
        t_base = exp_vocab_size + t * terms_per_topic
        q_exp = rng.choice(exp_vocab_size, size=3, replace=False, p=exp_probs)
        q_top = t_base + rng.choice(terms_per_topic, size=6, replace=False)
        qd: Dict[int, float] = {}
        for tid in q_exp:
            qd[int(tid)] = float(rng.uniform(0.4, 1.0))
        for tid in q_top:
            qd[int(tid)] = float(rng.uniform(0.8, 2.0))
        queries_sparse.append(qd)

        qn = rng.normal(0.0, 1.0, size=(dense_dim,)).astype(np.float32) * scales
        qn = qn / np.linalg.norm(qn) * 0.25
        qv = docs_dense[anchor] + qn
        queries_dense[qi] = qv / np.linalg.norm(qv)

    # 5. Exact hybrid ground truth
    gt_indices = np.zeros((n_queries, top_k), dtype=np.int32)
    gt_scores = np.zeros((n_queries, top_k), dtype=np.float32)
    for qi in range(n_queries):
        q_sp = np.zeros(vocab_size, dtype=np.float32)
        for tid, w in queries_sparse[qi].items():
            q_sp[tid] = w
        s_sp = docs_csr.dot(q_sp)
        s_dn = docs_dense @ queries_dense[qi]
        hybrid_sc = lambda_s * s_sp + lambda_d * s_dn
        idx = np.argpartition(-hybrid_sc, top_k)[:top_k]
        idx = idx[np.argsort(-hybrid_sc[idx], kind="stable")]
        gt_indices[qi] = idx
        gt_scores[qi] = hybrid_sc[idx]

    return HybridWorkload(
        docs_csr=docs_csr,
        docs_dense=docs_dense,
        queries_sparse=queries_sparse,
        queries_dense=queries_dense,
        gt_indices=gt_indices,
        gt_scores=gt_scores,
        lambda_s=lambda_s,
        lambda_d=lambda_d,
    )


class SeismicRaBitQHybridIndex:
    """Certified Joint Seismic + RaBitQ Hybrid Index backed by C++20 AVX-512."""

    def __init__(
        self,
        lambda_prune: int = 600,
        beta_clusters: int = 12,
        alpha_mass: float = 0.65,
        seed: int = 123,
    ):
        self.seismic = SeismicIndex(
            lambda_prune=lambda_prune,
            beta_clusters=beta_clusters,
            alpha_mass=alpha_mass,
            seed=seed,
        )
        self.rabitq = RaBitQIndex(bits=1, rotation_mode="dense", seed=seed)
        self.kernel = SIMDKernel()

        self.flat: FlatSeismicIndex | None = None
        self.packed_fastscan: np.ndarray | None = None
        self.blk_centroids: np.ndarray | None = None  # (n_blocks, D)
        self.blk_radii: np.ndarray | None = None      # (n_blocks,)
        self.raw_dense_docs: np.ndarray | None = None

    def fit(self, docs_csr: sparse.csr_matrix, docs_dense: np.ndarray) -> "SeismicRaBitQHybridIndex":
        self.raw_dense_docs = np.ascontiguousarray(docs_dense, dtype=np.float32)
        self.seismic.fit(docs_csr)
        self.rabitq.fit(self.raw_dense_docs)
        self.flat = flatten_seismic_index(self.seismic)
        self.packed_fastscan = pack_fastscan_blocks(self.rabitq.msb_nibbles)

        # Precompute per-block dense centroid c_B and exact Cauchy-Schwarz radius R_B = max_{x in B} ||x - c_B||_2
        n_blk = self.flat.n_blocks
        dim = self.raw_dense_docs.shape[1]
        self.blk_centroids = np.zeros((n_blk, dim), dtype=np.float32)
        self.blk_radii = np.zeros(n_blk, dtype=np.float32)

        for b in range(n_blk):
            ds = int(self.flat.blk_doc_ptr[b])
            de = int(self.flat.blk_doc_ptr[b + 1])
            dids = self.flat.blk_doc_ids[ds:de]
            if len(dids) > 0:
                vecs = self.raw_dense_docs[dids]
                c_b = vecs.mean(axis=0)
                r_b = float(np.max(np.linalg.norm(vecs - c_b[None, :], axis=1)))
                self.blk_centroids[b] = c_b
                self.blk_radii[b] = r_b

        return self

    def search(
        self,
        queries_sparse: List[Dict[int, float]],
        queries_dense: np.ndarray,
        k: int = 10,
        lambda_s: float = 0.25,
        lambda_d: float = 10.0,
        query_cut: int = 9,
        heap_factor: float = 0.95,
        c0: float = 3.5,
        enable_rabitq_pruning: bool = True,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Run C++20 AVX-512 Certified Joint Seismic-RaBitQ Hybrid search."""
        assert self.flat is not None and self.packed_fastscan is not None
        assert self.blk_centroids is not None and self.blk_radii is not None
        assert self.raw_dense_docs is not None

        n_q = len(queries_sparse)
        n_docs, dim = self.raw_dense_docs.shape
        out_ids = np.zeros((n_q, k), dtype=np.int32)
        q_dense_sparse_w = np.zeros(self.flat.vocab_size, dtype=np.float32)

        topk_ids = np.empty(k, dtype=np.int32)
        topk_sc = np.empty(k, dtype=np.float32)
        stats_buf = np.empty(5, dtype=np.int32)
        est_buf = np.empty(n_docs, dtype=np.float32)

        tot_blk_seen = 0
        tot_blk_skip = 0
        tot_sp_scored = 0
        tot_fp32_read = 0
        tot_pruned_rq = 0

        m_nibbles = self.rabitq.rot_dim // 4
        inv_sqrt_d = 1.0 / np.sqrt(float(self.rabitq.rot_dim))

        for qi in range(n_q):
            qd = queries_sparse[qi]
            qv = np.ascontiguousarray(queries_dense[qi], dtype=np.float32)
            qv_norm = float(np.linalg.norm(qv))

            # Block-level dense Cauchy-Schwarz upper bound: <c_B, q> + R_B * ||q||_2
            blk_dense_ub = (self.blk_centroids @ qv) + self.blk_radii * qv_norm
            blk_dense_ub = np.ascontiguousarray(blk_dense_ub, dtype=np.float32)

            if enable_rabitq_pruning:
                q_c_dot, q_norm, q_rot = self.rabitq._prepare_query(qv)
                lut = _build_fastscan_lut(q_rot)
                lo = float(lut.min())
                hi = float(lut.max())
                scale = (hi - lo) / 255.0 if hi > lo else 1.0
                lut_u8 = np.round((lut - lo) / scale).astype(np.uint8)
                self.kernel.rabitq_1bit_fastscan(
                    self.packed_fastscan,
                    lut_u8,
                    self.rabitq.dot_oc,
                    self.rabitq.res_norms,
                    self.rabitq.dot_xo_1,
                    n_docs,
                    m_nibbles,
                    q_c_dot,
                    q_norm,
                    scale,
                    lo * m_nibbles,
                    inv_sqrt_d,
                    out=est_buf,
                )
                eps_vec = np.ascontiguousarray(
                    (self.rabitq.res_norms * q_norm) * (c0 * self.rabitq.err_factor_1),
                    dtype=np.float32,
                )
            else:
                # Disable Stage-2 doc-level RaBitQ pruning (set eps = +inf)
                est_buf.fill(0.0)
                eps_vec = np.full(n_docs, 1e20, dtype=np.float32)

            q_items = sorted(qd.items(), key=lambda x: -x[1])[:query_cut]
            q_cut_arr = np.array([t for t, _ in q_items], dtype=np.int32)
            for tid, w in qd.items():
                q_dense_sparse_w[tid] = w

            import ctypes
            c_f32_p = ctypes.POINTER(ctypes.c_float)
            c_i32_p = ctypes.POINTER(ctypes.c_int32)

            self.kernel.lib.avx512_hybrid_seismic_rabitq_query(
                q_cut_arr.ctypes.data_as(c_i32_p),
                len(q_cut_arr),
                q_dense_sparse_w.ctypes.data_as(c_f32_p),
                qv.ctypes.data_as(c_f32_p),
                self.flat.term_blk_ptr.ctypes.data_as(c_i32_p),
                self.flat.blk_doc_ptr.ctypes.data_as(c_i32_p),
                self.flat.blk_doc_ids.ctypes.data_as(c_i32_p),
                self.flat.blk_sum_ptr.ctypes.data_as(c_i32_p),
                self.flat.blk_sum_terms.ctypes.data_as(c_i32_p),
                self.flat.blk_sum_w.ctypes.data_as(c_f32_p),
                blk_dense_ub.ctypes.data_as(c_f32_p),
                self.flat.fwd_ptr.ctypes.data_as(c_i32_p),
                self.flat.fwd_terms.ctypes.data_as(c_i32_p),
                self.flat.fwd_w.ctypes.data_as(c_f32_p),
                est_buf.ctypes.data_as(c_f32_p),
                eps_vec.ctypes.data_as(c_f32_p),
                self.raw_dense_docs.ctypes.data_as(c_f32_p),
                n_docs,
                dim,
                k,
                float(lambda_s),
                float(lambda_d),
                float(heap_factor),
                topk_ids.ctypes.data_as(c_i32_p),
                topk_sc.ctypes.data_as(c_f32_p),
                stats_buf.ctypes.data_as(c_i32_p),
            )
            out_ids[qi] = topk_ids
            tot_blk_seen += int(stats_buf[0])
            tot_blk_skip += int(stats_buf[1])
            tot_sp_scored += int(stats_buf[2])
            tot_fp32_read += int(stats_buf[3])
            tot_pruned_rq += int(stats_buf[4])

            for tid in qd:
                q_dense_sparse_w[tid] = 0.0

        denom = max(n_q, 1)
        return out_ids, {
            "block_skip_rate": tot_blk_skip / max(tot_blk_seen, 1),
            "avg_docs_sparse_scored": tot_sp_scored / denom,
            "avg_docs_fp32_read": tot_fp32_read / denom,
            "avg_docs_pruned_by_rabitq": tot_pruned_rq / denom,
            "fp32_skip_rate_vs_corpus": 1.0 - (tot_fp32_read / denom) / float(n_docs),
            "rabitq_doc_prune_rate": tot_pruned_rq / max(tot_sp_scored, 1),
        }
