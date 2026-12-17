"""Deterministic workload generators for dense, MRL, learned-sparse, and multi-vector retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy import sparse


@dataclass
class DenseWorkload:
    docs: np.ndarray          # (N, D) float32 unit vectors
    queries: np.ndarray       # (Q, D) float32 unit vectors
    cluster_ids: np.ndarray   # (N,) int32
    gt_indices: np.ndarray    # (Q, K) int32 exact top-K indices
    gt_scores: np.ndarray     # (Q, K) float32 exact top-K inner products


@dataclass
class MRLWorkload:
    docs: np.ndarray             # (N, D) float32 unit vectors
    head_queries: np.ndarray     # (Qh, D) float32 unit vectors
    tail_queries: np.ndarray     # (Qt, D) float32 unit vectors
    head_gt: np.ndarray          # (Qh, K) int32
    tail_gt: np.ndarray          # (Qt, K) int32


@dataclass
class SparseWorkload:
    docs_csr: sparse.csr_matrix        # (N, V) float32 non-negative
    head_queries: List[Dict[int, float]]
    tail_queries: List[Dict[int, float]]
    head_gt: np.ndarray                # (Qh, K) int32
    tail_gt: np.ndarray                # (Qt, K) int32
    doc_topics: np.ndarray             # (N,) int32
    vocab_size: int


@dataclass
class MultiVectorWorkload:
    docs: np.ndarray          # (N, Ld, D) float32 unit token vectors
    queries: np.ndarray       # (Q, Lq, D) float32 unit token vectors
    gt_indices: np.ndarray    # (Q, K) int32 exact Chamfer/MaxSim top-K
    gt_scores: np.ndarray     # (Q, K) float32 exact Chamfer/MaxSim top-K


def _unit_noise(rng: np.random.Generator, shape: Tuple[int, ...]) -> np.ndarray:
    z = rng.normal(0.0, 1.0, size=shape).astype(np.float32)
    return z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-12)


def exact_topk_dense(docs: np.ndarray, queries: np.ndarray, k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact inner-product top-k indices and scores."""
    scores = queries @ docs.T
    idx = np.argpartition(-scores, k, axis=1)[:, :k]
    row = np.arange(queries.shape[0])[:, None]
    top_scores = scores[row, idx]
    order = np.argsort(-top_scores, axis=1)
    return idx[row, order].astype(np.int32), top_scores[row, order].astype(np.float32)


def generate_anisotropic_dense(
    n_docs: int = 10000,
    n_queries: int = 200,
    dim: int = 768,
    n_clusters: int = 64,
    top_k: int = 10,
    seed: int = 42,
) -> DenseWorkload:
    """Generate realistic anisotropic clustered embeddings (D=768) mimicking transformer encoders."""
    rng = np.random.default_rng(seed)

    scales = (np.arange(1, dim + 1, dtype=np.float32)) ** (-0.55)
    scales = scales / np.linalg.norm(scales)

    mu = rng.normal(0.0, 1.0, size=(dim,)).astype(np.float32) * scales
    mu = mu / np.linalg.norm(mu) * 1.15

    centroids = rng.normal(0.0, 1.0, size=(n_clusters, dim)).astype(np.float32) * scales[None, :]
    centroids = centroids / np.linalg.norm(centroids, axis=1, keepdims=True) * 0.75
    centroids = centroids + mu[None, :]

    cluster_ids = rng.integers(0, n_clusters, size=(n_docs,), dtype=np.int32)
    cluster_sigmas = rng.uniform(0.18, 0.45, size=(n_clusters,)).astype(np.float32)

    noise = rng.normal(0.0, 1.0, size=(n_docs, dim)).astype(np.float32) * scales[None, :]
    noise = noise / np.linalg.norm(noise, axis=1, keepdims=True)
    docs = centroids[cluster_ids] + noise * cluster_sigmas[cluster_ids, None]
    docs = docs / np.linalg.norm(docs, axis=1, keepdims=True)

    q_anchors = rng.integers(0, n_docs, size=(n_queries,))
    q_noise = rng.normal(0.0, 1.0, size=(n_queries, dim)).astype(np.float32) * scales[None, :]
    q_noise = q_noise / np.linalg.norm(q_noise, axis=1, keepdims=True) * 0.22
    queries = docs[q_anchors] + q_noise
    queries = queries / np.linalg.norm(queries, axis=1, keepdims=True)

    gt_idx, gt_scores = exact_topk_dense(docs, queries, k=top_k)
    return DenseWorkload(
        docs=docs.astype(np.float32),
        queries=queries.astype(np.float32),
        cluster_ids=cluster_ids,
        gt_indices=gt_idx,
        gt_scores=gt_scores,
    )


def generate_mrl_workload(
    n_docs: int = 10000,
    n_head_queries: int = 150,
    n_tail_queries: int = 100,
    dim: int = 768,
    n_coarse_topics: int = 24,
    top_k: int = 10,
    seed: int = 43,
) -> MRLWorkload:
    """Generate Matryoshka-structured D=768 embeddings with head and tail query slices."""
    rng = np.random.default_rng(seed)

    coarse_centers = _unit_noise(rng, (n_coarse_topics, 64))
    sub_per_coarse = 8
    n_sub = n_coarse_topics * sub_per_coarse
    sub_centers = _unit_noise(rng, (n_sub, 64))

    ent_per_sub = 4
    n_entities = n_sub * ent_per_sub
    ent_centers = _unit_noise(rng, (n_entities, dim - 128))

    doc_coarse = rng.integers(0, n_coarse_topics, size=(n_docs,))
    doc_sub = doc_coarse * sub_per_coarse + rng.integers(0, sub_per_coarse, size=(n_docs,))
    doc_ent = doc_sub * ent_per_sub + rng.integers(0, ent_per_sub, size=(n_docs,))

    docs = np.zeros((n_docs, dim), dtype=np.float32)
    b0 = coarse_centers[doc_coarse] + 0.30 * _unit_noise(rng, (n_docs, 64))
    b0 /= np.linalg.norm(b0, axis=1, keepdims=True)
    b1 = sub_centers[doc_sub] + 0.32 * _unit_noise(rng, (n_docs, 64))
    b1 /= np.linalg.norm(b1, axis=1, keepdims=True)
    b2 = ent_centers[doc_ent] + 0.30 * _unit_noise(rng, (n_docs, dim - 128))
    b2 /= np.linalg.norm(b2, axis=1, keepdims=True)

    docs[:, :64] = b0 * np.sqrt(0.50)
    docs[:, 64:128] = b1 * np.sqrt(0.30)
    docs[:, 128:] = b2 * np.sqrt(0.20)
    docs /= np.linalg.norm(docs, axis=1, keepdims=True)

    h_idx = rng.integers(0, n_docs, size=(n_head_queries,))
    head_q = docs[h_idx] + 0.25 * _unit_noise(rng, (n_head_queries, dim))
    head_q /= np.linalg.norm(head_q, axis=1, keepdims=True)

    t_idx = rng.integers(0, n_docs, size=(n_tail_queries,))
    tail_q = np.zeros((n_tail_queries, dim), dtype=np.float32)
    tail_q[:, :64] = coarse_centers[doc_coarse[t_idx]] * np.sqrt(0.08)
    tail_q[:, 64:128] = _unit_noise(rng, (n_tail_queries, 64)) * np.sqrt(0.04)
    tail_ent = ent_centers[doc_ent[t_idx]] + 0.20 * _unit_noise(rng, (n_tail_queries, dim - 128))
    tail_ent /= np.linalg.norm(tail_ent, axis=1, keepdims=True)
    tail_q[:, 128:] = tail_ent * np.sqrt(0.88)
    tail_q /= np.linalg.norm(tail_q, axis=1, keepdims=True)

    head_gt, _ = exact_topk_dense(docs, head_q, k=top_k)
    tail_gt, _ = exact_topk_dense(docs, tail_q, k=top_k)

    return MRLWorkload(
        docs=docs,
        head_queries=head_q,
        tail_queries=tail_q,
        head_gt=head_gt,
        tail_gt=tail_gt,
    )


def generate_splade_sparse_workload(
    n_docs: int = 8000,
    n_head_queries: int = 120,
    n_tail_queries: int = 60,
    vocab_size: int = 8192,
    n_topics: int = 64,
    top_k: int = 10,
    seed: int = 44,
) -> SparseWorkload:
    """Generate realistic Zipfian learned-sparse (SPLADE-like) documents and queries."""
    rng = np.random.default_rng(seed)

    doc_topics = rng.integers(0, n_topics, size=(n_docs,), dtype=np.int32)
    exp_vocab_size = min(256, vocab_size // 8)
    topic_vocab_end = vocab_size // 2
    terms_per_topic = max(16, (topic_vocab_end - exp_vocab_size) // n_topics)

    exp_probs = (np.arange(1, exp_vocab_size + 1, dtype=np.float64)) ** (-0.75)
    exp_probs /= exp_probs.sum()

    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    doc_rare_terms: List[np.ndarray] = []

    n_topic_sample = min(35, terms_per_topic)
    for d in range(n_docs):
        t = int(doc_topics[d])
        exp_terms = rng.choice(exp_vocab_size, size=min(35, exp_vocab_size), replace=False, p=exp_probs)
        exp_w = rng.uniform(0.4, 1.4, size=len(exp_terms)).astype(np.float32)

        t_base = exp_vocab_size + t * terms_per_topic
        topic_terms = t_base + rng.choice(terms_per_topic, size=n_topic_sample, replace=False)
        topic_w = rng.uniform(0.6, 2.2, size=n_topic_sample).astype(np.float32)

        rare_terms = np.unique(rng.integers(topic_vocab_end, vocab_size, size=10))
        rare_w = rng.uniform(1.2, 2.8, size=len(rare_terms)).astype(np.float32)
        doc_rare_terms.append(rare_terms)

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

    head_queries: List[Dict[int, float]] = []
    for _ in range(n_head_queries):
        t = int(rng.integers(0, n_topics))
        t_base = exp_vocab_size + t * terms_per_topic
        q_exp = rng.choice(exp_vocab_size, size=4, replace=False, p=exp_probs)
        q_top = t_base + rng.choice(terms_per_topic, size=6, replace=False)
        q_dict: Dict[int, float] = {}
        for tid in q_exp:
            q_dict[int(tid)] = float(rng.uniform(0.5, 1.2))
        for tid in q_top:
            q_dict[int(tid)] = float(rng.uniform(0.8, 2.0))
        head_queries.append(q_dict)

    tail_queries: List[Dict[int, float]] = []
    for _ in range(n_tail_queries):
        anchor_doc = int(rng.integers(0, n_docs))
        t = int(doc_topics[anchor_doc])
        t_base = exp_vocab_size + t * terms_per_topic
        q_exp = rng.choice(exp_vocab_size, size=2, replace=False, p=exp_probs)
        q_top = t_base + rng.choice(terms_per_topic, size=2, replace=False)
        rares = doc_rare_terms[anchor_doc]
        q_rare = rng.choice(rares, size=min(4, len(rares)), replace=False)
        q_dict = {}
        for tid in q_exp:
            q_dict[int(tid)] = float(rng.uniform(0.4, 0.9))
        for tid in q_top:
            q_dict[int(tid)] = float(rng.uniform(0.5, 1.1))
        for tid in q_rare:
            q_dict[int(tid)] = float(rng.uniform(1.8, 3.0))
        tail_queries.append(q_dict)

    def _exact_sparse_gt(queries: List[Dict[int, float]]) -> np.ndarray:
        gt = np.zeros((len(queries), top_k), dtype=np.int32)
        for qi, qd in enumerate(queries):
            q_vec = np.zeros(vocab_size, dtype=np.float32)
            for tid, w in qd.items():
                q_vec[tid] = w
            scores = docs_csr.dot(q_vec)
            idx = np.argpartition(-scores, top_k)[:top_k]
            idx = idx[np.argsort(-scores[idx], kind="stable")]
            gt[qi] = idx
        return gt

    return SparseWorkload(
        docs_csr=docs_csr,
        head_queries=head_queries,
        tail_queries=tail_queries,
        head_gt=_exact_sparse_gt(head_queries),
        tail_gt=_exact_sparse_gt(tail_queries),
        doc_topics=doc_topics,
        vocab_size=vocab_size,
    )


def exact_chamfer_scores(docs: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Exact ColBERT MaxSim (Chamfer) similarity between query (Lq, D) and docs (N, Ld, D)."""
    sim = np.einsum("nld,qd->nlq", docs, query, optimize=True)
    return sim.max(axis=1).sum(axis=1)


def generate_multivector_workload(
    n_docs: int = 2000,
    n_queries: int = 100,
    doc_len: int = 48,
    query_len: int = 16,
    dim: int = 128,
    n_topics: int = 32,
    top_k: int = 10,
    seed: int = 45,
) -> MultiVectorWorkload:
    """Generate ColBERT-style multi-vector documents and queries in R^128."""
    rng = np.random.default_rng(seed)

    n_filler = 16
    tokens_per_topic = 8
    total_clusters = n_filler + n_topics * tokens_per_topic
    centroids = _unit_noise(rng, (total_clusters, dim))

    doc_topics = rng.integers(0, n_topics, size=(n_docs,), dtype=np.int32)
    docs = np.zeros((n_docs, doc_len, dim), dtype=np.float32)

    n_content = min(24, doc_len - 8)
    n_fill = doc_len - n_content
    for i in range(n_docs):
        t = int(doc_topics[i])
        t_start = n_filler + t * tokens_per_topic
        c_ids = t_start + rng.integers(0, tokens_per_topic, size=n_content)
        f_ids = rng.integers(0, n_filler, size=n_fill)
        tok_ids = np.concatenate([c_ids, f_ids])
        vecs = centroids[tok_ids] + 0.35 * _unit_noise(rng, (doc_len, dim))
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        docs[i] = vecs

    queries = np.zeros((n_queries, query_len, dim), dtype=np.float32)
    q_content = min(12, query_len - 2)
    q_fill = query_len - q_content
    for qi in range(n_queries):
        t = int(rng.integers(0, n_topics))
        t_start = n_filler + t * tokens_per_topic
        chosen = t_start + rng.choice(tokens_per_topic, size=min(6, tokens_per_topic), replace=False)
        c_ids = rng.choice(chosen, size=q_content, replace=True)
        f_ids = rng.integers(0, n_filler, size=q_fill)
        tok_ids = np.concatenate([c_ids, f_ids])
        vecs = centroids[tok_ids] + 0.28 * _unit_noise(rng, (query_len, dim))
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        queries[qi] = vecs

    gt_indices = np.zeros((n_queries, top_k), dtype=np.int32)
    gt_scores = np.zeros((n_queries, top_k), dtype=np.float32)
    for qi in range(n_queries):
        sc = exact_chamfer_scores(docs, queries[qi])
        idx = np.argpartition(-sc, top_k)[:top_k]
        idx = idx[np.argsort(-sc[idx], kind="stable")]
        gt_indices[qi] = idx
        gt_scores[qi] = sc[idx]

    return MultiVectorWorkload(
        docs=docs,
        queries=queries,
        gt_indices=gt_indices,
        gt_scores=gt_scores,
    )


def recall_at_k(retrieved: np.ndarray, gt: np.ndarray, k: int = 10) -> float:
    """Compute mean Recall@k across queries."""
    hits = 0
    n_q = gt.shape[0]
    for i in range(n_q):
        hits += len(set(retrieved[i, :k].tolist()) & set(gt[i, :k].tolist()))
    return hits / (n_q * k)
