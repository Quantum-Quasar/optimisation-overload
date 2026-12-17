"""Learned-sparse retrieval:
1. SparseBruteForce: Exact CSR dot-product baseline.
2. WANDIndex: Exact WAND (Broder et al.) dynamic pruning baseline.
3. SeismicIndex (SIGIR 2024): Static pruning + geometric posting-list clustering +
   alpha-mass block summaries + heap_factor dynamic cluster skipping.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse


class SparseBruteForce:
    """Exact sparse brute-force baseline using CSR dot products."""

    def __init__(self, docs_csr: sparse.csr_matrix):
        self.docs_csr = docs_csr.tocsr()
        self.n_docs, self.vocab_size = docs_csr.shape

    def bytes_per_doc(self) -> float:
        # 4 bytes col_idx + 4 bytes float32 val per nnz + 4 bytes row ptr
        return (self.docs_csr.nnz * 8.0 + (self.n_docs + 1) * 4.0) / self.n_docs

    def search(self, queries: List[Dict[int, float]], k: int = 10) -> Tuple[np.ndarray, Dict[str, float]]:
        out = np.zeros((len(queries), k), dtype=np.int32)
        for qi, qd in enumerate(queries):
            q_vec = np.zeros(self.vocab_size, dtype=np.float32)
            for tid, w in qd.items():
                q_vec[tid] = w
            scores = self.docs_csr.dot(q_vec)
            idx = np.argpartition(-scores, k)[:k]
            idx = idx[np.argsort(-scores[idx], kind="stable")]
            out[qi] = idx
        return out, {"avg_docs_scored": float(self.n_docs)}


class WANDIndex:
    """Exact WAND (Weak AND) inverted index guaranteeing 100% exact top-k recall."""

    def __init__(self, docs_csr: sparse.csr_matrix):
        csc = docs_csr.tocsc()
        self.n_docs, self.vocab_size = csc.shape
        self.postings_ids: List[np.ndarray] = []
        self.postings_w: List[np.ndarray] = []
        self.max_w: np.ndarray = np.zeros(self.vocab_size, dtype=np.float32)
        total_postings = 0

        for t in range(self.vocab_size):
            s, e = csc.indptr[t], csc.indptr[t + 1]
            ids = csc.indices[s:e].astype(np.int32)
            ws = csc.data[s:e].astype(np.float32)
            # CSC rows within each column are already sorted by doc_id
            self.postings_ids.append(ids)
            self.postings_w.append(ws)
            if len(ws) > 0:
                self.max_w[t] = float(ws.max())
                total_postings += len(ws)
        self._total_postings = total_postings

    def bytes_per_doc(self) -> float:
        # 4B doc_id + 4B weight per posting + 4B max_w per term
        return (self._total_postings * 8.0 + self.vocab_size * 4.0) / self.n_docs

    def search(self, queries: List[Dict[int, float]], k: int = 10) -> Tuple[np.ndarray, Dict[str, float]]:
        out = np.zeros((len(queries), k), dtype=np.int32)
        total_docs_scored = 0
        total_postings_len = 0

        for qi, qd in enumerate(queries):
            terms = [(t, w) for t, w in qd.items() if len(self.postings_ids[t]) > 0]
            if not terms:
                continue

            # Per-term cursor state: [cur_doc, pos, list_len, q_w, ub, ids, ws]
            cursors = []
            for t, qw in terms:
                ids = self.postings_ids[t]
                ws = self.postings_w[t]
                total_postings_len += len(ids)
                cursors.append([int(ids[0]), 0, len(ids), float(qw), float(qw * self.max_w[t]), ids, ws])

            heap: List[Tuple[float, int]] = []  # min-heap of (score, doc_id)
            theta = -1.0
            scored = 0

            while cursors:
                cursors.sort(key=lambda c: c[0])
                # Find pivot term where cumulative upper bound > theta
                acc_ub = 0.0
                pivot_idx = -1
                for i, c in enumerate(cursors):
                    acc_ub += c[4]
                    if acc_ub > theta:
                        pivot_idx = i
                        break
                if pivot_idx == -1:
                    break

                pivot_doc = cursors[pivot_idx][0]
                if cursors[0][0] == pivot_doc:
                    # Score pivot_doc across all cursors currently at pivot_doc
                    score = 0.0
                    scored += 1
                    next_cursors = []
                    for c in cursors:
                        if c[0] == pivot_doc:
                            score += c[3] * float(c[6][c[1]])
                            c[1] += 1
                            if c[1] < c[2]:
                                c[0] = int(c[5][c[1]])
                                next_cursors.append(c)
                        else:
                            next_cursors.append(c)
                    cursors = next_cursors

                    if len(heap) < k:
                        heapq.heappush(heap, (score, pivot_doc))
                        if len(heap) == k:
                            theta = heap[0][0]
                    elif score > theta:
                        heapq.heapreplace(heap, (score, pivot_doc))
                        theta = heap[0][0]
                else:
                    # Advance cursor 0 (before pivot) to >= pivot_doc via binary search
                    c0 = cursors[0]
                    new_pos = int(np.searchsorted(c0[5], pivot_doc, side="left"))
                    if new_pos < c0[2]:
                        c0[1] = new_pos
                        c0[0] = int(c0[5][new_pos])
                    else:
                        cursors.pop(0)

            total_docs_scored += scored
            heap.sort(key=lambda x: (-x[0], x[1]))
            for rank, (_, doc_id) in enumerate(heap[:k]):
                out[qi, rank] = doc_id

        n_q = max(len(queries), 1)
        return out, {
            "avg_docs_scored": total_docs_scored / n_q,
            "avg_candidate_postings": total_postings_len / n_q,
        }


@dataclass
class _SeismicBlock:
    doc_ids: np.ndarray            # int32 doc IDs in this cluster
    summary_terms: np.ndarray      # int32 retained summary term IDs
    summary_max_w: np.ndarray      # float32 max weight per summary term in this cluster


class SeismicIndex:
    """Seismic (SIGIR 2024): Clustered-summary inverted index for learned sparse retrieval.

    Parameters:
    - lambda_prune: Static pruning cap per posting list (keeps top-lambda highest-weight docs).
    - beta_clusters: Target number of geometric clusters per posting list.
    - alpha_mass: Fraction of cluster L1 mass retained in each block summary.
    """

    def __init__(
        self,
        lambda_prune: int = 400,
        beta_clusters: int = 16,
        alpha_mass: float = 0.4,
        seed: int = 99,
    ):
        self.lambda_prune = lambda_prune
        self.beta_clusters = beta_clusters
        self.alpha_mass = alpha_mass
        self.seed = seed

        self.n_docs: int = 0
        self.vocab_size: int = 0
        self.forward_terms: List[np.ndarray] = []
        self.forward_weights: List[np.ndarray] = []
        self.inverted_blocks: List[List[_SeismicBlock]] = []
        self._total_inv_postings: int = 0
        self._total_summary_entries: int = 0
        self._total_forward_nnz: int = 0

    def fit(self, docs_csr: sparse.csr_matrix) -> "SeismicIndex":
        csr = docs_csr.tocsr()
        csc = docs_csr.tocsc()
        self.n_docs, self.vocab_size = csr.shape
        self._total_forward_nnz = int(csr.nnz)

        # Forward index stored as per-doc sorted (terms, weights) for fast exact scoring
        self.forward_terms = []
        self.forward_weights = []
        for d in range(self.n_docs):
            s, e = csr.indptr[d], csr.indptr[d + 1]
            self.forward_terms.append(csr.indices[s:e].astype(np.int32))
            self.forward_weights.append(csr.data[s:e].astype(np.float32))

        # Build compact 24-dim random projection of docs strictly from docs_csr for geometric clustering
        rng = np.random.default_rng(self.seed)
        proj_dim = 24
        proj_mat = rng.choice([-1.0, 1.0], size=(self.vocab_size, proj_dim)).astype(np.float32) / np.sqrt(proj_dim)
        doc_sketches = csr.dot(proj_mat).astype(np.float32)
        norms = np.linalg.norm(doc_sketches, axis=1, keepdims=True)
        doc_sketches /= np.maximum(norms, 1e-8)

        self.inverted_blocks = [[] for _ in range(self.vocab_size)]
        self._total_inv_postings = 0
        self._total_summary_entries = 0

        for t in range(self.vocab_size):
            s, e = csc.indptr[t], csc.indptr[t + 1]
            if s == e:
                continue
            ids = csc.indices[s:e].astype(np.int32)
            ws = csc.data[s:e].astype(np.float32)

            # 1. Static pruning: keep top-lambda postings by weight
            if len(ids) > self.lambda_prune:
                top_idx = np.argpartition(-ws, self.lambda_prune)[: self.lambda_prune]
                ids = ids[top_idx]
            self._total_inv_postings += len(ids)

            # 2. Geometric clustering of posting list into <= beta clusters
            n_list = len(ids)
            n_clusters = min(self.beta_clusters, max(1, n_list // 16))
            if n_clusters <= 1:
                clusters = [ids]
            else:
                sk = doc_sketches[ids]  # (n_list, proj_dim)
                # Fast deterministic 4-iter spherical k-means
                init_idx = rng.choice(n_list, size=n_clusters, replace=False)
                cents = sk[init_idx].copy()
                labels = np.zeros(n_list, dtype=np.int32)
                for _ in range(4):
                    sims = sk @ cents.T
                    labels = np.argmax(sims, axis=1)
                    for c in range(n_clusters):
                        m = labels == c
                        if np.any(m):
                            v = sk[m].mean(axis=0)
                            nv = float(np.linalg.norm(v))
                            if nv > 1e-8:
                                cents[c] = v / nv
                clusters = [ids[labels == c] for c in range(n_clusters) if np.any(labels == c)]

            # 3. Compute alpha-mass block summary for each cluster
            blocks: List[_SeismicBlock] = []
            for c_ids in clusters:
                sub = csr[c_ids]
                sub_csc = sub.tocsc()
                # Total L1 mass per term across docs in cluster
                term_sums = np.asarray(sub_csc.sum(axis=0)).ravel()
                nz_terms = np.nonzero(term_sums > 0)[0]
                if len(nz_terms) == 0:
                    continue
                nz_sums = term_sums[nz_terms]
                order = np.argsort(-nz_sums)
                sorted_terms = nz_terms[order]
                sorted_sums = nz_sums[order]
                total_mass = float(sorted_sums.sum())
                target_mass = self.alpha_mass * total_mass
                cum = np.cumsum(sorted_sums)
                keep_n = int(np.searchsorted(cum, target_mass, side="left")) + 1
                keep_n = min(keep_n, len(sorted_terms))
                kept_terms = sorted_terms[:keep_n].astype(np.int32)

                # Store max weight per kept summary term within cluster
                max_ws = np.zeros(keep_n, dtype=np.float32)
                for idx_k, kt in enumerate(kept_terms):
                    ps, pe = sub_csc.indptr[kt], sub_csc.indptr[kt + 1]
                    max_ws[idx_k] = float(sub_csc.data[ps:pe].max())

                # Sort kept_terms by term_id for fast lookup/dict
                t_ord = np.argsort(kept_terms)
                kept_terms = kept_terms[t_ord]
                max_ws = max_ws[t_ord]

                self._total_summary_entries += len(kept_terms)
                blocks.append(
                    _SeismicBlock(
                        doc_ids=c_ids.astype(np.int32),
                        summary_terms=kept_terms,
                        summary_max_w=max_ws,
                    )
                )
            self.inverted_blocks[t] = blocks

        return self

    def bytes_per_doc(self) -> float:
        """Memory footprint: inverted doc IDs (4B) + summary entries (6B: 4B tid + 2B fp16) + forward index (6B/nnz)."""
        inv_bytes = self._total_inv_postings * 4.0
        sum_bytes = self._total_summary_entries * 6.0
        fwd_bytes = self._total_forward_nnz * 6.0
        return (inv_bytes + sum_bytes + fwd_bytes) / max(self.n_docs, 1)

    def search(
        self,
        queries: List[Dict[int, float]],
        k: int = 10,
        query_cut: int = 8,
        heap_factor: float = 0.85,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Query Seismic with top-query_cut terms and dynamic heap_factor cluster skipping."""
        out = np.zeros((len(queries), k), dtype=np.int32)
        total_blocks_seen = 0
        total_blocks_skipped = 0
        total_docs_scored = 0

        for qi, qd in enumerate(queries):
            # Sort query terms by descending weight and keep top query_cut
            q_items = sorted(qd.items(), key=lambda x: -x[1])[:query_cut]
            # Dense query lookup array for O(1) dot product with summaries and forward docs
            q_map = qd  # use full query dict for exact forward-index scoring

            heap: List[Tuple[float, int]] = []
            theta = -1.0
            visited = set()

            for tid, _ in q_items:
                blocks = self.inverted_blocks[tid]
                for blk in blocks:
                    total_blocks_seen += 1
                    # Evaluate summary upper bound
                    if len(heap) == k:
                        s_score = 0.0
                        st = blk.summary_terms
                        sw = blk.summary_max_w
                        # Intersect query terms with block summary
                        for qt, qw in q_map.items():
                            pos = int(np.searchsorted(st, qt))
                            if pos < len(st) and int(st[pos]) == qt:
                                s_score += qw * float(sw[pos])
                        if s_score * heap_factor < theta:
                            total_blocks_skipped += 1
                            continue

                    # Evaluate unvisited docs in block using forward index
                    for doc_id_raw in blk.doc_ids:
                        doc_id = int(doc_id_raw)
                        if doc_id in visited:
                            continue
                        visited.add(doc_id)
                        total_docs_scored += 1
                        ft = self.forward_terms[doc_id]
                        fw = self.forward_weights[doc_id]
                        sc = 0.0
                        for qt, qw in q_map.items():
                            pos = int(np.searchsorted(ft, qt))
                            if pos < len(ft) and int(ft[pos]) == qt:
                                sc += qw * float(fw[pos])

                        if len(heap) < k:
                            heapq.heappush(heap, (sc, doc_id))
                            if len(heap) == k:
                                theta = heap[0][0]
                        elif sc > theta:
                            heapq.heapreplace(heap, (sc, doc_id))
                            theta = heap[0][0]

            heap.sort(key=lambda x: (-x[0], x[1]))
            for rank, (_, doc_id) in enumerate(heap[:k]):
                out[qi, rank] = doc_id

        n_q = max(len(queries), 1)
        skip_rate = total_blocks_skipped / max(total_blocks_seen, 1)
        return out, {
            "avg_docs_scored": total_docs_scored / n_q,
            "block_skip_rate": skip_rate,
            "avg_blocks_seen": total_blocks_seen / n_q,
        }
