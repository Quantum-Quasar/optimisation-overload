#!/usr/bin/env python3
"""
Loop 2 Experiments (Pathways B, C, D) for Hybrid Block-Max WAND.

Pathway B:
  - Certified INT8 Subspace Envelopes (INT8 c_B, INT8 V_B, certified lambda_max
    orthogonality correction gamma_B = 1 / lambda_max(V_B^T V_B), ~10.9 B/doc).
  - Badoiu-Clarkson Approximate Minimum-Enclosing-Ball (MEB) 1-Center vs. Mean Centroid.

Pathway C:
  - Dense-Guided Threshold Warm-Start (pre-scoring top-W dense blocks before Phase 1 WAND
    using exact hybrid scores to raise theta immediately).

Pathway D:
  - Adaptive Per-Block Rank r_g in {0, 2, 4, 8} allocated by block residual radius/variance.
  - Heavy-Tailed SPLADE-like Sparse Postings (dense neural term expansion, flatter weights,
    where classical BM25 WAND degrades) — exactness & skip-rate verification.
"""

from __future__ import annotations

import heapq
import json
import math
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy import sparse

from hybrid_bmw import (
    FP_SAFETY_EPS,
    HybridBMWIndex,
    HybridCorpus,
    compute_doc_ordering,
    generate_synthetic_corpus,
)


# =============================================================================
# Pathway B: Certified INT8 Subspace Envelopes & Badoiu-Clarkson MEB 1-Center
# =============================================================================

def badoiu_clarkson_meb(X: np.ndarray, n_iters: int = 60) -> Tuple[np.ndarray, float]:
    """
    Badoiu-Clarkson (2003) iterative 1-center approximation to the Minimum Enclosing Ball.
    Returns (best_center, best_radius).
    """
    c = X.mean(axis=0).copy()
    best_c = c.copy()
    dists = np.linalg.norm(X - c[None, :], axis=1)
    best_r = float(dists.max())

    for t in range(1, n_iters + 1):
        farthest_idx = int(np.argmax(dists))
        c = c + (1.0 / (t + 1.0)) * (X[farthest_idx] - c)
        dists = np.linalg.norm(X - c[None, :], axis=1)
        r = float(dists.max())
        if r < best_r:
            best_r = r
            best_c = c.copy()
    return best_c, best_r


class CertifiedINT8AndMEBBounds:
    """
    Implements Pathway B & D extensions on top of reordered dense vectors:
      - ball_mean vs ball_meb
      - subspace_fp32 (r=4) vs subspace_int8 (r=4) vs min_env_int8
      - subspace_adaptive (per-block r_g in {0, 2, 4, 8} at matched budget)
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
        self.r = min(subspace_rank, self.dim)

        self.block_starts = np.arange(self.n_blocks, dtype=np.int32) * block_size
        self.block_ends = np.minimum(self.block_starts + block_size, self.n_docs) - 1

        # Mean vs MEB ball
        self.c_mean = np.zeros((self.n_blocks, self.dim), dtype=np.float64)
        self.r_mean = np.zeros(self.n_blocks, dtype=np.float64)
        self.c_meb = np.zeros((self.n_blocks, self.dim), dtype=np.float64)
        self.r_meb = np.zeros(self.n_blocks, dtype=np.float64)

        # Spherical cap (using mean centroid)
        self.c_hat = np.zeros((self.n_blocks, self.dim), dtype=np.float64)
        self.cos_tb = np.zeros(self.n_blocks, dtype=np.float64)
        self.sin_tb = np.zeros(self.n_blocks, dtype=np.float64)
        self.max_norms = np.zeros(self.n_blocks, dtype=np.float64)

        # FP32 Subspace (r=4)
        self.V_fp32 = np.zeros((self.n_blocks, self.dim, self.r), dtype=np.float64)
        self.z_min_fp32 = np.zeros((self.n_blocks, self.r), dtype=np.float64)
        self.z_max_fp32 = np.zeros((self.n_blocks, self.r), dtype=np.float64)
        self.r_perp_fp32 = np.zeros(self.n_blocks, dtype=np.float64)

        # Certified INT8 Subspace (r=4)
        self.c_q = np.zeros((self.n_blocks, self.dim), dtype=np.int8)
        self.c_scale = np.zeros(self.n_blocks, dtype=np.float64)
        self.r_ball_int8 = np.zeros(self.n_blocks, dtype=np.float64)

        self.V_q = np.zeros((self.n_blocks, self.dim, self.r), dtype=np.int8)
        self.V_scale = np.zeros((self.n_blocks, self.r), dtype=np.float64)
        self.gamma_int8 = np.zeros(self.n_blocks, dtype=np.float64)  # 1 / lambda_max(V_tilde^T V_tilde)
        self.z_min_int8 = np.zeros((self.n_blocks, self.r), dtype=np.float64)
        self.z_max_int8 = np.zeros((self.n_blocks, self.r), dtype=np.float64)
        self.r_perp_int8 = np.zeros(self.n_blocks, dtype=np.float64)

        # Adaptive rank r_g in {0, 2, 4, 8}
        self.adaptive_ranks = np.zeros(self.n_blocks, dtype=np.int32)
        self.adaptive_V: List[Optional[np.ndarray]] = [None] * self.n_blocks
        self.adaptive_z_min: List[Optional[np.ndarray]] = [None] * self.n_blocks
        self.adaptive_z_max: List[Optional[np.ndarray]] = [None] * self.n_blocks
        self.adaptive_r_perp = np.zeros(self.n_blocks, dtype=np.float64)

        # Pass 1: compute mean, MEB, FP32 subspace, INT8 subspace
        for g in range(self.n_blocks):
            lo, hi = int(self.block_starts[g]), int(self.block_ends[g]) + 1
            B = dense_vecs[lo:hi]
            self.max_norms[g] = float(np.linalg.norm(B, axis=1).max())

            # Mean centroid
            cm = B.mean(axis=0)
            self.c_mean[g] = cm
            res_m = B - cm[None, :]
            self.r_mean[g] = float(np.linalg.norm(res_m, axis=1).max())

            # MEB 1-center
            cb, rb = badoiu_clarkson_meb(B, n_iters=60)
            self.c_meb[g] = cb
            self.r_meb[g] = rb

            # Spherical cap
            cn = float(np.linalg.norm(cm))
            if cn > 1e-12:
                ch = cm / cn
                self.c_hat[g] = ch
                mc = float(np.clip(B @ ch, -1.0, 1.0).min())
                self.cos_tb[g] = mc
                self.sin_tb[g] = math.sqrt(max(0.0, 1.0 - mc * mc))
            else:
                self.cos_tb[g] = -1.0
                self.sin_tb[g] = 0.0

            # FP32 local SVD (rank r)
            _, _, Vt = np.linalg.svd(res_m, full_matrices=False)
            r_eff = min(self.r, Vt.shape[0])
            Vg = np.zeros((self.dim, self.r), dtype=np.float64)
            Vg[:, :r_eff] = Vt[:r_eff].T
            self.V_fp32[g] = Vg
            Z = res_m @ Vg
            self.z_min_fp32[g] = Z.min(axis=0)
            self.z_max_fp32[g] = Z.max(axis=0)
            self.r_perp_fp32[g] = float(np.linalg.norm(res_m - Z @ Vg.T, axis=1).max())

            # --- Certified INT8 Quantization ---
            # 1. Quantize centroid cm -> c_tilde
            sc = float(np.max(np.abs(cm))) / 127.0
            if sc < 1e-12:
                sc = 1.0
            cq = np.clip(np.rint(cm / sc), -127, 127).astype(np.int8)
            c_tilde = cq.astype(np.float64) * sc
            self.c_q[g] = cq
            self.c_scale[g] = sc
            res_q = B - c_tilde[None, :]
            self.r_ball_int8[g] = float(np.linalg.norm(res_q, axis=1).max())

            # 2. Quantize Vg -> V_tilde column-wise to INT8
            V_tilde = np.zeros_like(Vg)
            for j in range(self.r):
                col = Vg[:, j]
                sv = float(np.max(np.abs(col))) / 127.0
                if sv < 1e-12:
                    sv = 1.0
                vq = np.clip(np.rint(col / sv), -127, 127).astype(np.int8)
                self.V_q[g, :, j] = vq
                self.V_scale[g, j] = sv
                V_tilde[:, j] = vq.astype(np.float64) * sv

            # 3. Exact orthogonal projection onto col(V_tilde):
            #    z_d = (V_tilde^T V_tilde)^+ V_tilde^T (v_d - c_tilde)
            #    e_d = (v_d - c_tilde) - V_tilde z_d   (strictly orthogonal to col(V_tilde)!)
            G = V_tilde.T @ V_tilde  # (r, r)
            eigvals = np.linalg.eigvalsh(G)
            lam_max = float(eigvals[-1])
            if lam_max > 1e-10 and float(eigvals[0]) > 1e-8:
                G_inv = np.linalg.inv(G)
                Z_tilde = (res_q @ V_tilde) @ G_inv  # (|B|, r)
                E_tilde = res_q - Z_tilde @ V_tilde.T
                self.z_min_int8[g] = Z_tilde.min(axis=0)
                self.z_max_int8[g] = Z_tilde.max(axis=0)
                self.r_perp_int8[g] = float(np.linalg.norm(E_tilde, axis=1).max())
                self.gamma_int8[g] = 1.0 / lam_max
            else:
                # Degenerate rank block: fall back cleanly to ball radius
                self.z_min_int8[g] = 0.0
                self.z_max_int8[g] = 0.0
                self.r_perp_int8[g] = self.r_ball_int8[g]
                self.gamma_int8[g] = 0.0

        # Pass 2: Adaptive per-block rank r_g in {0, 2, 4, 8} targeting avg rank ~ 3.5-4.0
        # Allocate rank by quantiles of block Euclidean radius r_mean:
        #   bottom 25% tightest blocks -> r=0 (ball only)
        #   25%-50% -> r=2
        #   50%-75% -> r=4
        #   top 25% highest-variance boundary blocks -> r=8  (avg rank = (0+2+4+8)/4 = 3.5 < 4.0!)
        q25, q50, q75 = np.percentile(self.r_mean, [25, 50, 75])
        for g in range(self.n_blocks):
            rg = self.r_mean[g]
            if rg <= q25:
                rk = 0
            elif rg <= q50:
                rk = 2
            elif rg <= q75:
                rk = 4
            else:
                rk = 8
            self.adaptive_ranks[g] = rk
            if rk == 0:
                self.adaptive_r_perp[g] = self.r_mean[g]
            else:
                lo, hi = int(self.block_starts[g]), int(self.block_ends[g]) + 1
                res_m = dense_vecs[lo:hi] - self.c_mean[g][None, :]
                _, _, Vt = np.linalg.svd(res_m, full_matrices=False)
                r_eff = min(rk, Vt.shape[0])
                Vg = Vt[:r_eff].T
                Z = res_m @ Vg
                self.adaptive_V[g] = Vg
                self.adaptive_z_min[g] = Z.min(axis=0)
                self.adaptive_z_max[g] = Z.max(axis=0)
                self.adaptive_r_perp[g] = float(np.linalg.norm(res_m - Z @ Vg.T, axis=1).max())

        # Dequantized cache for fast vectorized evaluation in Python
        self._c_tilde_all = self.c_q.astype(np.float64) * self.c_scale[:, None]
        self._V_tilde_all = self.V_q.astype(np.float64) * self.V_scale[:, None, :]

    def compute_bounds(self, q: np.ndarray, mode: str) -> np.ndarray:
        q_norm = float(np.linalg.norm(q))
        q_norm_sq = q_norm * q_norm

        if mode == "ball_mean":
            return self.c_mean @ q + q_norm * self.r_mean + FP_SAFETY_EPS

        if mode == "ball_meb":
            return self.c_meb @ q + q_norm * self.r_meb + FP_SAFETY_EPS

        if mode == "ball_int8":
            return self._c_tilde_all @ q + q_norm * self.r_ball_int8 + FP_SAFETY_EPS

        if mode == "subspace_fp32":
            q_dot_c = self.c_mean @ q
            q_par = np.einsum("mdr,d->mr", self.V_fp32, q)
            q_perp = np.sqrt(np.maximum(0.0, q_norm_sq - np.sum(q_par * q_par, axis=1)))
            sub_box = np.sum(np.maximum(q_par * self.z_min_fp32, q_par * self.z_max_fp32), axis=1)
            return q_dot_c + sub_box + q_perp * self.r_perp_fp32 + FP_SAFETY_EPS

        if mode == "subspace_int8":
            q_dot_c = self._c_tilde_all @ q
            q_par = np.einsum("mdr,d->mr", self._V_tilde_all, q)
            # Certified orthogonal norm upper bound: sqrt(max(0, ||q||^2 - gamma_B * ||V_tilde^T q||^2))
            q_perp_ub = np.sqrt(np.maximum(0.0, q_norm_sq - self.gamma_int8 * np.sum(q_par * q_par, axis=1)))
            sub_box = np.sum(np.maximum(q_par * self.z_min_int8, q_par * self.z_max_int8), axis=1)
            return q_dot_c + sub_box + q_perp_ub * self.r_perp_int8 + FP_SAFETY_EPS

        if mode == "min_env_int8":
            q_dot_c = self._c_tilde_all @ q
            u_ball = q_dot_c + q_norm * self.r_ball_int8
            q_par = np.einsum("mdr,d->mr", self._V_tilde_all, q)
            q_perp_ub = np.sqrt(np.maximum(0.0, q_norm_sq - self.gamma_int8 * np.sum(q_par * q_par, axis=1)))
            sub_box = np.sum(np.maximum(q_par * self.z_min_int8, q_par * self.z_max_int8), axis=1)
            u_sub = q_dot_c + sub_box + q_perp_ub * self.r_perp_int8
            # Also cap with 1.0 * q_norm * max_norms (trivial)
            u_triv = q_norm * self.max_norms
            return np.minimum(np.minimum(u_ball, u_sub), u_triv) + FP_SAFETY_EPS

        if mode == "subspace_adaptive":
            q_dot_c = self.c_mean @ q
            out = np.empty(self.n_blocks, dtype=np.float64)
            for g in range(self.n_blocks):
                rk = int(self.adaptive_ranks[g])
                if rk == 0:
                    out[g] = q_dot_c[g] + q_norm * self.r_mean[g]
                else:
                    q_par = self.adaptive_V[g].T @ q
                    q_perp = math.sqrt(max(0.0, q_norm_sq - float(np.dot(q_par, q_par))))
                    sub_box = float(np.sum(np.maximum(q_par * self.adaptive_z_min[g], q_par * self.adaptive_z_max[g])))
                    out[g] = q_dot_c[g] + sub_box + q_perp * self.adaptive_r_perp[g]
            return out + FP_SAFETY_EPS

        raise ValueError(mode)

    def meta_bytes_per_doc(self, mode: str) -> float:
        B, m, r = self.block_size, self.dim, self.r
        if mode in ("ball_mean", "ball_meb"):
            return (m + 1) * 4.0 / B
        if mode == "ball_int8":
            return (m * 1.0 + 2 * 4.0) / B
        if mode == "subspace_fp32":
            return (m + m * r + 2 * r + 1) * 4.0 / B
        if mode == "subspace_int8":
            # INT8 c_q (m B) + INT8 V_q (m*r B) + FP32 scales (1+r) + gamma (1) + z_min/max (2r) + r_perp (1)
            return (m * (1 + r) + (1 + r + 1 + 2 * r + 1) * 4.0) / B
        if mode == "min_env_int8":
            return (m * (1 + r) + (1 + r + 1 + 2 * r + 3) * 4.0) / B
        if mode == "subspace_adaptive":
            avg_r = float(self.adaptive_ranks.mean())
            return (m + m * avg_r + 2 * avg_r + 1) * 4.0 / B
        raise ValueError(mode)


# =============================================================================
# Pathway C: Dense-Guided Threshold Warm-Start for Hybrid BMW
# =============================================================================

def search_hybrid_bmw_warmstart(
    index: HybridBMWIndex,
    sparse_csr_reordered: sparse.csr_matrix,
    q_sparse: Dict[int, float],
    q_dense: np.ndarray,
    alpha: float,
    k: int,
    bound_type: str = "min_env",
    warm_blocks: int = 2,
) -> Tuple[List[Tuple[float, int]], Dict[str, int]]:
    """
    Exact Hybrid Block-Max WAND with Dense-Guided Threshold Warm-Start.

    Step 0: Compute certified U_dense(q, G_g) for all M doc-blocks.
    Step 1 (Warm-Start): Pre-score the top `warm_blocks` doc-blocks with highest
            U_dense(q, G_g) using exact hybrid score (sparse forward row + dense dot),
            immediately raising theta before Phase 1 WAND begins!
    Step 2 (Phase 1): Standard exact Hybrid BMW over D_q, skipping already-scored
            warm-start docs (or skipping warm-start blocks entirely!).
    Step 3 (Phase 2): Certified Dense-Only Closure over remaining unscored blocks.

    Guarantees 100.0% exact full-corpus top-k recall (zero false skips).
    """
    n_docs = index.n_docs
    B = index.doc_block_size
    one_minus_alpha = 1.0 - alpha

    u_dense = index.dense_bounds.compute_block_bounds(q_dense, bound_type)
    suffix_dense = np.maximum.accumulate(u_dense[::-1])[::-1]

    heap: List[Tuple[float, int]] = []
    theta = -math.inf

    def heap_push(score: float, new_doc_id: int) -> None:
        nonlocal theta
        orig_id = int(index.perm[new_doc_id])
        entry = (score, -orig_id)
        if len(heap) < k:
            heapq.heappush(heap, entry)
            if len(heap) == k:
                theta = heap[0][0]
        elif entry > heap[0]:
            heapq.heapreplace(heap, entry)
            theta = heap[0][0]

    scored = np.zeros(n_docs, dtype=bool)
    docs_warm = 0
    docs_p1 = 0
    docs_p2 = 0

    dense_vecs = index.dense_vecs
    block_starts = index.dense_bounds.block_starts
    block_ends = index.dense_bounds.block_ends

    # --- Step 1: Dense-Guided Warm-Start ---
    if warm_blocks > 0:
        w_cnt = min(warm_blocks, index.dense_bounds.n_blocks)
        top_g = np.argpartition(u_dense, -w_cnt)[-w_cnt:]
        top_g = top_g[np.argsort(-u_dense[top_g])]

        # Build sparse query vector slice or dict lookup for warm blocks
        q_terms = list(q_sparse.keys())
        q_w_arr = np.array([alpha * q_sparse[t] for t in q_terms], dtype=np.float64)

        for g in top_g:
            lo = int(block_starts[g])
            hi = int(block_ends[g]) + 1
            d_scores = one_minus_alpha * (dense_vecs[lo:hi] @ q_dense)
            # Exact sparse score for docs in [lo, hi) using forward CSR slice
            if q_terms:
                sub_csr = sparse_csr_reordered[lo:hi]
                # Fast dot product against query terms
                for local_i in range(hi - lo):
                    r_start = sub_csr.indptr[local_i]
                    r_end = sub_csr.indptr[local_i + 1]
                    cols = sub_csr.indices[r_start:r_end]
                    vals = sub_csr.data[r_start:r_end]
                    s_sc = 0.0
                    for c_id, v in zip(cols, vals):
                        qw = q_sparse.get(int(c_id))
                        if qw is not None:
                            s_sc += (alpha * qw) * float(v)
                    d_scores[local_i] += s_sc

            scored[lo:hi] = True
            docs_warm += (hi - lo)
            for local_i in range(hi - lo):
                sc_f = float(d_scores[local_i])
                if len(heap) < k or sc_f >= theta:
                    heap_push(sc_f, lo + local_i)

    # --- Step 2: Phase 1 Hybrid BMW over D_q (skipping warm-start blocks) ---
    cursors = []
    total_sparse_list_ub = 0.0
    for term, qw in q_sparse.items():
        pl = index.postings.get(term)
        if pl is None:
            continue
        aqw = alpha * qw
        lmax = aqw * pl.list_max_w
        total_sparse_list_ub += lmax
        cursors.append([
            int(pl.doc_ids[0]), 0, 0, pl.doc_ids, pl.weights,
            pl.block_max_doc, pl.block_max_w, lmax, aqw,
            pl.posting_block_size, len(pl.doc_ids), len(pl.block_max_doc),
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

        if total_sparse_list_ub + dense_block_ub < theta:
            next_target = g_p_end + 1
            cursors = [c for c in cursors if advance_cursor_geq(c, next_target)]
            continue

        bm_sparse_ub = 0.0
        min_block_end = g_p_end
        for i in range(p_idx + 1):
            c_ub, c_bend = seek_block_for_doc(cursors[i], pivot)
            bm_sparse_ub += c_ub
            if c_bend < min_block_end:
                min_block_end = c_bend

        if bm_sparse_ub + dense_block_ub < theta:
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
            if not scored[pivot]:
                sparse_score = 0.0
                for i in range(p_idx + 1):
                    c = cursors[i]
                    sparse_score += c[8] * float(c[4][c[1]])
                dense_score = float(np.dot(dense_vecs[pivot], q_dense))
                total_score = sparse_score + one_minus_alpha * dense_score
                docs_p1 += 1
                scored[pivot] = True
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

    # --- Step 3: Phase 2 Certified Dense-Only Closure ---
    if one_minus_alpha > 0.0 or len(heap) < k:
        dense_only_ubs = one_minus_alpha * u_dense
        candidate_blocks = np.where(dense_only_ubs >= theta)[0]
        if len(candidate_blocks) > 0:
            order = candidate_blocks[np.argsort(-dense_only_ubs[candidate_blocks])]
            for g in order:
                if float(dense_only_ubs[g]) < theta:
                    break
                lo, hi = int(block_starts[g]), int(block_ends[g]) + 1
                unscored_mask = ~scored[lo:hi]
                if not np.any(unscored_mask):
                    continue
                local_ids = np.where(unscored_mask)[0] + lo
                d_scores = one_minus_alpha * (dense_vecs[local_ids] @ q_dense)
                docs_p2 += len(local_ids)
                for doc_id, sc in zip(local_ids, d_scores):
                    sc_f = float(sc)
                    if len(heap) < k or sc_f >= theta:
                        heap_push(sc_f, int(doc_id))

    results = [(sc, -neg_orig) for sc, neg_orig in heap]
    results.sort(key=lambda x: (-x[0], x[1]))
    return results, {
        "docs_warm": docs_warm,
        "docs_p1": docs_p1,
        "docs_p2": docs_p2,
        "docs_total": docs_warm + docs_p1 + docs_p2,
    }


# =============================================================================
# Pathway D: Heavy-Tailed SPLADE-like Sparse Corpus Generator
# =============================================================================

def generate_splade_like_corpus(
    n_docs: int = 10_000,
    vocab_size: int = 4_000,
    dense_dim: int = 128,
    n_topics: int = 64,
    n_queries: int = 50,
    seed: int = 101,
) -> HybridCorpus:
    """
    Generate a SPLADE-like learned-sparse + dense corpus:
      - Neural term expansion produces ~120 non-zero terms per document (4x denser than BM25)
      - Flatter Zipf exponent (0.45) + heavy-tailed learned weights (ReLU(log(1 + w)))
        causing long posting lists with weak list-max separation (classical WAND pathology!).
      - Queries have 10-16 expanded terms (typical SPLADE query expansion).
    """
    rng = np.random.default_rng(seed)

    basis_q, _ = np.linalg.qr(rng.standard_normal((dense_dim, dense_dim)))
    dim_scales = np.exp(-np.linspace(0.0, 2.2, dense_dim))
    dim_scales /= np.linalg.norm(dim_scales)

    topic_centers = rng.standard_normal((n_topics, dense_dim)) * dim_scales[None, :]
    topic_centers = topic_centers @ basis_q.T
    topic_centers /= np.linalg.norm(topic_centers, axis=1, keepdims=True)

    topics = rng.integers(0, n_topics, size=n_docs)
    noise = rng.standard_normal((n_docs, dense_dim)) * dim_scales[None, :]
    noise = noise @ basis_q.T
    noise /= np.linalg.norm(noise, axis=1, keepdims=True)
    dense_vecs = topic_centers[topics] + rng.uniform(0.45, 0.70, size=(n_docs, 1)) * noise
    dense_vecs /= np.linalg.norm(dense_vecs, axis=1, keepdims=True)

    # SPLADE-like broad, overlapping topic vocabularies + heavy shared expansion terms
    n_shared = 600
    n_topic_pool = vocab_size - n_shared
    terms_per_topic = 180  # wide overlap across topics
    topic_zipf = 1.0 / (np.arange(1, terms_per_topic + 1) ** 0.45)
    topic_zipf /= topic_zipf.sum()
    shared_zipf = 1.0 / (np.arange(1, n_shared + 1) ** 0.55)
    shared_zipf /= shared_zipf.sum()

    topic_vocab = np.zeros((n_topics, terms_per_topic), dtype=np.int32)
    stride = n_topic_pool // n_topics
    for t in range(n_topics):
        start = (t * stride) % n_topic_pool
        topic_vocab[t] = n_shared + (start + np.arange(terms_per_topic)) % n_topic_pool

    rows, cols, vals = [], [], []
    for d in range(n_docs):
        st = topics[d]
        t_terms = rng.choice(topic_vocab[st], size=75, replace=False, p=topic_zipf)
        s_terms = rng.choice(n_shared, size=45, replace=False, p=shared_zipf)
        all_t = np.concatenate([t_terms, s_terms])
        # SPLADE-like continuous log-saturated positive weights (flat/heavy-tailed)
        w_topic = np.log1p(rng.exponential(scale=1.2, size=len(t_terms)))
        w_shared = np.log1p(rng.exponential(scale=0.6, size=len(s_terms)))
        w_all = np.concatenate([w_topic, w_shared])
        w_all /= np.linalg.norm(w_all)
        rows.extend([d] * len(all_t))
        cols.extend(all_t.tolist())
        vals.extend(w_all.tolist())

    mat = sparse.csr_matrix(
        (np.array(vals, dtype=np.float64), (np.array(rows, dtype=np.int32), np.array(cols, dtype=np.int32))),
        shape=(n_docs, vocab_size),
    )

    queries_sparse = []
    queries_dense = np.zeros((n_queries, dense_dim), dtype=np.float64)
    for qi in range(n_queries):
        qt_id = int(rng.integers(0, n_topics))
        qn = rng.standard_normal(dense_dim) * dim_scales
        qn = qn @ basis_q.T
        qn /= np.linalg.norm(qn)
        qv = topic_centers[qt_id] + 0.40 * qn
        qv /= np.linalg.norm(qv)
        queries_dense[qi] = qv

        # 12 expanded query terms (8 topic + 4 shared)
        q_t = rng.choice(topic_vocab[qt_id], size=8, replace=False, p=topic_zipf)
        q_s = rng.choice(n_shared, size=4, replace=False, p=shared_zipf)
        q_all = np.concatenate([q_t, q_s])
        qw = np.concatenate([
            np.log1p(rng.exponential(scale=1.5, size=8)),
            np.log1p(rng.exponential(scale=0.5, size=4)),
        ])
        qw /= np.linalg.norm(qw)
        queries_sparse.append({int(t): float(w) for t, w in zip(q_all, qw)})

    return HybridCorpus(
        name="synthetic_splade",
        n_docs=n_docs,
        vocab_size=vocab_size,
        dense_dim=dense_dim,
        sparse_csr=mat,
        dense_vecs=dense_vecs,
        queries_sparse=queries_sparse,
        queries_dense=queries_dense,
        dense_topics=topics,
        sparse_topics=topics,
    )


# =============================================================================
# Main Runner for Pathways B, C, D
# =============================================================================

def main() -> None:
    results = {}

    # -------------------------------------------------------------------------
    # Pathway B & D1: Certified INT8 Subspace, MEB vs Mean, Adaptive Rank
    # -------------------------------------------------------------------------
    print("=" * 80)
    print("PATHWAY B & D1: Certified INT8 Subspace, MEB 1-Center, Adaptive Rank (N=10K)")
    print("=" * 80)
    corpus = generate_synthetic_corpus("correlated", n_docs=10_000, n_queries=50, seed=42)
    perm = compute_doc_ordering(corpus, layout="coclustered", n_clusters=128, seed=42)
    dense_reordered = np.ascontiguousarray(corpus.dense_vecs[perm])

    b_bounds = CertifiedINT8AndMEBBounds(dense_reordered, block_size=64, subspace_rank=4)
    all_dots = corpus.queries_dense @ dense_reordered.T
    exact_max = np.array([
        all_dots[:, int(b_bounds.block_starts[g]):int(b_bounds.block_ends[g]) + 1].max(axis=1)
        for g in range(b_bounds.n_blocks)
    ]).T

    modes = [
        "ball_mean", "ball_meb", "ball_int8",
        "subspace_fp32", "subspace_int8", "min_env_int8", "subspace_adaptive",
    ]
    print(f"{'Mode':<20} {'MeanExcess':>11} {'MedExcess':>11} {'P95Excess':>11} {'Viol':>6} {'Meta B/doc':>11}")
    pb_res = {}
    for m in modes:
        ex_list = []
        viol = 0
        for qi in range(len(corpus.queries_dense)):
            ub = b_bounds.compute_bounds(corpus.queries_dense[qi], m)
            diff = ub - exact_max[qi]
            viol += int((diff < 0.0).sum())
            ex_list.append(diff)
        assert viol == 0, f"CERTIFICATION VIOLATION in {m}!"
        arr = np.concatenate(ex_list)
        meta_b = b_bounds.meta_bytes_per_doc(m)
        pb_res[m] = {
            "mean_excess": float(arr.mean()),
            "median_excess": float(np.median(arr)),
            "p95_excess": float(np.percentile(arr, 95)),
            "violations": viol,
            "meta_bytes_per_doc": meta_b,
        }
        print(f"{m:<20} {arr.mean():>11.4f} {np.median(arr):>11.4f} {np.percentile(arr, 95):>11.4f} {viol:>6d} {meta_b:>11.2f}")

    # Also report MEB vs Mean average radius R_B
    print(f"\nMean block radius R_B: mean_centroid={b_bounds.r_mean.mean():.4f} vs MEB_1center={b_bounds.r_meb.mean():.4f} "
          f"(reduction={(1.0 - b_bounds.r_meb.mean()/b_bounds.r_mean.mean())*100:.2f}%)")
    print(f"INT8 ball radius inflation vs FP32: mean R_B {b_bounds.r_mean.mean():.4f} -> {b_bounds.r_ball_int8.mean():.4f}")
    print(f"INT8 subspace R_perp vs FP32:       mean R_perp {b_bounds.r_perp_fp32.mean():.4f} -> {b_bounds.r_perp_int8.mean():.4f}")
    print(f"INT8 gamma_B = 1/lambda_max(V^T V): min={b_bounds.gamma_int8.min():.5f}, mean={b_bounds.gamma_int8.mean():.5f}")
    results["pathway_b_d1"] = pb_res

    # -------------------------------------------------------------------------
    # Pathway C: Dense-Guided Threshold Warm-Start (Correlated & Orthogonal)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("PATHWAY C: Dense-Guided Threshold Warm-Start (W in {0, 1, 2}, k=10, min_env)")
    print("=" * 80)
    pc_res = {}
    for regime in ("correlated", "orthogonal"):
        corp = generate_synthetic_corpus(regime, n_docs=10_000, n_queries=50, seed=42)
        p_ord = compute_doc_ordering(corp, layout="coclustered", n_clusters=128, seed=42)
        idx = HybridBMWIndex(corp, doc_perm=p_ord, doc_block_size=64, subspace_rank=4)
        sp_reordered = corp.sparse_csr[p_ord].tocsr()
        pc_res[regime] = {}

        print(f"\nRegime: {regime.upper()}")
        print(f"{'alpha':>5} {'W=0 Skip':>10} {'W=1 Skip':>10} {'W=2 Skip':>10} {'Delta(W=1)':>11} {'ExactRec':>9}")
        for alpha in (0.1, 0.3, 0.5, 0.7, 0.9):
            gt_list = [idx.search_bruteforce(corp.queries_sparse[qi], corp.queries_dense[qi], alpha, 10) for qi in range(50)]
            skips = {}
            for W in (0, 1, 2):
                tot = 0
                for qi in range(50):
                    if W == 0:
                        res, st = idx.search_hybrid_bmw(corp.queries_sparse[qi], corp.queries_dense[qi], alpha, 10, bound_type="min_env")
                        tot += st["docs_scored_total"]
                    else:
                        res, st = search_hybrid_bmw_warmstart(idx, sp_reordered, corp.queries_sparse[qi], corp.queries_dense[qi], alpha, 10, bound_type="min_env", warm_blocks=W)
                        tot += st["docs_total"]
                    # Exactness check
                    gt = gt_list[qi]
                    for (s1, _), (s2, _) in zip(res, gt):
                        assert abs(s1 - s2) <= 1e-10, f"Warm-start exactness failure! {s1} vs {s2}"
                skips[W] = 1.0 - tot / (50 * 10_000)
            pc_res[regime][str(alpha)] = skips
            print(f"{alpha:>5.1f} {skips[0]*100:>9.2f}% {skips[1]*100:>9.2f}% {skips[2]*100:>9.2f}% {(skips[1]-skips[0])*100:>+10.2f}% {'100.0%':>9}")
    results["pathway_c"] = pc_res

    # -------------------------------------------------------------------------
    # Pathway D2: Heavy-Tailed SPLADE-like Sparse Postings (N=10K)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("PATHWAY D2: Heavy-Tailed SPLADE-like Sparse Postings (~120 nnz/doc, 12 q-terms)")
    print("=" * 80)
    splade_corp = generate_splade_like_corpus(n_docs=10_000, n_queries=50, seed=101)
    p_splade = compute_doc_ordering(splade_corp, layout="coclustered", n_clusters=128, seed=101)
    idx_splade = HybridBMWIndex(splade_corp, doc_perm=p_splade, doc_block_size=64, subspace_rank=4)
    sp_splade_re = splade_corp.sparse_csr[p_splade].tocsr()

    pd_res = {}
    print(f"{'alpha':>5} {'k':>4} {'Trivial':>10} {'Ball':>10} {'Subspace':>10} {'MinEnv':>10} {'MinEnv+W1':>11} {'ExactRec':>9}")
    for k in (10, 100):
        for alpha in (0.1, 0.3, 0.5, 0.7, 0.9):
            gt_list = [idx_splade.search_bruteforce(splade_corp.queries_sparse[qi], splade_corp.queries_dense[qi], alpha, k) for qi in range(50)]
            row = {}
            for bt in ("trivial", "ball", "subspace", "min_env"):
                tot = 0
                for qi in range(50):
                    res, st = idx_splade.search_hybrid_bmw(splade_corp.queries_sparse[qi], splade_corp.queries_dense[qi], alpha, k, bound_type=bt)
                    tot += st["docs_scored_total"]
                    for (s1, _), (s2, _) in zip(res, gt_list[qi]):
                        assert abs(s1 - s2) <= 1e-10
                row[bt] = 1.0 - tot / (50 * 10_000)

            tot_w1 = 0
            for qi in range(50):
                res, st = search_hybrid_bmw_warmstart(idx_splade, sp_splade_re, splade_corp.queries_sparse[qi], splade_corp.queries_dense[qi], alpha, k, bound_type="min_env", warm_blocks=1)
                tot_w1 += st["docs_total"]
                for (s1, _), (s2, _) in zip(res, gt_list[qi]):
                    assert abs(s1 - s2) <= 1e-10
            row["min_env_w1"] = 1.0 - tot_w1 / (50 * 10_000)
            pd_res[f"a={alpha}_k={k}"] = row
            print(
                f"{alpha:>5.1f} {k:>4d} {row['trivial']*100:>9.2f}% {row['ball']*100:>9.2f}% "
                f"{row['subspace']*100:>9.2f}% {row['min_env']*100:>9.2f}% {row['min_env_w1']*100:>10.2f}% {'100.0%':>9}"
            )
    results["pathway_d2_splade"] = pd_res

    with open("loop2_python_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("\nSaved Loop 2 Python ablation results to loop2_python_results.json")


if __name__ == "__main__":
    main()
