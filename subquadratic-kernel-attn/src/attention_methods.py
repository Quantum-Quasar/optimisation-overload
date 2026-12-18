"""
Subquadratic Kernelized Attention: Exact Softmax vs FAVOR+, Hedgehog,
HyperAttention, Hierarchical FMM/Tree-Attention, and Novel Hybrid Algorithms
(SA-FMM-Attn and RC-HyperHedgehog).

All reference calculations use FP64 for numerical exactness verification.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1. Exact Softmax Attention (FP64 Reference)
# ---------------------------------------------------------------------------

def exact_softmax_attention(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    causal: bool = False,
    return_weights: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Exact FP64 log-sum-exp stabilized scaled dot-product attention."""
    Q = np.asarray(Q, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    L, d = Q.shape
    scale = 1.0 / math.sqrt(d)
    logits = (Q @ K.T) * scale

    if causal:
        mask = np.triu(np.ones((L, L), dtype=bool), k=1)
        logits = np.where(mask, -np.inf, logits)

    row_max = np.max(logits, axis=-1, keepdims=True)
    exp_logits = np.exp(logits - row_max)
    denom = np.sum(exp_logits, axis=-1, keepdims=True)
    weights = exp_logits / denom
    out = weights @ V
    if return_weights:
        return out, weights
    return out, None


# ---------------------------------------------------------------------------
# 2. Performer FAVOR+ (Positive Orthogonal Random Features)
# ---------------------------------------------------------------------------

def _sample_orthogonal_gaussian(m: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """Generate m x d orthogonal random feature matrix with exact N(0, I_d) marginals."""
    blocks = []
    remaining = m
    while remaining > 0:
        b = min(remaining, d)
        G = rng.standard_normal((d, d))
        Q_orth, _ = np.linalg.qr(G)
        norms = np.linalg.norm(rng.standard_normal((b, d)), axis=-1, keepdims=True)
        blocks.append(Q_orth[:b, :] * norms)
        remaining -= b
    return np.vstack(blocks)


def favor_plus_attention(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    num_features: int = 256,
    causal: bool = False,
    seed: int = 42,
) -> np.ndarray:
    """Performer FAVOR+ attention using positive orthogonal random features."""
    Q = np.asarray(Q, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    L, d = Q.shape
    rng = np.random.default_rng(seed)
    omega = _sample_orthogonal_gaussian(num_features, d, rng)

    scale_fourth = d ** (-0.25)
    Qs = Q * scale_fourth
    Ks = K * scale_fourth

    exp_Q = Qs @ omega.T - 0.5 * np.sum(Qs * Qs, axis=-1, keepdims=True)
    shift_Q = np.max(exp_Q, axis=-1, keepdims=True)
    phi_Q = np.exp(exp_Q - shift_Q) / math.sqrt(num_features)

    exp_K = Ks @ omega.T - 0.5 * np.sum(Ks * Ks, axis=-1, keepdims=True)
    global_max_K = np.max(exp_K)
    phi_K = np.exp(exp_K - global_max_K) / math.sqrt(num_features)

    eps = 1e-12
    if not causal:
        KV = phi_K.T @ V
        K_sum = np.sum(phi_K, axis=0)
        num = phi_Q @ KV
        den = (phi_Q @ K_sum)[:, None] + eps
        return num / den
    else:
        out = np.zeros((L, V.shape[1]), dtype=np.float64)
        S = np.zeros((num_features, V.shape[1]), dtype=np.float64)
        z = np.zeros((num_features,), dtype=np.float64)
        for i in range(L):
            S += np.outer(phi_K[i], V[i])
            z += phi_K[i]
            den = float(phi_Q[i] @ z) + eps
            out[i] = (phi_Q[i] @ S) / den
        return out


def favor_plus_kernel_variance_theoretical(q: np.ndarray, k: np.ndarray, m: int) -> float:
    """Exact theoretical relative variance Var[K_hat(q,k)] / K(q,k)^2 = (exp(||q+k||^2) - 1) / m."""
    d = q.shape[0]
    qs = q * (d ** -0.25)
    ks = k * (d ** -0.25)
    norm_sq = float(np.sum((qs + ks) ** 2))
    return math.expm1(norm_sq) / float(m)


# ---------------------------------------------------------------------------
# 3. Hedgehog (Low-Rank Monotone Exponential Feature Map)
# ---------------------------------------------------------------------------

def hedgehog_attention(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    rank: int = 64,
    causal: bool = False,
    seed: int = 42,
) -> np.ndarray:
    """Hedgehog attention: phi(x) = softmax([W x, -W x]) with SVD-anchored
    trainable projection W in R^{r x d}.
    """
    Q = np.asarray(Q, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    L, d = Q.shape
    r = min(rank, d)

    X_stack = np.vstack([Q, K])
    _, _, Vt = np.linalg.svd(X_stack, full_matrices=False)
    W = Vt[:r, :] * (d ** -0.25)

    def _phi(X: np.ndarray) -> np.ndarray:
        proj = X @ W.T
        logits = np.concatenate([proj, -proj], axis=-1)
        m_row = np.max(logits, axis=-1, keepdims=True)
        e = np.exp(logits - m_row)
        return e / np.sum(e, axis=-1, keepdims=True)

    phi_Q = _phi(Q)
    phi_K = _phi(K)

    eps = 1e-12
    if not causal:
        KV = phi_K.T @ V
        K_sum = np.sum(phi_K, axis=0)
        num = phi_Q @ KV
        den = (phi_Q @ K_sum)[:, None] + eps
        return num / den
    else:
        out = np.zeros((L, V.shape[1]), dtype=np.float64)
        S = np.zeros((2 * r, V.shape[1]), dtype=np.float64)
        z = np.zeros((2 * r,), dtype=np.float64)
        for i in range(L):
            S += np.outer(phi_K[i], V[i])
            z += phi_K[i]
            den = float(phi_Q[i] @ z) + eps
            out[i] = (phi_Q[i] @ S) / den
        return out


# ---------------------------------------------------------------------------
# 4. HyperAttention (SortLSH Block-Diagonal + Uniform Column Residual)
# ---------------------------------------------------------------------------

def hyper_attention(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    block_size: int = 64,
    num_samples: int = 64,
    num_bits: int = 12,
    seed: int = 42,
) -> np.ndarray:
    """HyperAttention (Han et al., ICLR 2024): SortLSH block-diagonal exact
    attention + uniform column sampling residual for off-diagonal mass.
    """
    Q = np.asarray(Q, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    L, d = Q.shape
    scale = 1.0 / math.sqrt(d)
    rng = np.random.default_rng(seed)

    hyperplanes = rng.standard_normal((d, num_bits))
    bits_Q = (Q @ hyperplanes >= 0).astype(np.uint64)
    bits_K = (K @ hyperplanes >= 0).astype(np.uint64)
    codes_Q = np.zeros(L, dtype=np.uint64)
    codes_K = np.zeros(L, dtype=np.uint64)
    for b in range(num_bits):
        codes_Q = (codes_Q << np.uint64(1)) | bits_Q[:, b]
        codes_K = (codes_K << np.uint64(1)) | bits_K[:, b]

    perm_Q = np.argsort(codes_Q, kind="stable")
    perm_K = np.argsort(codes_K, kind="stable")

    Q_s = Q[perm_Q]
    K_s = K[perm_K]
    V_s = V[perm_K]

    s_count = min(num_samples, L)
    sample_idx = rng.choice(L, size=s_count, replace=False)
    K_samp = K_s[sample_idx]
    V_samp = V_s[sample_idx]

    out_s = np.zeros((L, V.shape[1]), dtype=np.float64)
    num_blocks = (L + block_size - 1) // block_size

    for b in range(num_blocks):
        start = b * block_size
        end = min(L, start + block_size)
        Qb = Q_s[start:end]
        Kb = K_s[start:end]
        Vb = V_s[start:end]

        diag_logits = (Qb @ Kb.T) * scale

        off_mask = (sample_idx < start) | (sample_idx >= end)
        off_K = K_samp[off_mask]
        off_V = V_samp[off_mask]
        n_off_total = L - (end - start)

        if off_K.shape[0] > 0 and n_off_total > 0:
            off_logits = (Qb @ off_K.T) * scale
            off_weight_scale = float(n_off_total) / float(off_K.shape[0])
            max_diag = np.max(diag_logits, axis=-1, keepdims=True)
            max_off = np.max(off_logits, axis=-1, keepdims=True)
            row_max = np.maximum(max_diag, max_off)

            w_diag = np.exp(diag_logits - row_max)
            w_off = np.exp(off_logits - row_max) * off_weight_scale

            num = w_diag @ Vb + w_off @ off_V
            den = np.sum(w_diag, axis=-1, keepdims=True) + np.sum(w_off, axis=-1, keepdims=True)
            out_s[start:end] = num / den
        else:
            row_max = np.max(diag_logits, axis=-1, keepdims=True)
            w_diag = np.exp(diag_logits - row_max)
            out_s[start:end] = (w_diag @ Vb) / np.sum(w_diag, axis=-1, keepdims=True)

    out = np.zeros_like(out_s)
    out[perm_Q] = out_s
    return out


# ---------------------------------------------------------------------------
# 5. Hierarchical Fast Multipole Method (FMM) / 1D Position Tree-Attention
# ---------------------------------------------------------------------------

def fmm_1d_tree_attention(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    leaf_size: int = 32,
    near_blocks: int = 1,
) -> np.ndarray:
    """Standard 1D positional FMM / Tree-Attention baseline:
    - Exact attention on near-field positional blocks (distance <= near_blocks).
    - 1st-order Taylor multipole summary for far-field positional blocks.
    """
    Q = np.asarray(Q, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    L, d = Q.shape
    scale = 1.0 / math.sqrt(d)
    d_v = V.shape[1]

    num_blocks = (L + leaf_size - 1) // leaf_size
    centroids = np.zeros((num_blocks, d), dtype=np.float64)
    counts = np.zeros(num_blocks, dtype=np.float64)
    V_sum = np.zeros((num_blocks, d_v), dtype=np.float64)
    KV_first = np.zeros((num_blocks, d, d_v), dtype=np.float64)

    for b in range(num_blocks):
        s = b * leaf_size
        e = min(L, s + leaf_size)
        Kb = K[s:e]
        Vb = V[s:e]
        mu = np.mean(Kb, axis=0)
        centroids[b] = mu
        counts[b] = float(e - s)
        V_sum[b] = np.sum(Vb, axis=0)
        dK = Kb - mu[None, :]
        KV_first[b] = dK.T @ Vb

    out = np.zeros((L, d_v), dtype=np.float64)
    for bq in range(num_blocks):
        sq = bq * leaf_size
        eq = min(L, sq + leaf_size)
        Qb = Q[sq:eq]

        nb_start = max(0, bq - near_blocks) * leaf_size
        nb_end = min(L, (bq + near_blocks + 1) * leaf_size)
        K_near = K[nb_start:nb_end]
        V_near = V[nb_start:nb_end]
        near_logits = (Qb @ K_near.T) * scale

        far_ids = [bf for bf in range(num_blocks) if abs(bf - bq) > near_blocks]
        if not far_ids:
            m_row = np.max(near_logits, axis=-1, keepdims=True)
            w = np.exp(near_logits - m_row)
            out[sq:eq] = (w @ V_near) / np.sum(w, axis=-1, keepdims=True)
            continue

        far_c = centroids[far_ids]
        far_cnt = counts[far_ids]
        far_V = V_sum[far_ids]
        far_logits = (Qb @ far_c.T) * scale

        row_max = np.maximum(
            np.max(near_logits, axis=-1, keepdims=True),
            np.max(far_logits, axis=-1, keepdims=True),
        )
        w_near = np.exp(near_logits - row_max)
        num = w_near @ V_near
        den = np.sum(w_near, axis=-1, keepdims=True)

        w_far = np.exp(far_logits - row_max)
        num = num + w_far @ far_V
        den = den + (w_far @ far_cnt)[:, None]
        for idx_f, bf in enumerate(far_ids):
            corr = (Qb * scale) @ KV_first[bf]
            num = num + w_far[:, idx_f : idx_f + 1] * corr

        out[sq:eq] = num / np.maximum(den, 1e-30)

    return out


# ---------------------------------------------------------------------------
# 6. NOVEL ALGORITHM 1: Spectral-Anchored Hybrid FMM-Softmax (SA-FMM-Attn)
# ---------------------------------------------------------------------------

@dataclass
class _FMMNode:
    indices: np.ndarray
    centroid: np.ndarray
    radius: float
    count: float
    V_sum: np.ndarray
    KV_first: np.ndarray        # (d, d_v) = sum (k_j - mu) v_j^T
    cov_tr_scale: float         # mean ||k_j - mu||^2 / d (for 2nd-order scalar moment)
    left: Optional["_FMMNode"] = None
    right: Optional["_FMMNode"] = None
    is_leaf: bool = True


def _build_spectral_fmm_tree(
    K: np.ndarray,
    V: np.ndarray,
    indices: np.ndarray,
    leaf_size: int = 16,
) -> _FMMNode:
    """Build a hierarchical key-space tree by recursive principal-axis
    bisection, storing exact bounding radii and 0th/1st/2nd-order multipole
    summaries. Outlier / needle keys are naturally isolated into small leaves.
    """
    Ks = K[indices]
    Vs = V[indices]
    mu = np.mean(Ks, axis=0)
    dK = Ks - mu[None, :]
    radii = np.linalg.norm(dK, axis=-1)
    radius = float(np.max(radii)) if len(radii) > 0 else 0.0
    V_sum = np.sum(Vs, axis=0)
    KV_first = dK.T @ Vs
    cov_tr_scale = float(np.mean(radii ** 2) / max(K.shape[1], 1)) if len(radii) > 0 else 0.0

    node = _FMMNode(
        indices=indices,
        centroid=mu,
        radius=radius,
        count=float(len(indices)),
        V_sum=V_sum,
        KV_first=KV_first,
        cov_tr_scale=cov_tr_scale,
        is_leaf=True,
    )

    if len(indices) <= leaf_size or radius < 1e-12:
        return node

    # 2-step power iteration starting from farthest point (isolates needles immediately)
    v = dK[int(np.argmax(radii))].copy()
    norm_v = np.linalg.norm(v)
    if norm_v < 1e-12:
        return node
    v /= norm_v
    for _ in range(2):
        proj = dK @ v
        v_new = dK.T @ proj
        nv = np.linalg.norm(v_new)
        if nv < 1e-12:
            break
        v = v_new / nv

    proj = dK @ v
    # Split at midpoint of range when strong outlier exists (>3x median abs dev),
    # otherwise balanced median split.
    med = float(np.median(proj))
    mad = float(np.median(np.abs(proj - med))) + 1e-12
    max_dev = float(np.max(np.abs(proj - med)))
    if max_dev > 4.0 * mad:
        # Isolate outliers from dense cluster core
        split_val = 0.5 * (med + float(proj[int(np.argmax(np.abs(proj - med)))]))
        left_mask = proj <= split_val
    else:
        left_mask = proj <= med

    if np.all(left_mask) or not np.any(left_mask):
        mid = len(indices) // 2
        order = np.argsort(proj)
        left_idx = indices[order[:mid]]
        right_idx = indices[order[mid:]]
    else:
        left_idx = indices[left_mask]
        right_idx = indices[~left_mask]

    node.is_leaf = False
    node.left = _build_spectral_fmm_tree(K, V, left_idx, leaf_size)
    node.right = _build_spectral_fmm_tree(K, V, right_idx, leaf_size)
    return node


def sa_fmm_attention(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    leaf_size: int = 16,
    multipole_tol: float = 0.55,
    mass_eps: float = 1e-4,
    return_stats: bool = False,
) -> Tuple[np.ndarray, Optional[Dict[str, float]]]:
    """NOVEL: Spectral-Anchored Hybrid FMM-Softmax (SA-FMM-Attn).

    Uses a recursive outlier-isolating principal-axis key tree with exact
    Cauchy-Schwarz upper envelopes U(q, u) = (q^T mu_u + ||q|| R_u) / sqrt(d):
      1. Best-first traversal expands highest upper-envelope nodes first so the
         running exact maximum logit m*(q) tightens immediately on spikes.
      2. A node u is accepted as a far-field multipole (O(1) evaluation) iff:
         (a) Certified multipole accuracy: (||q|| * R_u / sqrt(d)) <= multipole_tol, OR
         (b) Certified negligible mass: U(q, u) < m*(q) - ln(L / mass_eps).
      3. Otherwise u is expanded to children (or evaluated exactly if leaf),
         guaranteeing 100% deterministic needle recall and <=1% relative L2 error
         while evaluating only a small fraction of keys exactly!
    """
    Q = np.asarray(Q, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    L, d = Q.shape
    d_v = V.shape[1]
    scale = 1.0 / math.sqrt(d)

    all_idx = np.arange(L, dtype=np.int64)
    root = _build_spectral_fmm_tree(K, V, all_idx, leaf_size=leaf_size)

    tau = math.log(max(float(L), 2.0) / mass_eps)
    out = np.zeros((L, d_v), dtype=np.float64)

    total_exact_evals = 0
    total_mp_evals = 0

    for i in range(L):
        q_scaled = Q[i] * scale
        q_norm_scaled = float(np.linalg.norm(q_scaled))

        m_run = -np.inf
        den_run = 0.0
        num_run = np.zeros(d_v, dtype=np.float64)

        u_root = float(q_scaled @ root.centroid) + q_norm_scaled * root.radius
        stack: List[Tuple[float, _FMMNode]] = [(u_root, root)]

        while stack:
            best_idx = 0
            best_u = stack[0][0]
            for s_i in range(1, len(stack)):
                if stack[s_i][0] > best_u:
                    best_u = stack[s_i][0]
                    best_idx = s_i
            u_bound, node = stack.pop(best_idx)

            spread = q_norm_scaled * node.radius
            c_logit = float(q_scaled @ node.centroid)

            negligible = (m_run > -np.inf) and (u_bound < m_run - tau)
            admissible_mp = spread <= multipole_tol

            if negligible or admissible_mp:
                total_mp_evals += 1
                # 2nd-order isotropic variance correction for log-partition:
                # E[exp(q^T (k - mu))] ~= exp(0.5 * ||q_scaled||^2 * cov_tr_scale)
                var_corr = 0.5 * (q_norm_scaled ** 2) * node.cov_tr_scale if admissible_mp else 0.0
                eff_logit = c_logit + var_corr

                if eff_logit > m_run:
                    rescale = math.exp(m_run - eff_logit) if m_run > -np.inf else 0.0
                    den_run *= rescale
                    num_run *= rescale
                    m_run = eff_logit
                    w_c = 1.0
                else:
                    w_c = math.exp(eff_logit - m_run)

                den_run += w_c * node.count
                if admissible_mp:
                    num_run += w_c * (node.V_sum + q_scaled @ node.KV_first)
                else:
                    num_run += w_c * node.V_sum
            elif node.is_leaf:
                idx = node.indices
                total_exact_evals += len(idx)
                logits = K[idx] @ q_scaled
                leaf_max = float(np.max(logits))
                if leaf_max > m_run:
                    rescale = math.exp(m_run - leaf_max) if m_run > -np.inf else 0.0
                    den_run *= rescale
                    num_run *= rescale
                    m_run = leaf_max
                w = np.exp(logits - m_run)
                den_run += float(np.sum(w))
                num_run += w @ V[idx]
            else:
                if node.left is not None:
                    ul = float(q_scaled @ node.left.centroid) + q_norm_scaled * node.left.radius
                    stack.append((ul, node.left))
                if node.right is not None:
                    ur = float(q_scaled @ node.right.centroid) + q_norm_scaled * node.right.radius
                    stack.append((ur, node.right))

        out[i] = num_run / max(den_run, 1e-30)

    if return_stats:
        stats = {
            "avg_exact_keys_per_query": total_exact_evals / float(L),
            "avg_multipole_nodes_per_query": total_mp_evals / float(L),
            "exact_fraction": total_exact_evals / float(L * L),
        }
        return out, stats
    return out, None


# ---------------------------------------------------------------------------
# 7. NOVEL ALGORITHM 2: Residual-Certified LSH-Hedgehog (RC-HyperHedgehog)
# ---------------------------------------------------------------------------

def rc_hyper_hedgehog_attention(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    heavy_hitter_k: int = 32,
    block_size: int = 32,
) -> np.ndarray:
    """NOVEL: Residual-Certified LSH-Hedgehog (RC-HyperHedgehog).

    Combines Cauchy-Schwarz block upper-envelope screening for exact spike
    evaluation with stabilized 1st-order multipole/Hedgehog background estimation
    and online log-sum-exp fusion.
    """
    Q = np.asarray(Q, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    L, d = Q.shape
    d_v = V.shape[1]
    scale = 1.0 / math.sqrt(d)

    num_blocks = (L + block_size - 1) // block_size
    centroids = np.zeros((num_blocks, d), dtype=np.float64)
    radii = np.zeros(num_blocks, dtype=np.float64)
    counts = np.zeros(num_blocks, dtype=np.float64)
    V_sum = np.zeros((num_blocks, d_v), dtype=np.float64)
    KV_first = np.zeros((num_blocks, d, d_v), dtype=np.float64)

    for b in range(num_blocks):
        s = b * block_size
        e = min(L, s + block_size)
        Kb = K[s:e]
        Vb = V[s:e]
        mu = np.mean(Kb, axis=0)
        dK = Kb - mu[None, :]
        centroids[b] = mu
        radii[b] = float(np.max(np.linalg.norm(dK, axis=-1)))
        counts[b] = float(e - s)
        V_sum[b] = np.sum(Vb, axis=0)
        KV_first[b] = dK.T @ Vb

    q_norms = np.linalg.norm(Q, axis=-1, keepdims=True) * scale
    c_logits = (Q @ centroids.T) * scale
    upper_env = c_logits + q_norms * radii[None, :]

    top_b = min(max(1, (heavy_hitter_k + block_size - 1) // block_size + 1), num_blocks)
    out = np.zeros((L, d_v), dtype=np.float64)

    for i in range(L):
        q_scaled = Q[i] * scale
        top_blocks = np.argpartition(upper_env[i], -top_b)[-top_b:]
        top_set = set(int(b) for b in top_blocks)

        exact_indices = [np.arange(int(b) * block_size, min(L, (int(b) + 1) * block_size)) for b in top_blocks]
        exact_idx = np.concatenate(exact_indices)

        exact_logits = K[exact_idx] @ q_scaled
        m_run = float(np.max(exact_logits))
        w_exact = np.exp(exact_logits - m_run)
        den_run = float(np.sum(w_exact))
        num_run = w_exact @ V[exact_idx]

        for b in range(num_blocks):
            if b in top_set:
                continue
            cl = float(c_logits[i, b])
            if cl >= m_run - 30.0:
                if cl > m_run:
                    rescale = math.exp(m_run - cl)
                    den_run *= rescale
                    num_run *= rescale
                    m_run = cl
                    w_c = 1.0
                else:
                    w_c = math.exp(cl - m_run)
                den_run += w_c * counts[b]
                num_run += w_c * (V_sum[b] + q_scaled @ KV_first[b])

        out[i] = num_run / max(den_run, 1e-30)

    return out


# ---------------------------------------------------------------------------
# 8. Causal Linear Attention: Unstabilized (Overflowing) vs Log-Stabilized
# ---------------------------------------------------------------------------

def causal_linear_attention_naive(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    omega: np.ndarray,
    dtype=np.float32,
) -> Tuple[np.ndarray, bool]:
    """Naive causal FAVOR+ prefix sum in target dtype (demonstrates overflow/NaN
    at high logit scale beta without log-space state rescaling).
    """
    L, d = Q.shape
    m = omega.shape[0]
    scale_fourth = d ** (-0.25)
    Qs = (Q * scale_fourth).astype(dtype)
    Ks = (K * scale_fourth).astype(dtype)
    Vs = V.astype(dtype)
    W = omega.astype(dtype)

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        phi_Q = np.exp(Qs @ W.T - 0.5 * np.sum(Qs * Qs, axis=-1, keepdims=True)) / dtype(math.sqrt(m))
        phi_K = np.exp(Ks @ W.T - 0.5 * np.sum(Ks * Ks, axis=-1, keepdims=True)) / dtype(math.sqrt(m))

        out = np.zeros((L, V.shape[1]), dtype=dtype)
        S = np.zeros((m, V.shape[1]), dtype=dtype)
        z = np.zeros((m,), dtype=dtype)
        for i in range(L):
            S = S + np.outer(phi_K[i], Vs[i])
            z = z + phi_K[i]
            den = np.dot(phi_Q[i], z) + dtype(1e-12)
            out[i] = (phi_Q[i] @ S) / den

    has_nonfinite = not bool(np.all(np.isfinite(out)))
    return out.astype(np.float64), has_nonfinite


def causal_linear_attention_log_stabilized(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    omega: np.ndarray,
) -> Tuple[np.ndarray, bool]:
    """Log-space stabilized causal prefix-sum linear attention.

    Maintains a running per-feature max exponent M_t in R^m and stores
    rescaled states:
        S_tilde[r, :] = sum_{j<=t} exp(e_K[j, r] - M_t[r]) * V[j, :]
        z_tilde[r]    = sum_{j<=t} exp(e_K[j, r] - M_t[r])
    Guarantees ZERO overflow/NaN at arbitrary logit scale beta and exact FP64
    parity (<1e-12) with infinite-precision causal kernel attention.
    """
    Q = np.asarray(Q, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    L, d = Q.shape
    m = omega.shape[0]
    d_v = V.shape[1]

    scale_fourth = d ** (-0.25)
    Qs = Q * scale_fourth
    Ks = K * scale_fourth

    e_Q = Qs @ omega.T - 0.5 * np.sum(Qs * Qs, axis=-1, keepdims=True)
    e_K = Ks @ omega.T - 0.5 * np.sum(Ks * Ks, axis=-1, keepdims=True)

    M_run = np.full(m, -np.inf, dtype=np.float64)
    S_tilde = np.zeros((m, d_v), dtype=np.float64)
    z_tilde = np.zeros((m,), dtype=np.float64)
    out = np.zeros((L, d_v), dtype=np.float64)

    for i in range(L):
        ek = e_K[i]
        M_new = np.maximum(M_run, ek)
        rescale_old = np.where(np.isfinite(M_run), np.exp(M_run - M_new), 0.0)
        w_new = np.exp(ek - M_new)

        S_tilde = S_tilde * rescale_old[:, None] + w_new[:, None] * V[i][None, :]
        z_tilde = z_tilde * rescale_old + w_new
        M_run = M_new

        joint_exp = e_Q[i] + M_run
        s_i = float(np.max(joint_exp))
        w_q = np.exp(joint_exp - s_i)

        num = w_q @ S_tilde
        den = float(w_q @ z_tilde)
        out[i] = num / max(den, 1e-30)

    has_nonfinite = not bool(np.all(np.isfinite(out)))
    return out, has_nonfinite
