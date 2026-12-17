"""Multi-Head Latent Attention (MLA, DeepSeek-V2/V3 style).

Implements:
1. Naive materialized KV expansion decode (baseline / dead-end reference).
2. Exact Matrix-Absorbed decode (W_Q @ W_UK^T and W_UV @ W_O), storing ONLY
   (c_t^{KV}, k_t^R) in KV cache and proving exact algebraic parity.
3. Coupled-RoPE negative control demonstrating why un-decoupled RoPE breaks
   matrix absorption because position-dependent R_s does not commute with W_UK^T.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .rope import apply_rope, build_rope_cache, stable_softmax


@dataclass(frozen=True)
class MLAConfig:
    d_model: int = 256
    n_heads: int = 16
    d_c: int = 64          # KV latent compression dimension
    d_c_q: int = 96        # Query latent compression dimension
    d_nope: int = 16       # Non-RoPE key head dimension
    d_rope: int = 8        # Decoupled RoPE key/query head dimension
    d_v: int = 16          # Value head dimension
    rope_base: float = 10000.0

    @property
    def d_qk(self) -> int:
        return self.d_nope + self.d_rope


class MLAAttention:
    """DeepSeek-V2/V3 Multi-Head Latent Attention with Naive vs. Absorbed Decode."""

    def __init__(self, cfg: MLAConfig, seed: int = 7, dtype: np.dtype = np.float64):
        self.cfg = cfg
        self.dtype = dtype
        rng = np.random.default_rng(seed)

        def init_mat(shape: tuple[int, ...], fan_in: int) -> np.ndarray:
            return (rng.standard_normal(shape) / np.sqrt(fan_in)).astype(dtype)

        # Query low-rank projections
        self.W_dq = init_mat((cfg.d_model, cfg.d_c_q), cfg.d_model)
        self.W_uq = init_mat((cfg.d_c_q, cfg.n_heads, cfg.d_nope), cfg.d_c_q)
        self.W_qr = init_mat((cfg.d_c_q, cfg.n_heads, cfg.d_rope), cfg.d_c_q)

        # KV low-rank compression + decoupled RoPE key (shared MQA-style across heads)
        self.W_dkv = init_mat((cfg.d_model, cfg.d_c), cfg.d_model)
        self.W_kr = init_mat((cfg.d_model, cfg.d_rope), cfg.d_model)

        # KV up-projections (used explicitly in naive path, absorbed in fast decode path)
        self.W_uk = init_mat((cfg.d_c, cfg.n_heads, cfg.d_nope), cfg.d_c)
        self.W_uv = init_mat((cfg.d_c, cfg.n_heads, cfg.d_v), cfg.d_c)

        # Output projection: (n_heads, d_v, d_model)
        self.W_o = init_mat((cfg.n_heads, cfg.d_v, cfg.d_model), cfg.n_heads * cfg.d_v)

        # Pre-absorbed matrices (exact algebraic products):
        #   W_q_abs[c_q, h, c_kv] = sum_d W_uq[c_q, h, d] * W_uk[c_kv, h, d]
        #   W_vo_abs[h, c_kv, d_model] = sum_v W_uv[c_kv, h, v] * W_o[h, v, d_model]
        self.W_q_abs = np.einsum("qhd,khd->qhk", self.W_uq, self.W_uk)
        self.W_vo_abs = np.einsum("khv,hvm->hkm", self.W_uv, self.W_o)

    def compress_kv(self, h: np.ndarray, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute compressed KV cache entries (c_kv, k_r) for sequence h: (L, d_model)."""
        cfg = self.cfg
        cos_c, sin_c = build_rope_cache(int(np.max(positions)) + 1, cfg.d_rope, cfg.rope_base, self.dtype)
        c_kv = h @ self.W_dkv  # (L, d_c)
        k_r = apply_rope(h @ self.W_kr, positions, cos_c, sin_c)  # (L, d_rope)
        return c_kv, k_r

    def decode_naive_materialized(
        self,
        h_q: np.ndarray,
        pos_q: int,
        c_kv_cache: np.ndarray,
        k_r_cache: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Naive MLA decode: materialize full K^C and V^C for all L cached tokens.

        Returns:
            output: (d_model,)
            logits: (n_heads, L)
            attn_weights: (n_heads, L)
        """
        cfg = self.cfg
        cos_c, sin_c = build_rope_cache(pos_q + 1, cfg.d_rope, cfg.rope_base, self.dtype)

        # Query
        c_q = h_q @ self.W_dq  # (d_c_q,)
        q_nope = np.einsum("q,qhd->hd", c_q, self.W_uq)  # (n_heads, d_nope)
        q_rope = np.einsum("q,qhr->hr", c_q, self.W_qr)  # (n_heads, d_rope)
        q_rope = apply_rope(q_rope[None, :, :], np.array([pos_q], dtype=np.int64), cos_c, sin_c)[0]

        # Materialize full K^C and V^C from compressed latents (O(L * n_heads * d_c * d_h)!)
        k_nope = np.einsum("lc,chd->lhd", c_kv_cache, self.W_uk)  # (L, n_heads, d_nope)
        v_full = np.einsum("lc,chv->lhv", c_kv_cache, self.W_uv)  # (L, n_heads, d_v)

        # Concatenate decoupled RoPE key (broadcast shared k_r across heads)
        scale = 1.0 / np.sqrt(cfg.d_qk)
        logits_nope = np.einsum("hd,lhd->hl", q_nope, k_nope)
        logits_rope = np.einsum("hr,lr->hl", q_rope, k_r_cache)
        logits = (logits_nope + logits_rope) * scale
        weights = stable_softmax(logits, axis=-1)  # (n_heads, L)

        # Weighted value sum + output projection
        ctx = np.einsum("hl,lhv->hv", weights, v_full)  # (n_heads, d_v)
        out = np.einsum("hv,hvm->m", ctx, self.W_o)  # (d_model,)
        return out, logits, weights

    def decode_absorbed(
        self,
        h_q: np.ndarray,
        pos_q: int,
        c_kv_cache: np.ndarray,
        k_r_cache: np.ndarray,
        use_preabsorbed_vo: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact Matrix-Absorbed MLA decode: operates directly on (c_kv_cache, k_r_cache).

        Key absorption:
            q_nope @ (c_kv @ W_uk)^T == (q_nope @ W_uk^T) @ c_kv^T == (c_q @ W_q_abs) @ c_kv^T
        Value absorption:
            sum_l a_l (c_kv[l] @ W_uv) @ W_o == (sum_l a_l c_kv[l]) @ (W_uv @ W_o)

        Never materializes K^C or V^C of shape (L, n_heads, d_h).
        """
        cfg = self.cfg
        cos_c, sin_c = build_rope_cache(pos_q + 1, cfg.d_rope, cfg.rope_base, self.dtype)

        c_q = h_q @ self.W_dq  # (d_c_q,)
        # Absorbed query in latent space: (n_heads, d_c)
        q_abs = np.einsum("q,qhk->hk", c_q, self.W_q_abs)
        q_rope = np.einsum("q,qhr->hr", c_q, self.W_qr)
        q_rope = apply_rope(q_rope[None, :, :], np.array([pos_q], dtype=np.int64), cos_c, sin_c)[0]

        scale = 1.0 / np.sqrt(cfg.d_qk)
        logits_nope = np.einsum("hk,lk->hl", q_abs, c_kv_cache)
        logits_rope = np.einsum("hr,lr->hl", q_rope, k_r_cache)
        logits = (logits_nope + logits_rope) * scale
        weights = stable_softmax(logits, axis=-1)  # (n_heads, L)

        # Accumulate attention output directly in latent space: (n_heads, d_c)
        latent_ctx = np.einsum("hl,lk->hk", weights, c_kv_cache)
        if use_preabsorbed_vo:
            out = np.einsum("hk,hkm->m", latent_ctx, self.W_vo_abs)
        else:
            # Factored per-token application (even fewer FLOPs when d_v < d_c, still exact)
            v_ctx = np.einsum("hk,khv->hv", latent_ctx, self.W_uv)
            out = np.einsum("hv,hvm->m", v_ctx, self.W_o)
        return out, logits, weights


def demonstrate_coupled_rope_absorption_failure(
    seq_len: int = 128,
    d_c: int = 64,
    d_h: int = 32,
    seed: int = 13,
) -> dict[str, float]:
    """Prove mathematically/numerically that standard (coupled) RoPE breaks MLA absorption.

    Exact coupled RoPE logit:
        l_exact[s] = RoPE(q, t) @ RoPE(c_s @ W_uk, s)^T
                   = (RoPE(q, t) @ R_s^T @ W_uk^T) @ c_s^T

    Because R_s depends on key position s and does not commute with W_uk^T,
    any single-matrix absorption (applying R_t to q and absorbing W_uk^T without R_s,
    or attempting to apply RoPE to c_s in latent space before W_uk) fails catastrophically.
    """
    rng = np.random.default_rng(seed)
    c_kv = rng.standard_normal((seq_len, d_c))
    W_uk = rng.standard_normal((d_c, d_h)) / np.sqrt(d_c)
    q = rng.standard_normal((d_h,))

    pos_k = np.arange(seq_len, dtype=np.int64)
    pos_q = seq_len - 1
    cos_h, sin_h = build_rope_cache(seq_len, d_h)
    cos_c, sin_c = build_rope_cache(seq_len, d_c)

    # Exact coupled-RoPE logits (requires materializing K = c_kv @ W_uk first)
    q_rot = apply_rope(q[None, :], np.array([pos_q]), cos_h, sin_h)[0]
    k_mat = c_kv @ W_uk  # (L, d_h)
    k_rot = apply_rope(k_mat, pos_k, cos_h, sin_h)
    logits_exact = (k_rot @ q_rot) / np.sqrt(d_h)

    # Attempt A: Drop key-side RoPE to absorb W_uk^T into q_rot
    q_abs_no_rk = q_rot @ W_uk.T
    logits_attempt_a = (c_kv @ q_abs_no_rk) / np.sqrt(d_h)

    # Attempt B: Try to commute RoPE into latent space c_kv before W_uk
    c_kv_rot = apply_rope(c_kv, pos_k, cos_c, sin_c)
    logits_attempt_b = (c_kv_rot @ q_abs_no_rk) / np.sqrt(d_h)

    def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

    # Measure commutator norm || W_uk R_s - R_s^{(c)} W_uk ||_F for s=17
    s_test = 17
    # Build explicit block-diagonal rotation matrices R_s (d_h x d_h) and R_s_c (d_c x d_c)
    def rot_mat(cos_row: np.ndarray, sin_row: np.ndarray) -> np.ndarray:
        dim = 2 * len(cos_row)
        R = np.zeros((dim, dim), dtype=np.float64)
        for i in range(len(cos_row)):
            c, s = cos_row[i], sin_row[i]
            R[2 * i, 2 * i] = c
            R[2 * i, 2 * i + 1] = -s
            R[2 * i + 1, 2 * i] = s
            R[2 * i + 1, 2 * i + 1] = c
        return R

    R_h = rot_mat(cos_h[s_test], sin_h[s_test])
    R_c = rot_mat(cos_c[s_test], sin_c[s_test])
    commutator_rel_err = float(
        np.linalg.norm(W_uk @ R_h.T - R_c.T @ W_uk) / np.linalg.norm(W_uk @ R_h.T)
    )

    return {
        "attempt_a_max_abs_logit_err": float(np.max(np.abs(logits_exact - logits_attempt_a))),
        "attempt_a_logit_cosine": cos_sim(logits_exact, logits_attempt_a),
        "attempt_b_max_abs_logit_err": float(np.max(np.abs(logits_exact - logits_attempt_b))),
        "attempt_b_logit_cosine": cos_sim(logits_exact, logits_attempt_b),
        "commutator_rel_frobenius_err": commutator_rel_err,
    }
