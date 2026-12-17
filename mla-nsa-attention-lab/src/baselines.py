"""GQA (Grouped-Query Attention) and Sliding-Window Attention (SWA) baselines."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .rope import apply_rope, build_rope_cache, stable_softmax


@dataclass(frozen=True)
class GQAConfig:
    d_model: int = 256
    n_heads: int = 16
    n_kv_heads: int = 2
    head_dim: int = 16
    rope_base: float = 10000.0

    @property
    def group_size(self) -> int:
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        return self.n_heads // self.n_kv_heads


class GQAAttention:
    """Exact Grouped-Query Attention (MHA when n_kv_heads == n_heads)."""

    def __init__(self, cfg: GQAConfig, seed: int = 42, dtype: np.dtype = np.float64):
        self.cfg = cfg
        self.dtype = dtype
        rng = np.random.default_rng(seed)
        scale_in = 1.0 / np.sqrt(cfg.d_model)
        scale_out = 1.0 / np.sqrt(cfg.n_heads * cfg.head_dim)

        self.W_q = (rng.standard_normal((cfg.d_model, cfg.n_heads * cfg.head_dim)) * scale_in).astype(dtype)
        self.W_k = (rng.standard_normal((cfg.d_model, cfg.n_kv_heads * cfg.head_dim)) * scale_in).astype(dtype)
        self.W_v = (rng.standard_normal((cfg.d_model, cfg.n_kv_heads * cfg.head_dim)) * scale_in).astype(dtype)
        self.W_o = (rng.standard_normal((cfg.n_heads * cfg.head_dim, cfg.d_model)) * scale_out).astype(dtype)

    def project_kv(self, h: np.ndarray, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project hidden states (L, d_model) -> K, V of shape (L, n_kv_heads, head_dim)."""
        L = h.shape[0]
        cfg = self.cfg
        cos_c, sin_c = build_rope_cache(int(np.max(positions)) + 1, cfg.head_dim, cfg.rope_base, self.dtype)
        k = (h @ self.W_k).reshape(L, cfg.n_kv_heads, cfg.head_dim)
        v = (h @ self.W_v).reshape(L, cfg.n_kv_heads, cfg.head_dim)
        k = apply_rope(k, positions, cos_c, sin_c)
        return k, v

    def project_q(self, h_q: np.ndarray, pos_q: int) -> np.ndarray:
        """Project single decode token hidden state (d_model,) -> Q of shape (n_heads, head_dim)."""
        cfg = self.cfg
        cos_c, sin_c = build_rope_cache(pos_q + 1, cfg.head_dim, cfg.rope_base, self.dtype)
        q = (h_q @ self.W_q).reshape(1, cfg.n_heads, cfg.head_dim)
        q = apply_rope(q, np.array([pos_q], dtype=np.int64), cos_c, sin_c)
        return q[0]

    def decode_step(
        self,
        q: np.ndarray,
        k_cache: np.ndarray,
        v_cache: np.ndarray,
        window_size: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Single-token decode attention over cached KV.

        Args:
            q: (n_heads, head_dim)
            k_cache: (L, n_kv_heads, head_dim)
            v_cache: (L, n_kv_heads, head_dim)
            window_size: if set, restrict attention to the last `window_size` tokens (SWA).

        Returns:
            output: (d_model,)
            attn_weights: (n_heads, L_active)
        """
        cfg = self.cfg
        L = k_cache.shape[0]
        if window_size is not None and window_size < L:
            k_act = k_cache[L - window_size :]
            v_act = v_cache[L - window_size :]
        else:
            k_act = k_cache
            v_act = v_cache

        g = cfg.group_size
        # Reshape q -> (n_kv_heads, g, head_dim)
        q_g = q.reshape(cfg.n_kv_heads, g, cfg.head_dim)
        # k_act: (L_act, n_kv_heads, head_dim) -> scores: (n_kv_heads, g, L_act)
        scale = 1.0 / np.sqrt(cfg.head_dim)
        logits = np.einsum("kgh,lkh->kgl", q_g, k_act) * scale
        weights = stable_softmax(logits, axis=-1)
        # out_heads: (n_kv_heads, g, head_dim)
        out_heads = np.einsum("kgl,lkh->kgh", weights, v_act)
        out_flat = out_heads.reshape(cfg.n_heads * cfg.head_dim)
        out = out_flat @ self.W_o
        return out, weights.reshape(cfg.n_heads, -1)


def swa_decode_step(
    q: np.ndarray,
    k_cache: np.ndarray,
    v_cache: np.ndarray,
    window_size: int,
    W_o: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Standalone Sliding-Window Attention decode helper for raw Q/K/V arrays.

    Args:
        q: (n_heads, head_dim)
        k_cache: (L, n_kv_heads, head_dim)
        v_cache: (L, n_kv_heads, head_dim)
        window_size: active local window length W
        W_o: optional (n_heads * head_dim, d_model) output projection

    Returns:
        out: (n_heads, head_dim) if W_o is None else (d_model,)
        full_weights: (n_heads, L) zero-padded outside the active window
    """
    n_heads, head_dim = q.shape
    L, n_kv_heads, _ = k_cache.shape
    g = n_heads // n_kv_heads
    start = max(0, L - window_size)

    k_act = k_cache[start:]
    v_act = v_cache[start:]
    q_g = q.reshape(n_kv_heads, g, head_dim)
    logits = np.einsum("kgh,lkh->kgl", q_g, k_act) / np.sqrt(head_dim)
    w_act = stable_softmax(logits, axis=-1)
    out_heads = np.einsum("kgl,lkh->kgh", w_act, v_act).reshape(n_heads, head_dim)

    full_weights = np.zeros((n_heads, L), dtype=q.dtype)
    full_weights[:, start:] = w_act.reshape(n_heads, L - start)
    if W_o is not None:
        return out_heads.reshape(-1) @ W_o, full_weights
    return out_heads, full_weights
