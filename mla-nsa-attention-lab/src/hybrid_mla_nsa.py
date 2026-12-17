"""Hybrid MLA + NSA Composition for 128K–1M Context Decode.

Combines:
  - MLA low-rank latent KV storage: (c_t^{KV} in R^{d_c}, k_t^R in R^{d_rope})
    with exact matrix absorption (W_Q @ W_UK^T and W_UV @ W_O).
  - NSA 3-branch hardware-aligned sparse decode directly in latent space:
      1. Coarse block-compressed latents (c_cmp, k_r_cmp) at stride d=16.
      2. Hardware-aligned top-n block selection (l'=64) across M head-groups
         (e.g., M=1 global 64-head group or M=4 Tensor-Core-aligned 16-head groups).
      3. Local sliding window (w=512) of recent raw latents.
  - Single post-gate value-output projection W_UV @ W_O.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .mla import MLAAttention, MLAConfig
from .nsa import map_cmp_scores_to_slc_blocks
from .rope import apply_rope, build_rope_cache, stable_softmax


@dataclass(frozen=True)
class HybridMLANSAConfig:
    mla: MLAConfig = MLAConfig()
    l_cmp: int = 32
    stride_d: int = 16
    l_slc: int = 64
    top_n: int = 16
    window_w: int = 512
    n_sel_groups: int = 1       # 1 = all heads share top-n; 4 = 4 sub-groups of n_heads/4
    include_sink_block: int = 1


def compress_latent_blocks(
    c_kv_cache: np.ndarray,
    k_r_cache: np.ndarray,
    l_cmp: int,
    stride_d: int,
    mode: str = "salient_pool",
) -> tuple[np.ndarray, np.ndarray]:
    """Compress raw MLA latent caches (L, d_c), (L, d_rope) into coarse blocks."""
    L = c_kv_cache.shape[0]
    if L < l_cmp:
        return c_kv_cache.mean(axis=0, keepdims=True), k_r_cache.mean(axis=0, keepdims=True)

    starts = np.arange(0, L - l_cmp + 1, stride_d, dtype=np.int64)
    idx = starts[:, None] + np.arange(l_cmp, dtype=np.int64)[None, :]
    c_blocks = c_kv_cache[idx]  # (n_cmp, l_cmp, d_c)
    kr_blocks = k_r_cache[idx]  # (n_cmp, l_cmp, d_rope)

    if mode == "mean":
        return c_blocks.mean(axis=1), kr_blocks.mean(axis=1)
    if mode == "salient_pool":
        norms = np.linalg.norm(c_blocks, axis=-1)  # (n_cmp, l_cmp)
        w = stable_softmax(norms * 2.0, axis=1)    # (n_cmp, l_cmp)
        c_cmp = np.einsum("bl,bld->bd", w, c_blocks)
        kr_cmp = np.einsum("bl,blr->br", w, kr_blocks)
        return c_cmp, kr_cmp
    raise ValueError(f"Unknown compression mode: {mode}")


class HybridMLANSAAttention:
    """Hybrid MLA + NSA layer executing absorbed attention over 3 sparse branches."""

    def __init__(self, cfg: HybridMLANSAConfig, mla_module: MLAAttention | None = None, seed: int = 7):
        self.cfg = cfg
        self.mla = mla_module if mla_module is not None else MLAAttention(cfg.mla, seed=seed)
        if cfg.mla.n_heads % cfg.n_sel_groups != 0:
            raise ValueError("n_heads must be divisible by n_sel_groups")

    def decode_step(
        self,
        h_q: np.ndarray,
        pos_q: int,
        c_kv_cache: np.ndarray,
        k_r_cache: np.ndarray,
        gates: tuple[float, float, float] = (0.2, 0.5, 0.3),
        cmp_mode: str = "salient_pool",
        c_cmp_cache: np.ndarray | None = None,
        kr_cmp_cache: np.ndarray | None = None,
    ) -> dict[str, np.ndarray | float | int]:
        """Single-token Hybrid MLA+NSA decode in compressed latent space."""
        cfg = self.cfg
        mcfg = cfg.mla
        L = c_kv_cache.shape[0]
        n_heads = mcfg.n_heads
        n_grp = cfg.n_sel_groups
        g_size = n_heads // n_grp

        cos_c, sin_c = build_rope_cache(pos_q + 1, mcfg.d_rope, mcfg.rope_base, self.mla.dtype)
        c_q = h_q @ self.mla.W_dq
        q_abs = np.einsum("q,qhk->hk", c_q, self.mla.W_q_abs)  # (n_heads, d_c)
        q_rope = np.einsum("q,qhr->hr", c_q, self.mla.W_qr)    # (n_heads, d_rope)
        q_rope = apply_rope(q_rope[None, :, :], np.array([pos_q], dtype=np.int64), cos_c, sin_c)[0]
        scale = 1.0 / np.sqrt(mcfg.d_qk)

        # --- Branch 1: Coarse Compression in Latent Space ---
        if c_cmp_cache is None or kr_cmp_cache is None:
            c_cmp, kr_cmp = compress_latent_blocks(
                c_kv_cache, k_r_cache, cfg.l_cmp, cfg.stride_d, mode=cmp_mode
            )
        else:
            c_cmp, kr_cmp = c_cmp_cache, kr_cmp_cache
        n_cmp = c_cmp.shape[0]

        logits_cmp = (np.einsum("hk,bk->hb", q_abs, c_cmp) + np.einsum("hr,br->hb", q_rope, kr_cmp)) * scale
        p_cmp = stable_softmax(logits_cmp, axis=-1)  # (n_heads, n_cmp)
        u_cmp = np.einsum("hb,bk->hk", p_cmp, c_cmp)  # (n_heads, d_c)

        # --- Branch 2: Group-Shared Top-n Latent Block Selection ---
        p_slc_per_head = map_cmp_scores_to_slc_blocks(
            p_cmp, L, cfg.l_cmp, cfg.stride_d, cfg.l_slc
        )
        n_slc = p_slc_per_head.shape[1]
        k_sel = min(cfg.top_n, n_slc)

        p_slc_grp = p_slc_per_head.reshape(n_grp, g_size, n_slc).sum(axis=1)  # (n_grp, n_slc)
        if cfg.include_sink_block > 0 and n_slc > 0:
            p_slc_grp[:, : cfg.include_sink_block] = np.inf
        selected_blocks = np.argsort(-p_slc_grp, axis=-1)[:, :k_sel]
        selected_blocks = np.sort(selected_blocks, axis=-1)

        u_slc = np.zeros((n_heads, mcfg.d_c), dtype=self.mla.dtype)
        slc_weights_full = np.zeros((n_heads, L), dtype=self.mla.dtype)
        for grp_idx in range(n_grp):
            blocks = selected_blocks[grp_idx]
            tok_indices = np.concatenate(
                [np.arange(b * cfg.l_slc, min((b + 1) * cfg.l_slc, L), dtype=np.int64) for b in blocks]
            )
            c_sel = c_kv_cache[tok_indices]   # (M, d_c)
            kr_sel = k_r_cache[tok_indices]   # (M, d_rope)
            h_start = grp_idx * g_size
            h_end = h_start + g_size
            logits_s = (
                np.einsum("hk,mk->hm", q_abs[h_start:h_end], c_sel)
                + np.einsum("hr,mr->hm", q_rope[h_start:h_end], kr_sel)
            ) * scale
            w_s = stable_softmax(logits_s, axis=-1)
            u_slc[h_start:h_end] = np.einsum("hm,mk->hk", w_s, c_sel)
            slc_weights_full[h_start:h_end, tok_indices] = w_s

        # --- Branch 3: Local Sliding Window in Latent Space ---
        w_start = max(0, L - cfg.window_w)
        c_win = c_kv_cache[w_start:]
        kr_win = k_r_cache[w_start:]
        logits_win = (
            np.einsum("hk,mk->hm", q_abs, c_win) + np.einsum("hr,mr->hm", q_rope, kr_win)
        ) * scale
        w_win = stable_softmax(logits_win, axis=-1)
        u_win = np.einsum("hm,mk->hk", w_win, c_win)

        # --- Gated Combination in Latent Space + Single Absorbed W_vo Projection ---
        g_cmp, g_slc, g_win = gates
        u_total = g_cmp * u_cmp + g_slc * u_slc + g_win * u_win
        out = np.einsum("hk,hkm->m", u_total, self.mla.W_vo_abs)

        unique_blocks_loaded = len(np.unique(selected_blocks))
        active_latents = n_cmp + unique_blocks_loaded * cfg.l_slc + (L - w_start)
        return {
            "output": out,
            "selected_blocks": selected_blocks,
            "slc_attn_weights_full": slc_weights_full,
            "unique_blocks_loaded": unique_blocks_loaded,
            "active_latent_tokens": active_latents,
        }
