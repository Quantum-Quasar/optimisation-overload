"""Native Sparse Attention (NSA, DeepSeek / Yuan et al., 2025).

Implements the 3-branch hardware-aligned sparse attention architecture:
  1. Coarse token-block compression (`cmp`, block length l, stride d).
  2. Hardware-aligned blockwise top-n selection (`slc`, block size l', top-n)
     with GQA-group-shared block selection for Tensor Core MMA efficiency.
  3. Local sliding window (`win`, window length w).
  4. Gated combination: o = g_cmp * o_cmp + g_slc * o_slc + g_win * o_win.

Also includes the ungrouped per-head selection ablation demonstrating HBM
bandwidth amplification when GQA query heads select independent blocks.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .rope import stable_softmax


@dataclass(frozen=True)
class NSAConfig:
    n_heads: int = 16
    n_kv_heads: int = 2
    head_dim: int = 32
    l_cmp: int = 32       # Compression block length l
    stride_d: int = 16    # Compression stride d
    l_slc: int = 64       # Selection block length l' (Tensor Core tile-aligned)
    top_n: int = 16       # Number of selected blocks n
    window_w: int = 512   # Local sliding window w
    include_sink_block: int = 1  # Always retain block 0 (attention sink)

    @property
    def group_size(self) -> int:
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        return self.n_heads // self.n_kv_heads


def compress_kv_blocks(
    k_cache: np.ndarray,
    v_cache: np.ndarray,
    l_cmp: int,
    stride_d: int,
    mode: str = "salient_pool",
) -> tuple[np.ndarray, np.ndarray]:
    """Compress KV cache (L, n_kv, d) into block summaries (N_cmp, n_kv, d).

    Args:
        mode:
          - "mean": uniform block average (baseline pooling).
          - "salient_pool": norm-weighted soft-pooling proxy for a learned MLP
            compressor phi(K_block) that preserves high-SNR salient tokens
            within a block without washing out single-token needles.
    """
    L = k_cache.shape[0]
    if L < l_cmp:
        return k_cache.mean(axis=0, keepdims=True), v_cache.mean(axis=0, keepdims=True)

    starts = np.arange(0, L - l_cmp + 1, stride_d, dtype=np.int64)
    n_cmp = len(starts)
    # Build strided block view: (n_cmp, l_cmp, n_kv, d)
    idx = starts[:, None] + np.arange(l_cmp, dtype=np.int64)[None, :]
    k_blocks = k_cache[idx]  # (n_cmp, l_cmp, n_kv, d)
    v_blocks = v_cache[idx]

    if mode == "mean":
        return k_blocks.mean(axis=1), v_blocks.mean(axis=1)
    if mode == "salient_pool":
        # Energy-weighted pooling (softmax over L2 norm^2) models a trained
        # block MLP compressor that retains high-energy/salient keys in a block.
        norms = np.linalg.norm(k_blocks, axis=-1)  # (n_cmp, l_cmp, n_kv)
        w = stable_softmax(norms * 2.0, axis=1)    # (n_cmp, l_cmp, n_kv)
        k_cmp = np.einsum("blh,blhd->bhd", w, k_blocks)
        v_cmp = np.einsum("blh,blhd->bhd", w, v_blocks)
        return k_cmp, v_cmp
    raise ValueError(f"Unknown compression mode: {mode}")


def map_cmp_scores_to_slc_blocks(
    p_cmp: np.ndarray,
    seq_len: int,
    l_cmp: int,
    stride_d: int,
    l_slc: int,
) -> np.ndarray:
    """Map compressed-block attention probabilities (n_heads, N_cmp) onto
    selection blocks of size l_slc -> (n_heads, N_slc).

    Each selection block j' spans tokens [j'*l_slc, (j'+1)*l_slc).
    We sum p_cmp over all compressed blocks whose span overlaps block j'.
    """
    n_heads, n_cmp = p_cmp.shape
    n_slc = (seq_len + l_slc - 1) // l_slc
    p_slc = np.zeros((n_heads, n_slc), dtype=p_cmp.dtype)

    if seq_len < l_cmp:
        p_slc[:, 0] = p_cmp[:, 0]
        return p_slc

    starts = np.arange(0, seq_len - l_cmp + 1, stride_d, dtype=np.int64)
    ends = starts + l_cmp  # exclusive
    for j_slc in range(n_slc):
        b_start = j_slc * l_slc
        b_end = min((j_slc + 1) * l_slc, seq_len)
        overlap = (starts < b_end) & (ends > b_start)
        if np.any(overlap):
            p_slc[:, j_slc] = np.sum(p_cmp[:, overlap], axis=-1)
    return p_slc


def nsa_decode_step(
    q: np.ndarray,
    k_cache: np.ndarray,
    v_cache: np.ndarray,
    cfg: NSAConfig,
    gates: tuple[float, float, float] = (0.2, 0.5, 0.3),
    group_shared: bool = True,
    cmp_mode: str = "salient_pool",
    k_cmp_cache: np.ndarray | None = None,
    v_cmp_cache: np.ndarray | None = None,
) -> dict[str, np.ndarray | float | int]:
    """Execute 3-branch Native Sparse Attention for a single decode step.

    Args:
        q: (n_heads, head_dim)
        k_cache: (L, n_kv_heads, head_dim)
        v_cache: (L, n_kv_heads, head_dim)
        cfg: NSAConfig
        gates: (g_cmp, g_slc, g_win) branch combination weights
        group_shared: if True (hardware-aligned NSA), aggregate block scores
            across all G query heads in each GQA group so all G heads share
            identical top-n blocks. If False (ablated dead end), each query
            head selects its own top-n blocks independently.

    Returns:
        dict with:
          - output: (n_heads, head_dim)
          - o_cmp, o_slc, o_win: individual branch outputs (n_heads, head_dim)
          - selected_blocks: (n_kv_heads, top_n) if group_shared else (n_heads, top_n)
          - unique_blocks_per_kv_group: mean unique blocks loaded per KV head
          - slc_attn_weights_full: (n_heads, L) sparse attention weights of slc branch
          - active_kv_tokens_loaded: effective KV tokens loaded per KV head
    """
    L, n_kv_heads, head_dim = k_cache.shape
    n_heads = q.shape[0]
    g = n_heads // n_kv_heads
    scale = 1.0 / np.sqrt(head_dim)

    # --- Branch 1: Coarse Compression (cmp) ---
    if k_cmp_cache is None or v_cmp_cache is None:
        k_cmp, v_cmp = compress_kv_blocks(k_cache, v_cache, cfg.l_cmp, cfg.stride_d, mode=cmp_mode)
    else:
        k_cmp, v_cmp = k_cmp_cache, v_cmp_cache
    n_cmp = k_cmp.shape[0]

    q_g = q.reshape(n_kv_heads, g, head_dim)
    logits_cmp = np.einsum("kgh,bkh->kgb", q_g, k_cmp) * scale
    p_cmp_g = stable_softmax(logits_cmp, axis=-1)  # (n_kv, g, n_cmp)
    o_cmp = np.einsum("kgb,bkh->kgh", p_cmp_g, v_cmp).reshape(n_heads, head_dim)

    # --- Branch 2: Blockwise Top-n Selection (slc) ---
    p_cmp_flat = p_cmp_g.reshape(n_heads, n_cmp)
    p_slc_per_head = map_cmp_scores_to_slc_blocks(
        p_cmp_flat, L, cfg.l_cmp, cfg.stride_d, cfg.l_slc
    )  # (n_heads, n_slc)
    n_slc = p_slc_per_head.shape[1]
    k_sel = min(cfg.top_n, n_slc)

    o_slc = np.zeros((n_heads, head_dim), dtype=q.dtype)
    slc_weights_full = np.zeros((n_heads, L), dtype=q.dtype)

    if group_shared:
        # Sum importance scores across all G query heads in each GQA group
        p_slc_group = p_slc_per_head.reshape(n_kv_heads, g, n_slc).sum(axis=1)  # (n_kv, n_slc)
        if cfg.include_sink_block > 0 and n_slc > 0:
            p_slc_group[:, : cfg.include_sink_block] = np.inf
        selected_blocks = np.argsort(-p_slc_group, axis=-1)[:, :k_sel]  # (n_kv, k_sel)
        selected_blocks = np.sort(selected_blocks, axis=-1)

        for kv_idx in range(n_kv_heads):
            blocks = selected_blocks[kv_idx]
            tok_indices = np.concatenate(
                [np.arange(b * cfg.l_slc, min((b + 1) * cfg.l_slc, L), dtype=np.int64) for b in blocks]
            )
            k_sel_kv = k_cache[tok_indices, kv_idx, :]  # (M, d)
            v_sel_kv = v_cache[tok_indices, kv_idx, :]  # (M, d)
            q_grp = q_g[kv_idx]  # (g, d)
            logits_s = (q_grp @ k_sel_kv.T) * scale  # (g, M)
            w_s = stable_softmax(logits_s, axis=-1)
            o_s = w_s @ v_sel_kv  # (g, d)
            h_start = kv_idx * g
            o_slc[h_start : h_start + g] = o_s
            slc_weights_full[h_start : h_start + g, tok_indices] = w_s
        unique_blocks_per_kv = float(k_sel)
    else:
        # Dead-end ablation: each query head independently selects top-n blocks
        p_slc_h = p_slc_per_head.copy()
        if cfg.include_sink_block > 0 and n_slc > 0:
            p_slc_h[:, : cfg.include_sink_block] = np.inf
        selected_blocks = np.argsort(-p_slc_h, axis=-1)[:, :k_sel]  # (n_heads, k_sel)
        selected_blocks = np.sort(selected_blocks, axis=-1)

        union_counts = []
        for kv_idx in range(n_kv_heads):
            group_union = set()
            for local_h in range(g):
                h_idx = kv_idx * g + local_h
                blocks = selected_blocks[h_idx]
                group_union.update(int(b) for b in blocks)
                tok_indices = np.concatenate(
                    [np.arange(b * cfg.l_slc, min((b + 1) * cfg.l_slc, L), dtype=np.int64) for b in blocks]
                )
                k_sel_kv = k_cache[tok_indices, kv_idx, :]
                v_sel_kv = v_cache[tok_indices, kv_idx, :]
                logits_s = (q[h_idx] @ k_sel_kv.T) * scale
                w_s = stable_softmax(logits_s, axis=-1)
                o_slc[h_idx] = w_s @ v_sel_kv
                slc_weights_full[h_idx, tok_indices] = w_s
            union_counts.append(len(group_union))
        unique_blocks_per_kv = float(np.mean(union_counts))

    # --- Branch 3: Local Sliding Window (win) ---
    w_start = max(0, L - cfg.window_w)
    k_win = k_cache[w_start:]
    v_win = v_cache[w_start:]
    logits_win = np.einsum("kgh,lkh->kgl", q_g, k_win) * scale
    w_win = stable_softmax(logits_win, axis=-1)
    o_win = np.einsum("kgl,lkh->kgh", w_win, v_win).reshape(n_heads, head_dim)

    # --- Gated Combination ---
    g_cmp, g_slc, g_win = gates
    output = g_cmp * o_cmp + g_slc * o_slc + g_win * o_win

    active_kv_tokens = n_cmp + int(round(unique_blocks_per_kv * cfg.l_slc)) + (L - w_start)
    return {
        "output": output,
        "o_cmp": o_cmp,
        "o_slc": o_slc,
        "o_win": o_win,
        "selected_blocks": selected_blocks,
        "unique_blocks_per_kv_group": unique_blocks_per_kv,
        "slc_attn_weights_full": slc_weights_full,
        "active_kv_tokens_loaded": active_kv_tokens,
    }


def measure_ungrouped_hbm_penalty(
    n_slc_blocks: int = 512,
    group_size: int = 8,
    top_n: int = 16,
    head_correlations: tuple[float, ...] = (0.0, 0.3, 0.7, 0.95),
    trials: int = 20,
    seed: int = 101,
) -> list[dict[str, float]]:
    """Quantify HBM block-load amplification of per-head ungrouped selection vs GQA group-shared.

    When G query heads in a GQA group select top-n blocks independently, the
    hardware must load the UNION of all G heads' selected blocks from HBM (or
    re-issue separate per-head memory loads), expanding HBM traffic up to Gx.
    """
    rng = np.random.default_rng(seed)
    results = []
    for rho in head_correlations:
        expansions = []
        for _ in range(trials):
            shared = rng.standard_normal((1, n_slc_blocks))
            indep = rng.standard_normal((group_size, n_slc_blocks))
            scores = np.sqrt(rho) * shared + np.sqrt(1.0 - rho) * indep
            top_per_head = np.argsort(-scores, axis=-1)[:, :top_n]
            union_size = len(np.unique(top_per_head))
            expansions.append(union_size / float(top_n))
        mean_exp = float(np.mean(expansions))
        results.append(
            {
                "head_correlation_rho": rho,
                "group_size": float(group_size),
                "top_n": float(top_n),
                "mean_union_blocks": mean_exp * top_n,
                "hbm_load_amplification": mean_exp,
                "effective_ai_drop_factor": mean_exp,
            }
        )
    return results
