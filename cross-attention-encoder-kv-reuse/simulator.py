"""Simulator for `cross-attention-encoder-kv-reuse`.

Models encoder-output cross-attention KV precomputation & spatial-tile reuse
for high-res VLM / Whisper / Flamingo multi-turn decoding:
- Novel Algorithm 1: `Precomp-Static-CrossKV-Cache` (precomputes K_enc, V_enc once across all decode steps & turns)
- Novel Algorithm 2: `SpatialTile-SRAM-BatchQ-Reuse` (tiles (K_enc, V_enc) into SMEM and amortizes HBM reads across B_q batched/multi-turn queries with exact online softmax)
- Dead End D1: `Recompute-CrossKV-PerStep` (reprojects H_enc @ W_K, H_enc @ W_V on every decode step)
- Dead End D2: `Unbatched-SingleQ-StreamKV` (streams full cross-KV from HBM separately per query in a batch/beam)
- Dead End D3: `Lossy-Spatial-2x2-Pool-KV` (2x2 average-pools encoder KV to save HBM, destroying fine spatial accuracy)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class CrossAttnConfig:
    name: str
    enc_grid_h: int
    enc_grid_w: int
    d_model: int
    num_kv_heads: int
    num_q_heads: int
    head_dim: int
    decode_steps_per_turn: int
    num_turns: int
    query_batch: int  # beam / multi-turn / speculative query block size B_q
    tile_tokens: int = 128
    bytes_per_elem: int = 2  # BF16
    hbm_bw_tbps: float = 3.35  # H100 SXM5
    peak_tflops: float = 989.0  # H100 BF16 Tensor Core

    @property
    def n_enc(self) -> int:
        return self.enc_grid_h * self.enc_grid_w


@dataclass(frozen=True)
class CrossAttnMetrics:
    pathway: str
    proj_count: int
    total_proj_flops: float
    hbm_bytes_per_q_block: int
    total_decode_ms: float
    cross_kv_bytes: int


def _softmax(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def reference_recompute_cross_attn_fp64(
    h_enc: np.ndarray,
    w_k: np.ndarray,
    w_v: np.ndarray,
    q_blocks: np.ndarray,
) -> Tuple[np.ndarray, int]:
    """Dead End D1 / Golden Reference: Recomputes K_enc, V_enc on every decode step."""
    # q_blocks: (T_total, B_q, D_head)
    T_total, B_q, D = q_blocks.shape
    scale = 1.0 / math.sqrt(D)
    outs = np.zeros_like(q_blocks)
    proj_count = 0
    for t in range(T_total):
        k_enc = h_enc @ w_k
        v_enc = h_enc @ w_v
        proj_count += 1
        scores = (q_blocks[t] @ k_enc.T) * scale  # (B_q, N_enc)
        outs[t] = _softmax(scores) @ v_enc
    return outs, proj_count


def precomp_static_crosskv_fp64(
    h_enc: np.ndarray,
    w_k: np.ndarray,
    w_v: np.ndarray,
    q_blocks: np.ndarray,
) -> Tuple[np.ndarray, int]:
    """Novel Algorithm 1: Precompute K_enc, V_enc exactly once and reuse across all steps & turns."""
    T_total, B_q, D = q_blocks.shape
    scale = 1.0 / math.sqrt(D)
    k_enc = h_enc @ w_k
    v_enc = h_enc @ w_v
    proj_count = 1
    outs = np.zeros_like(q_blocks)
    for t in range(T_total):
        scores = (q_blocks[t] @ k_enc.T) * scale
        outs[t] = _softmax(scores) @ v_enc
    return outs, proj_count


def spatial_tile_sram_batchq_reuse_fp64(
    h_enc: np.ndarray,
    w_k: np.ndarray,
    w_v: np.ndarray,
    q_blocks: np.ndarray,
    tile_tokens: int = 16,
) -> Tuple[np.ndarray, int, int]:
    """Novel Algorithm 2: Precompute once + spatial-tile SRAM online-softmax reuse across B_q queries."""
    T_total, B_q, D = q_blocks.shape
    N_enc = h_enc.shape[0]
    scale = 1.0 / math.sqrt(D)
    k_enc = h_enc @ w_k
    v_enc = h_enc @ w_v
    proj_count = 1
    kv_hbm_passes_per_step = 1  # All B_q queries share a single HBM pass over spatial tiles
    outs = np.zeros_like(q_blocks)

    for t in range(T_total):
        q = q_blocks[t]  # (B_q, D)
        m_acc = np.full((B_q, 1), -np.inf, dtype=np.float64)
        l_acc = np.zeros((B_q, 1), dtype=np.float64)
        o_acc = np.zeros((B_q, D), dtype=np.float64)

        for start in range(0, N_enc, tile_tokens):
            end = min(start + tile_tokens, N_enc)
            k_tile = k_enc[start:end]  # loaded once into SRAM for all B_q queries
            v_tile = v_enc[start:end]
            s_tile = (q @ k_tile.T) * scale  # (B_q, tile)
            m_tile = np.max(s_tile, axis=-1, keepdims=True)
            m_new = np.maximum(m_acc, m_tile)
            alpha = np.exp(m_acc - m_new)
            p_tile = np.exp(s_tile - m_new)
            l_new = alpha * l_acc + np.sum(p_tile, axis=-1, keepdims=True)
            o_acc = alpha * o_acc + p_tile @ v_tile
            m_acc = m_new
            l_acc = l_new

        outs[t] = o_acc / l_acc

    return outs, proj_count, kv_hbm_passes_per_step


def dead_end_lossy_2x2_pool_kv_fp64(
    h_enc: np.ndarray,
    w_k: np.ndarray,
    w_v: np.ndarray,
    q_blocks: np.ndarray,
    grid_h: int,
    grid_w: int,
) -> np.ndarray:
    """Dead End D3: 2x2 spatial average pooling on K_enc and V_enc before cross-attention."""
    T_total, B_q, D = q_blocks.shape
    scale = 1.0 / math.sqrt(D)
    k_enc = (h_enc @ w_k).reshape(grid_h, grid_w, D)
    v_enc = (h_enc @ w_v).reshape(grid_h, grid_w, D)
    k_pool = k_enc.reshape(grid_h // 2, 2, grid_w // 2, 2, D).mean(axis=(1, 3)).reshape(-1, D)
    v_pool = v_enc.reshape(grid_h // 2, 2, grid_w // 2, 2, D).mean(axis=(1, 3)).reshape(-1, D)
    outs = np.zeros_like(q_blocks)
    for t in range(T_total):
        scores = (q_blocks[t] @ k_pool.T) * scale
        outs[t] = _softmax(scores) @ v_pool
    return outs


def verify_numerical_parity(seed: int = 42) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    grid_h, grid_w, d_model, d_head = 8, 8, 32, 32
    N_enc = grid_h * grid_w
    T_total, B_q = 12, 8

    h_enc = rng.standard_normal((N_enc, d_model))
    # Inject a high-frequency fine-grained OCR patch needle (single patch differs sharply from neighbors)
    h_enc[19] += 5.0
    w_k = rng.standard_normal((d_model, d_head)) / math.sqrt(d_model)
    w_v = rng.standard_normal((d_model, d_head)) / math.sqrt(d_model)
    q_blocks = rng.standard_normal((T_total, B_q, d_head))
    # Query strongly attends to the fine-grained patch 19
    q_blocks[:, 0, :] = (h_enc[19] @ w_k) * 2.5

    ref, ref_projs = reference_recompute_cross_attn_fp64(h_enc, w_k, w_v, q_blocks)
    out_a1, a1_projs = precomp_static_crosskv_fp64(h_enc, w_k, w_v, q_blocks)
    out_a2, a2_projs, a2_passes = spatial_tile_sram_batchq_reuse_fp64(h_enc, w_k, w_v, q_blocks, tile_tokens=16)
    out_d3 = dead_end_lossy_2x2_pool_kv_fp64(h_enc, w_k, w_v, q_blocks, grid_h, grid_w)

    return {
        "a1_max_err": float(np.max(np.abs(out_a1 - ref))),
        "a2_max_err": float(np.max(np.abs(out_a2 - ref))),
        "d3_max_err": float(np.max(np.abs(out_d3 - ref))),
        "ref_projs": ref_projs,
        "a1_projs": a1_projs,
        "a2_projs": a2_projs,
        "a2_passes": a2_passes,
    }


def evaluate_config(cfg: CrossAttnConfig) -> Dict[str, CrossAttnMetrics]:
    """Deterministic roofline latency & traffic model for cross-attention multi-turn decoding."""
    total_steps = cfg.decode_steps_per_turn * cfg.num_turns
    kv_dim = cfg.num_kv_heads * cfg.head_dim
    cross_kv_bytes = 2 * cfg.n_enc * kv_dim * cfg.bytes_per_elem
    h_enc_bytes = cfg.n_enc * cfg.d_model * cfg.bytes_per_elem
    w_kv_bytes = 2 * cfg.d_model * kv_dim * cfg.bytes_per_elem
    proj_flops_once = 2.0 * 2.0 * cfg.n_enc * cfg.d_model * kv_dim  # K and V projections
    attn_flops_block = 4.0 * cfg.query_batch * cfg.num_q_heads * cfg.n_enc * cfg.head_dim

    bw_b_per_s = cfg.hbm_bw_tbps * 1e12
    peak_flops_s = cfg.peak_tflops * 1e12
    launch_s = 5e-6

    proj_time_once_s = max(proj_flops_once / peak_flops_s, (h_enc_bytes + w_kv_bytes + cross_kv_bytes) / bw_b_per_s) + launch_s

    # Novel Alg 2: SpatialTile-SRAM-BatchQ-Reuse (1 proj total; 1 cross-KV HBM read per Q-block)
    a2_hbm_step = cross_kv_bytes + 2 * cfg.query_batch * cfg.num_q_heads * cfg.head_dim * cfg.bytes_per_elem
    a2_step_s = max(attn_flops_block / peak_flops_s, a2_hbm_step / bw_b_per_s) + launch_s
    a2_total_ms = (proj_time_once_s + total_steps * a2_step_s) * 1e3

    # Novel Alg 1: Precomp-Static-CrossKV-Cache (1 proj total; standard tiled cross-KV without cross-Q SRAM sharing -> B_q/2 effective passes)
    eff_passes_a1 = max(2, cfg.query_batch // 2)
    a1_hbm_step = eff_passes_a1 * cross_kv_bytes
    a1_step_s = max(attn_flops_block / peak_flops_s, a1_hbm_step / bw_b_per_s) + launch_s
    a1_total_ms = (proj_time_once_s + total_steps * a1_step_s) * 1e3

    # Dead End D1: Recompute-CrossKV-PerStep (projects K_enc, V_enc every step + unbatched read)
    d1_hbm_step = h_enc_bytes + w_kv_bytes + 2 * cross_kv_bytes
    d1_step_s = proj_time_once_s + max(attn_flops_block / peak_flops_s, cross_kv_bytes / bw_b_per_s) + launch_s
    d1_total_ms = (total_steps * d1_step_s) * 1e3

    # Dead End D2: Unbatched-SingleQ-StreamKV (1 proj total, but B_q separate HBM passes over cross-KV)
    d2_hbm_step = cfg.query_batch * cross_kv_bytes
    d2_step_s = max(attn_flops_block / peak_flops_s, d2_hbm_step / bw_b_per_s) + cfg.query_batch * launch_s
    d2_total_ms = (proj_time_once_s + total_steps * d2_step_s) * 1e3

    return {
        "alg1": CrossAttnMetrics("Precomp-Static-CrossKV-Cache", 1, proj_flops_once, a1_hbm_step, a1_total_ms, cross_kv_bytes),
        "alg2": CrossAttnMetrics("SpatialTile-SRAM-BatchQ-Reuse", 1, proj_flops_once, a2_hbm_step, a2_total_ms, cross_kv_bytes),
        "d1": CrossAttnMetrics("Recompute-CrossKV-PerStep", total_steps, total_steps * proj_flops_once, d1_hbm_step, d1_total_ms, cross_kv_bytes),
        "d2": CrossAttnMetrics("Unbatched-SingleQ-StreamKV", 1, proj_flops_once, d2_hbm_step, d2_total_ms, cross_kv_bytes),
    }


def run_all_benchmarks() -> List[Dict[str, object]]:
    configs = [
        CrossAttnConfig("WhisperLarge-Audio", enc_grid_h=30, enc_grid_w=50, d_model=1280, num_kv_heads=20, num_q_heads=20, head_dim=64, decode_steps_per_turn=128, num_turns=2, query_batch=8),
        CrossAttnConfig("Flamingo-HighRes4K", enc_grid_h=64, enc_grid_w=64, d_model=4096, num_kv_heads=8, num_q_heads=32, head_dim=128, decode_steps_per_turn=128, num_turns=4, query_batch=8),
        CrossAttnConfig("VLM-UltraRes16K", enc_grid_h=128, enc_grid_w=128, d_model=4096, num_kv_heads=8, num_q_heads=64, head_dim=128, decode_steps_per_turn=64, num_turns=4, query_batch=16),
    ]
    return [{"config": cfg, **evaluate_config(cfg)} for cfg in configs]
