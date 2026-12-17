"""
Loop 2 Comprehensive Verification & Comparative Benchmark Harness for
Fused Sorting-Free Top-p + XGrammar Bitmask Sampling.

Tests & benchmarks all 4 Loop 2 pathways with strict TVD = 0 exactness gates:
- Pathway A: 128-token (and 64-token) warp-uniform bitmask early-out + SRAM compaction
- Pathway B: Multi-CTA Split-V roofline + 4-Pivot vs 8-Bin vs 16-Bin Online Log-Histogram
- Pathway C: Zero-pass fusion of RepPenalty + Temp + top_k + min_p + top_p + XGrammar
- Pathway D: Speculative Grammar-Constrained Verification Fusion (1-Pass W_p Sandwich)
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from fused_topp_mask_triton import estimate_hbm_traffic
from loop2_pathways_triton import project_splitv_latency_us
from verify_and_bench import (
    fp64_reference_topp_mask,
    fused_pipelined_dual_pivot_sample_sim,
    make_bitmask,
    make_llm_logits,
    pack_bitmask,
    unpack_bitmask,
)


# =============================================================================
# PATHWAY A: Sub-Tile (64/128/1024) Bitmask Early-Out + SRAM Compaction
# =============================================================================

@dataclass
class PathwayAResult:
    token_id: int
    rounds_done: int
    used_sram_fastpath: bool
    valid_count: int
    pass1_tiles_read: int
    pass2plus_hbm_tiles_read: int
    num_tiles: int


def pathway_a_subtile_sram_sample(
    logits: np.ndarray,
    bitmask_words: np.ndarray,
    top_p: float,
    rng: np.random.Generator,
    subtile_size: int = 128,
    k_sram: int = 1024,
    temperature: float = 1.0,
) -> PathwayAResult:
    """Exact CPU twin of Pathway A (_fused_subtile_sram_topp_kernel)."""
    V = logits.shape[0]
    num_tiles = (V + subtile_size - 1) // subtile_size
    words_per_tile = subtile_size // 32
    inv_temp = 1.0 / float(temperature)

    tile_max = np.full(num_tiles, -math.inf, dtype=np.float64)
    m_star = -math.inf
    z_sum = 0.0
    argmax_id = -1
    argmax_count = 0
    best_g = -math.inf
    cand_id = -1
    cand_logit = -math.inf
    pass1_tiles_read = 0

    sram_ids_chunks: List[np.ndarray] = []
    sram_z_chunks: List[np.ndarray] = []
    valid_count = 0
    sram_overflow = False

    # Vectorized bitmask check per subtile (fast on CPU, identical semantics to GPU)
    n_words_pad = num_tiles * words_per_tile
    if bitmask_words.shape[0] < n_words_pad:
        mw_pad = np.zeros(n_words_pad, dtype=np.uint32)
        mw_pad[: bitmask_words.shape[0]] = bitmask_words
    else:
        mw_pad = bitmask_words[:n_words_pad]
    active_tiles = np.flatnonzero(np.any(mw_pad.reshape(num_tiles, words_per_tile) != 0, axis=1))

    for t in active_tiles:
        pass1_tiles_read += 1
        s = int(t) * subtile_size
        e = min(V, s + subtile_size)
        local_idx = np.arange(s, e, dtype=np.int64)
        is_valid = ((bitmask_words[local_idx >> 5] >> np.uint32(local_idx & 31)) & np.uint32(1)) != 0
        if not np.any(is_valid):
            continue

        valid_local = local_idx[is_valid]
        z_v = logits[valid_local].astype(np.float64) * inv_temp
        t_max = float(np.max(z_v))
        tile_max[t] = t_max

        new_m = max(m_star, t_max)
        scale_old = math.exp(m_star - new_m) if m_star > -math.inf else 0.0
        z_sum = z_sum * scale_old + float(np.sum(np.exp(z_v - new_m)))

        is_tmax = z_v == t_max
        t_cnt = int(np.sum(is_tmax))
        if t_max > m_star:
            argmax_id = int(valid_local[np.flatnonzero(is_tmax)[0]])
            argmax_count = t_cnt
        elif t_max == m_star:
            argmax_count += t_cnt
        m_star = new_m

        u = rng.uniform(1e-12, 1.0 - 1e-12, size=z_v.size)
        g_score = z_v - np.log(-np.log(u))
        pos = int(np.argmax(g_score))
        if float(g_score[pos]) > best_g:
            best_g = float(g_score[pos])
            cand_id = int(valid_local[pos])
            cand_logit = float(z_v[pos])

        valid_count += int(z_v.size)
        if not sram_overflow:
            if valid_count <= k_sram:
                sram_ids_chunks.append(valid_local)
                sram_z_chunks.append(z_v)
            else:
                sram_overflow = True
                sram_ids_chunks.clear()
                sram_z_chunks.clear()

    if m_star == -math.inf or z_sum <= 0.0:
        return PathwayAResult(-1, 1, not sram_overflow, 0, pass1_tiles_read, 0, num_tiles)

    if top_p >= 1.0 or cand_logit >= m_star:
        return PathwayAResult(cand_id, 1, not sram_overflow, valid_count, pass1_tiles_read, 0, num_tiles)
    if (1.0 / z_sum) >= top_p and argmax_count == 1:
        return PathwayAResult(argmax_id, 1, not sram_overflow, valid_count, pass1_tiles_read, 0, num_tiles)

    # Pass 2+: SRAM Fast-Path (0 HBM reads!) or Pruned HBM Fallback
    theta_p = cand_logit
    theta_h = m_star
    target_mass = top_p * z_sum
    rounds_done = 1
    pass2_hbm_tiles = 0

    if not sram_overflow:
        sram_ids = np.concatenate(sram_ids_chunks)
        sram_z = np.concatenate(sram_z_chunks)
        for _ in range(32):
            rounds_done += 1
            theta_q = 0.5 * (theta_p + theta_h)
            gt_p = sram_z > theta_p
            if not np.any(gt_p):
                return PathwayAResult(cand_id, rounds_done, True, valid_count, pass1_tiles_read, 0, num_tiles)
            z_p = sram_z[gt_p]
            idx_p = sram_ids[gt_p]
            exp_p = np.exp(z_p - m_star)
            s_gt_p = float(np.sum(exp_p))
            if s_gt_p < target_mass:
                return PathwayAResult(cand_id, rounds_done, True, valid_count, pass1_tiles_read, 0, num_tiles)
            u = rng.uniform(1e-12, 1.0 - 1e-12, size=z_p.size)
            gp = z_p - np.log(-np.log(u))
            gt_q = z_p > theta_q
            s_gt_q = float(np.sum(exp_p[gt_q])) if np.any(gt_q) else 0.0
            if s_gt_q >= target_mass:
                pos_q = int(np.argmax(gp[gt_q]))
                cand_id = int(idx_p[gt_q][pos_q])
                theta_p = float(z_p[gt_q][pos_q])
            else:
                pos_p = int(np.argmax(gp))
                cand_id = int(idx_p[pos_p])
                theta_p = float(z_p[pos_p])
                theta_h = theta_q
            if theta_p >= m_star:
                return PathwayAResult(cand_id, rounds_done, True, valid_count, pass1_tiles_read, 0, num_tiles)
        return PathwayAResult(cand_id, rounds_done, True, valid_count, pass1_tiles_read, 0, num_tiles)
    else:
        for _ in range(32):
            rounds_done += 1
            theta_q = 0.5 * (theta_p + theta_h)
            s_gt_p = 0.0
            s_gt_q = 0.0
            best_gp = -math.inf
            next_id_p, next_logit_p = argmax_id, m_star
            best_gq = -math.inf
            next_id_q, next_logit_q = argmax_id, m_star

            surviving = np.flatnonzero(tile_max > theta_p)
            for t in surviving:
                pass2_hbm_tiles += 1
                s = int(t) * subtile_size
                e = min(V, s + subtile_size)
                local_idx = np.arange(s, e, dtype=np.int64)
                is_valid = ((bitmask_words[local_idx >> 5] >> np.uint32(local_idx & 31)) & np.uint32(1)) != 0
                valid_local = local_idx[is_valid]
                z_v = logits[valid_local].astype(np.float64) * inv_temp
                gt_p = z_v > theta_p
                if not np.any(gt_p):
                    continue
                z_p = z_v[gt_p]
                idx_p = valid_local[gt_p]
                exp_p = np.exp(z_p - m_star)
                s_gt_p += float(np.sum(exp_p))
                u = rng.uniform(1e-12, 1.0 - 1e-12, size=z_p.size)
                gp = z_p - np.log(-np.log(u))
                pos_p = int(np.argmax(gp))
                if float(gp[pos_p]) > best_gp:
                    best_gp = float(gp[pos_p])
                    next_id_p, next_logit_p = int(idx_p[pos_p]), float(z_p[pos_p])
                gt_q = z_p > theta_q
                if np.any(gt_q):
                    s_gt_q += float(np.sum(exp_p[gt_q]))
                    gq = gp[gt_q]
                    pos_q = int(np.argmax(gq))
                    if float(gq[pos_q]) > best_gq:
                        best_gq = float(gq[pos_q])
                        next_id_q, next_logit_q = int(idx_p[gt_q][pos_q]), float(z_p[gt_q][pos_q])

            if s_gt_p < target_mass:
                return PathwayAResult(cand_id, rounds_done, False, valid_count, pass1_tiles_read, pass2_hbm_tiles, num_tiles)
            if s_gt_q >= target_mass:
                cand_id, theta_p = next_id_q, next_logit_q
            else:
                cand_id, theta_p, theta_h = next_id_p, next_logit_p, theta_q
            if theta_p >= m_star:
                return PathwayAResult(cand_id, rounds_done, False, valid_count, pass1_tiles_read, pass2_hbm_tiles, num_tiles)
        return PathwayAResult(cand_id, rounds_done, False, valid_count, pass1_tiles_read, pass2_hbm_tiles, num_tiles)


# =============================================================================
# PATHWAY B: 4-Pivot vs 8-Bin / 16-Bin Online Shift-Invariant Log-Histogram
# =============================================================================

@dataclass
class HistSamplerResult:
    token_id: int
    rounds_done: int
    early_1pass: bool
    pass1_tiles_read: int
    pass2plus_tiles_read: int
    num_tiles: int


def pathway_b_online_hist_sample(
    logits: np.ndarray,
    bitmask_words: np.ndarray,
    top_p: float,
    rng: np.random.Generator,
    n_bins: int = 16,
    delta: float = 0.5,
    subtile_size: int = 128,
    temperature: float = 1.0,
) -> HistSamplerResult:
    """
    Exact Shift-Invariant Online Log-Histogram + Per-Bin Gumbel-Max Sampler (TVD = 0).

    Bins b in {0, ..., n_bins - 2} partition (m_hat - (b+1)*delta, m_hat - b*delta],
    with overflow bin n_bins - 1 holding (-inf, m_hat - (n_bins - 1)*delta], where
    m_hat = delta * ceil(m_star / delta).

    Because b* = min{b : sum_{j<=b} H[j] >= p * Z} depends ONLY on deterministic logits,
    c_sub = argmax_{b <= b*} bin_best_g[b] is an exact independent draw from U_hist = U_{b<=b*} B_b.
    If c_sub lands in bins 0..b*-1 (strictly above boundary bin b*), it is PROVABLY in S_p
    and accepted in 1 SINGLE HBM PASS with TVD = 0!
    """
    V = logits.shape[0]
    num_tiles = (V + subtile_size - 1) // subtile_size
    words_per_tile = subtile_size // 32
    inv_temp = 1.0 / float(temperature)

    tile_max = np.full(num_tiles, -math.inf, dtype=np.float64)
    hist_mass = np.zeros(n_bins, dtype=np.float64)
    bin_bg = np.full(n_bins, -math.inf, dtype=np.float64)
    bin_cid = np.full(n_bins, -1, dtype=np.int64)
    bin_clogit = np.full(n_bins, -math.inf, dtype=np.float64)

    m_star = -math.inf
    m_hat = -math.inf
    argmax_id = -1
    argmax_count = 0
    pass1_tiles_read = 0

    n_words_pad = num_tiles * words_per_tile
    mw_pad = np.zeros(n_words_pad, dtype=np.uint32)
    mw_pad[: min(bitmask_words.shape[0], n_words_pad)] = bitmask_words[: min(bitmask_words.shape[0], n_words_pad)]
    active_tiles = np.flatnonzero(np.any(mw_pad.reshape(num_tiles, words_per_tile) != 0, axis=1))

    for t in active_tiles:
        pass1_tiles_read += 1
        s = int(t) * subtile_size
        e = min(V, s + subtile_size)
        local_idx = np.arange(s, e, dtype=np.int64)
        is_valid = ((bitmask_words[local_idx >> 5] >> np.uint32(local_idx & 31)) & np.uint32(1)) != 0
        if not np.any(is_valid):
            continue

        valid_local = local_idx[is_valid]
        z_v = logits[valid_local].astype(np.float64) * inv_temp
        t_max = float(np.max(z_v))
        tile_max[t] = t_max

        is_tmax = z_v == t_max
        t_cnt = int(np.sum(is_tmax))
        if t_max > m_star:
            argmax_id = int(valid_local[np.flatnonzero(is_tmax)[0]])
            argmax_count = t_cnt
        elif t_max == m_star:
            argmax_count += t_cnt
        new_m = max(m_star, t_max)
        new_m_hat = math.ceil(new_m / delta) * delta

        if m_hat == -math.inf:
            m_hat = new_m_hat
        elif new_m_hat > m_hat:
            d = int(round((new_m_hat - m_hat) / delta))
            scale = math.exp(m_hat - new_m_hat)
            new_hist = np.zeros(n_bins, dtype=np.float64)
            new_bg = np.full(n_bins, -math.inf, dtype=np.float64)
            new_cid = np.full(n_bins, -1, dtype=np.int64)
            new_clogit = np.full(n_bins, -math.inf, dtype=np.float64)
            for b in range(n_bins):
                dst = min(n_bins - 1, b + d)
                new_hist[dst] += hist_mass[b] * scale
                if bin_bg[b] > new_bg[dst]:
                    new_bg[dst] = bin_bg[b]
                    new_cid[dst] = bin_cid[b]
                    new_clogit[dst] = bin_clogit[b]
            hist_mass, bin_bg, bin_cid, bin_clogit = new_hist, new_bg, new_cid, new_clogit
            m_hat = new_m_hat
        m_star = new_m

        # Exact upper-closed bin assignment: z in (m_hat - (b+1)*delta, m_hat - b*delta]
        # Formula: b = ceil((m_hat - z) / delta) - 1, clamped to [0, n_bins - 1]
        b_idx = np.clip(np.ceil((m_hat - z_v) / delta).astype(np.int64) - 1, 0, n_bins - 1)
        exp_v = np.exp(z_v - m_hat)
        u = rng.uniform(1e-12, 1.0 - 1e-12, size=z_v.size)
        g_score = z_v - np.log(-np.log(u))

        for b in np.unique(b_idx):
            mb = b_idx == b
            hist_mass[b] += float(np.sum(exp_v[mb]))
            gb = g_score[mb]
            pos = int(np.argmax(gb))
            if float(gb[pos]) > bin_bg[b]:
                bin_bg[b] = float(gb[pos])
                bin_cid[b] = int(valid_local[mb][pos])
                bin_clogit[b] = float(z_v[mb][pos])

    z_hat_sum = float(np.sum(hist_mass))
    if m_star == -math.inf or z_hat_sum <= 0.0:
        return HistSamplerResult(-1, 1, True, pass1_tiles_read, 0, num_tiles)

    # Convert z_hat_sum (anchored at m_hat) to standard Z = sum exp(z - m_star)
    z_sum = z_hat_sum * math.exp(m_hat - m_star)
    if top_p >= 1.0:
        best_b = int(np.argmax(bin_bg))
        return HistSamplerResult(int(bin_cid[best_b]), 1, True, pass1_tiles_read, 0, num_tiles)
    if (1.0 / z_sum) >= top_p and argmax_count == 1:
        return HistSamplerResult(argmax_id, 1, True, pass1_tiles_read, 0, num_tiles)

    # Find exact boundary bin b* where cumulative mass crosses top_p * z_hat_sum
    target_hat = top_p * z_hat_sum
    cum_h = np.cumsum(hist_mass)
    b_star = int(np.searchsorted(cum_h, target_hat, side="left"))
    if b_star >= n_bins:
        b_star = n_bins - 1

    # Exact independent Gumbel-Max sample c_sub on U_hist = U_{b <= b*} B_b
    best_b_sub = int(np.argmax(bin_bg[: b_star + 1]))
    cand_id = int(bin_cid[best_b_sub])
    cand_logit = float(bin_clogit[best_b_sub])

    # MIRACLE 1-PASS EXACT ACCEPTANCE:
    # If c_sub fell in bins 0..b*-1 (strictly above b*), sum_{z > z[c_sub]} <= sum_{b<b*} H[b] < p*Z!
    # Also if cand_logit >= m_star, S_{> m_star} = 0 < p*Z!
    if best_b_sub < b_star or cand_logit >= m_star:
        return HistSamplerResult(cand_id, 1, True, pass1_tiles_read, 0, num_tiles)

    # Otherwise c_sub landed in the single boundary bin b*: refine ONLY inside (theta_p, theta_h]
    # We ALREADY know the exact mass of bins 0..b*-1!
    mass_strictly_above_bin = float(cum_h[b_star - 1]) if b_star > 0 else 0.0
    theta_h = m_hat - b_star * delta if b_star > 0 else m_star
    theta_p = cand_logit
    rounds_done = 1
    pass2_tiles_read = 0

    for _ in range(32):
        rounds_done += 1
        theta_q = 0.5 * (theta_p + theta_h)
        # Compute exact mass in (theta_p, theta_h] and (theta_q, theta_h]
        s_in_p_h = 0.0
        s_in_q_h = 0.0
        best_gp = -math.inf
        next_id_p, next_logit_p = argmax_id, m_star
        best_gq = -math.inf
        next_id_q, next_logit_q = argmax_id, m_star

        # Include upper-bin winner from bins 0..b*-1 when sampling on {z > theta_p}!
        # Wait: CRITICAL EXACTNESS CHECK!
        # In Pass 2+, we MUST use fresh independent Gumbel noise on ALL of {z > theta_p},
        # NOT reuse Pass 1's bin_bg[0..b*-1] (because reaching Pass 2 was conditioned on
        # Pass 1's bin_bg[b*] beating Pass 1's bin_bg[0..b*-1]!).
        # So Pass 2 scans all tiles with tile_max[t] > theta_p with fresh Gumbel noise!
        surviving = np.flatnonzero(tile_max > theta_p)
        for t in surviving:
            pass2_tiles_read += 1
            s = int(t) * subtile_size
            e = min(V, s + subtile_size)
            local_idx = np.arange(s, e, dtype=np.int64)
            is_valid = ((bitmask_words[local_idx >> 5] >> np.uint32(local_idx & 31)) & np.uint32(1)) != 0
            valid_local = local_idx[is_valid]
            z_v = logits[valid_local].astype(np.float64) * inv_temp
            gt_p = z_v > theta_p
            if not np.any(gt_p):
                continue
            z_p = z_v[gt_p]
            idx_p = valid_local[gt_p]
            # Only accumulate mass for z_p <= theta_h (above theta_h is already in mass_strictly_above_bin)
            in_band_p = z_p <= theta_h
            if np.any(in_band_p):
                s_in_p_h += float(np.sum(np.exp(z_p[in_band_p] - m_hat)))
            u = rng.uniform(1e-12, 1.0 - 1e-12, size=z_p.size)
            gp = z_p - np.log(-np.log(u))
            pos_p = int(np.argmax(gp))
            if float(gp[pos_p]) > best_gp:
                best_gp = float(gp[pos_p])
                next_id_p, next_logit_p = int(idx_p[pos_p]), float(z_p[pos_p])

            gt_q = z_p > theta_q
            if np.any(gt_q):
                z_q = z_p[gt_q]
                in_band_q = z_q <= theta_h
                if np.any(in_band_q):
                    s_in_q_h += float(np.sum(np.exp(z_q[in_band_q] - m_hat)))
                gq = gp[gt_q]
                pos_q = int(np.argmax(gq))
                if float(gq[pos_q]) > best_gq:
                    best_gq = float(gq[pos_q])
                    next_id_q, next_logit_q = int(idx_p[gt_q][pos_q]), float(z_q[pos_q])

        total_gt_p = mass_strictly_above_bin + s_in_p_h
        if total_gt_p < target_hat:
            return HistSamplerResult(cand_id, rounds_done, False, pass1_tiles_read, pass2_tiles_read, num_tiles)

        total_gt_q = mass_strictly_above_bin + s_in_q_h
        if total_gt_q >= target_hat:
            cand_id, theta_p = next_id_q, next_logit_q
        else:
            cand_id, theta_p = next_id_p, next_logit_p
            # Tighten upper edge of band and update mass_strictly_above_bin = total_gt_q
            mass_strictly_above_bin = total_gt_q
            theta_h = theta_q

        # If next candidate landed strictly above theta_h (where mass_strictly_above_bin < target_hat), accept!
        if theta_p > theta_h or theta_p >= m_star:
            return HistSamplerResult(cand_id, rounds_done, False, pass1_tiles_read, pass2_tiles_read, num_tiles)

    return HistSamplerResult(cand_id, rounds_done, False, pass1_tiles_read, pass2_tiles_read, num_tiles)


def pathway_b_four_pivot_sample(
    logits: np.ndarray,
    bitmask_words: np.ndarray,
    top_p: float,
    rng: np.random.Generator,
    subtile_size: int = 128,
    temperature: float = 1.0,
) -> HistSamplerResult:
    """4-Pivot Rejection Sampler (3 interior quartile probes per Pass 2+ round) for head-to-head comparison."""
    V = logits.shape[0]
    num_tiles = (V + subtile_size - 1) // subtile_size
    words_per_tile = subtile_size // 32
    inv_temp = 1.0 / float(temperature)

    tile_max = np.full(num_tiles, -math.inf, dtype=np.float64)
    m_star = -math.inf
    z_sum = 0.0
    argmax_id, argmax_count = -1, 0
    best_g, cand_id, cand_logit = -math.inf, -1, -math.inf
    pass1_tiles_read = 0

    n_words_pad = num_tiles * words_per_tile
    mw_pad = np.zeros(n_words_pad, dtype=np.uint32)
    mw_pad[: min(bitmask_words.shape[0], n_words_pad)] = bitmask_words[: min(bitmask_words.shape[0], n_words_pad)]
    active_tiles = np.flatnonzero(np.any(mw_pad.reshape(num_tiles, words_per_tile) != 0, axis=1))

    for t in active_tiles:
        pass1_tiles_read += 1
        s = int(t) * subtile_size
        e = min(V, s + subtile_size)
        local_idx = np.arange(s, e, dtype=np.int64)
        is_valid = ((bitmask_words[local_idx >> 5] >> np.uint32(local_idx & 31)) & np.uint32(1)) != 0
        if not np.any(is_valid):
            continue
        valid_local = local_idx[is_valid]
        z_v = logits[valid_local].astype(np.float64) * inv_temp
        t_max = float(np.max(z_v))
        tile_max[t] = t_max
        new_m = max(m_star, t_max)
        scale = math.exp(m_star - new_m) if m_star > -math.inf else 0.0
        z_sum = z_sum * scale + float(np.sum(np.exp(z_v - new_m)))
        is_tmax = z_v == t_max
        if t_max > m_star:
            argmax_id = int(valid_local[np.flatnonzero(is_tmax)[0]])
            argmax_count = int(np.sum(is_tmax))
        elif t_max == m_star:
            argmax_count += int(np.sum(is_tmax))
        m_star = new_m
        u = rng.uniform(1e-12, 1.0 - 1e-12, size=z_v.size)
        g_score = z_v - np.log(-np.log(u))
        pos = int(np.argmax(g_score))
        if float(g_score[pos]) > best_g:
            best_g, cand_id, cand_logit = float(g_score[pos]), int(valid_local[pos]), float(z_v[pos])

    if m_star == -math.inf or z_sum <= 0.0:
        return HistSamplerResult(-1, 1, True, pass1_tiles_read, 0, num_tiles)
    if top_p >= 1.0 or cand_logit >= m_star:
        return HistSamplerResult(cand_id, 1, True, pass1_tiles_read, 0, num_tiles)
    if (1.0 / z_sum) >= top_p and argmax_count == 1:
        return HistSamplerResult(argmax_id, 1, True, pass1_tiles_read, 0, num_tiles)

    theta_p, theta_h = cand_logit, m_star
    target_mass = top_p * z_sum
    rounds_done = 1
    pass2_tiles_read = 0

    for _ in range(32):
        rounds_done += 1
        pivots = [
            theta_p,
            theta_p + 0.25 * (theta_h - theta_p),
            theta_p + 0.50 * (theta_h - theta_p),
            theta_p + 0.75 * (theta_h - theta_p),
        ]
        sums = [0.0, 0.0, 0.0, 0.0]
        bgs = [-math.inf] * 4
        cids = [argmax_id] * 4
        clogs = [m_star] * 4

        for t in np.flatnonzero(tile_max > theta_p):
            pass2_tiles_read += 1
            s = int(t) * subtile_size
            e = min(V, s + subtile_size)
            local_idx = np.arange(s, e, dtype=np.int64)
            is_valid = ((bitmask_words[local_idx >> 5] >> np.uint32(local_idx & 31)) & np.uint32(1)) != 0
            valid_local = local_idx[is_valid]
            z_v = logits[valid_local].astype(np.float64) * inv_temp
            gt0 = z_v > pivots[0]
            if not np.any(gt0):
                continue
            z0, idx0 = z_v[gt0], valid_local[gt0]
            exp0 = np.exp(z0 - m_star)
            u = rng.uniform(1e-12, 1.0 - 1e-12, size=z0.size)
            gp0 = z0 - np.log(-np.log(u))
            for k in range(4):
                mk = z0 > pivots[k] if k > 0 else np.ones(z0.size, dtype=bool)
                if np.any(mk):
                    sums[k] += float(np.sum(exp0[mk]))
                    gk = gp0[mk]
                    pos = int(np.argmax(gk))
                    if float(gk[pos]) > bgs[k]:
                        bgs[k] = float(gk[pos])
                        cids[k] = int(idx0[mk][pos])
                        clogs[k] = float(z0[mk][pos])

        if sums[0] < target_mass:
            return HistSamplerResult(cand_id, rounds_done, False, pass1_tiles_read, pass2_tiles_read, num_tiles)
        # Jump to the highest pivot k whose mass >= target_mass
        chosen_k = 0
        for k in (3, 2, 1, 0):
            if sums[k] >= target_mass:
                chosen_k = k
                break
        cand_id, theta_p = cids[chosen_k], clogs[chosen_k]
        if chosen_k < 3:
            theta_h = pivots[chosen_k + 1]
        if theta_p >= m_star:
            return HistSamplerResult(cand_id, rounds_done, False, pass1_tiles_read, pass2_tiles_read, num_tiles)

    return HistSamplerResult(cand_id, rounds_done, False, pass1_tiles_read, pass2_tiles_read, num_tiles)


# =============================================================================
# PATHWAY C: Zero-Pass Fusion of RepPenalty + Temp + top_k + min_p + top_p
# =============================================================================

def fp64_reference_full_pipeline(
    logits: np.ndarray,
    bitmask_words: np.ndarray,
    seen_mask_words: np.ndarray,
    rep_penalty: float,
    temperature: float,
    top_k: int,
    min_p: float,
    top_p: float,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """
    Exact FP64 ground truth for:
      XGrammar -> RepPenalty -> Temp -> top_k (tie-inclusive) -> min_p -> top_p (tie-inclusive)
    Returns (support_mask [V], filtered_mass_after_minp_topk, q_tilde [V]).
    """
    V = logits.shape[0]
    valid = unpack_bitmask(bitmask_words, V)
    seen = unpack_bitmask(seen_mask_words, V)
    valid_idx = np.flatnonzero(valid)
    if valid_idx.size == 0:
        return np.zeros(V, dtype=bool), 0.0, np.zeros(V, dtype=np.float64)

    z = logits[valid_idx].astype(np.float64)
    if rep_penalty != 1.0:
        s_v = seen[valid_idx]
        z = np.where(s_v, np.where(z > 0.0, z / rep_penalty, z * rep_penalty), z)
    z = z / float(temperature)
    m_star = float(np.max(z))

    # 1. top_k (tie-inclusive: keep all z >= k-th largest valid logit)
    keep = np.ones(z.size, dtype=bool)
    if top_k > 0 and top_k < z.size:
        z_desc = np.sort(z)[::-1]
        theta_k = float(z_desc[top_k - 1])
        keep &= (z >= theta_k)

    # 2. min_p: keep z >= m_star + ln(min_p)
    if min_p > 0.0:
        theta_minp = m_star + math.log(min_p)
        keep &= (z >= theta_minp)

    surv_idx = valid_idx[keep]
    z_s = z[keep]
    m_s = float(np.max(z_s))
    exp_s = np.exp(z_s - m_s)
    z_sum = float(np.sum(exp_s))
    q_s = exp_s / z_sum

    # 3. top_p on renormalized surviving set (tie-inclusive)
    if top_p < 1.0:
        order = np.argsort(-z_s, kind="mergesort")
        z_ord = z_s[order]
        q_ord = q_s[order]
        hit = int(np.searchsorted(np.cumsum(q_ord), top_p, side="left"))
        hit = min(hit, z_ord.size - 1)
        theta_p = float(z_ord[hit])
        in_p = z_s >= theta_p
    else:
        in_p = np.ones(z_s.size, dtype=bool)

    support = np.zeros(V, dtype=bool)
    support[surv_idx[in_p]] = True
    mass_p = float(np.sum(q_s[in_p]))
    q_tilde = np.zeros(V, dtype=np.float64)
    q_tilde[surv_idx[in_p]] = q_s[in_p] / mass_p
    return support, mass_p, q_tilde


def pathway_c_fused_full_pipeline(
    logits: np.ndarray,
    bitmask_words: np.ndarray,
    seen_mask_words: np.ndarray,
    rep_penalty: float,
    temperature: float,
    top_k: int,
    min_p: float,
    top_p: float,
    subtile_size: int = 128,
    n_bins: int = 16,
    delta: float = 0.5,
) -> Tuple[np.ndarray, float, np.ndarray, float]:
    """
    Fused Pass-1 (mask + rep_penalty + temp + 16-bin count histogram + tile_max)
    -> Zero-pass lower bound theta_floor = max(m* + ln(min_p), bin_lo(top_k))
    -> Pruned Pass-2 compaction ONLY over tiles with tile_max >= theta_floor!
    Returns (support_mask, mass_p, q_tilde, pass2_tile_read_frac).
    """
    V = logits.shape[0]
    num_tiles = (V + subtile_size - 1) // subtile_size
    words_per_tile = subtile_size // 32
    inv_temp = 1.0 / float(temperature)

    tile_max = np.full(num_tiles, -math.inf, dtype=np.float64)
    hist_cnt = np.zeros(n_bins, dtype=np.int64)
    m_star = -math.inf
    m_hat = -math.inf

    n_words_pad = num_tiles * words_per_tile
    mw_pad = np.zeros(n_words_pad, dtype=np.uint32)
    mw_pad[: min(bitmask_words.shape[0], n_words_pad)] = bitmask_words[: min(bitmask_words.shape[0], n_words_pad)]
    active_tiles = np.flatnonzero(np.any(mw_pad.reshape(num_tiles, words_per_tile) != 0, axis=1))

    # Pass 1
    for t in active_tiles:
        s = int(t) * subtile_size
        e = min(V, s + subtile_size)
        local_idx = np.arange(s, e, dtype=np.int64)
        is_valid = ((bitmask_words[local_idx >> 5] >> np.uint32(local_idx & 31)) & np.uint32(1)) != 0
        if not np.any(is_valid):
            continue
        valid_local = local_idx[is_valid]
        z_v = logits[valid_local].astype(np.float64)
        if rep_penalty != 1.0:
            is_seen = ((seen_mask_words[valid_local >> 5] >> np.uint32(valid_local & 31)) & np.uint32(1)) != 0
            z_v = np.where(is_seen, np.where(z_v > 0.0, z_v / rep_penalty, z_v * rep_penalty), z_v)
        z_v = z_v * inv_temp

        t_max = float(np.max(z_v))
        tile_max[t] = t_max
        new_m = max(m_star, t_max)
        new_m_hat = math.ceil(new_m / delta) * delta
        if m_hat == -math.inf:
            m_hat = new_m_hat
        elif new_m_hat > m_hat:
            d = int(round((new_m_hat - m_hat) / delta))
            new_cnt = np.zeros(n_bins, dtype=np.int64)
            for b in range(n_bins):
                new_cnt[min(n_bins - 1, b + d)] += hist_cnt[b]
            hist_cnt = new_cnt
            m_hat = new_m_hat
        m_star = new_m

        b_idx = np.clip(np.ceil((m_hat - z_v) / delta).astype(np.int64) - 1, 0, n_bins - 1)
        for b in np.unique(b_idx):
            hist_cnt[b] += int(np.sum(b_idx == b))

    if m_star == -math.inf:
        return np.zeros(V, dtype=bool), 0.0, np.zeros(V, dtype=np.float64), 0.0

    # Zero-pass lower bound tightening from min_p and top_k count histogram
    theta_minp = m_star + math.log(min_p) if min_p > 0.0 else -math.inf
    theta_k_lo = -math.inf
    if top_k > 0:
        cum_c = np.cumsum(hist_cnt)
        kb = int(np.searchsorted(cum_c, top_k, side="left"))
        if kb < n_bins - 1:
            theta_k_lo = m_hat - (kb + 1) * delta
    theta_floor = max(theta_minp, theta_k_lo)

    # Pruned Pass 2: collect ONLY tokens with z >= theta_floor from surviving tiles
    surv_tiles = np.flatnonzero(tile_max >= theta_floor)
    pass2_tile_read_frac = len(surv_tiles) / float(num_tiles)

    cand_ids_list: List[np.ndarray] = []
    cand_z_list: List[np.ndarray] = []
    for t in surv_tiles:
        s = int(t) * subtile_size
        e = min(V, s + subtile_size)
        local_idx = np.arange(s, e, dtype=np.int64)
        is_valid = ((bitmask_words[local_idx >> 5] >> np.uint32(local_idx & 31)) & np.uint32(1)) != 0
        valid_local = local_idx[is_valid]
        z_v = logits[valid_local].astype(np.float64)
        if rep_penalty != 1.0:
            is_seen = ((seen_mask_words[valid_local >> 5] >> np.uint32(valid_local & 31)) & np.uint32(1)) != 0
            z_v = np.where(is_seen, np.where(z_v > 0.0, z_v / rep_penalty, z_v * rep_penalty), z_v)
        z_v = z_v * inv_temp
        keep = z_v >= theta_floor
        if np.any(keep):
            cand_ids_list.append(valid_local[keep])
            cand_z_list.append(z_v[keep])

    surv_idx = np.concatenate(cand_ids_list)
    z_s = np.concatenate(cand_z_list)

    # Exact top_k + min_p + top_p inside compacted SRAM buffer (no extra HBM!)
    if top_k > 0 and top_k < z_s.size:
        z_desc = np.sort(z_s)[::-1]
        theta_k = float(z_desc[top_k - 1])
        m_k = z_s >= theta_k
        surv_idx, z_s = surv_idx[m_k], z_s[m_k]

    exp_s = np.exp(z_s - m_star)
    z_sum = float(np.sum(exp_s))
    q_s = exp_s / z_sum

    if top_p < 1.0:
        order = np.argsort(-z_s, kind="mergesort")
        z_ord, q_ord = z_s[order], q_s[order]
        hit = min(int(np.searchsorted(np.cumsum(q_ord), top_p, side="left")), z_ord.size - 1)
        theta_p = float(z_ord[hit])
        in_p = z_s >= theta_p
    else:
        in_p = np.ones(z_s.size, dtype=bool)

    support = np.zeros(V, dtype=bool)
    support[surv_idx[in_p]] = True
    mass_p = float(np.sum(q_s[in_p]))
    q_tilde = np.zeros(V, dtype=np.float64)
    q_tilde[surv_idx[in_p]] = q_s[in_p] / mass_p
    return support, mass_p, q_tilde, pass2_tile_read_frac


# =============================================================================
# PATHWAY D: Speculative Grammar-Constrained Verification Fusion
# =============================================================================

@dataclass
class SpecVerifyStepStats:
    accepted_len: int
    final_token: int
    positions_scanned: int
    positions_o1_mask_rejected: int
    positions_1pass_sandwich_resolved: int
    positions_needed_pass2_wp: int


def fused_spec_verify_step(
    target_logits_seq: np.ndarray,   # [GAMMA + 1, V]
    bitmasks_seq: List[np.ndarray],  # list of GAMMA + 1 uint32 bitmasks
    draft_ids: np.ndarray,           # [GAMMA] int64
    draft_probs_seq: np.ndarray,     # [GAMMA, V] draft probabilities
    u_accept: np.ndarray,            # [GAMMA] uniform draws in [0, 1)
    top_p: float,
    rng: np.random.Generator,
    n_bins: int = 16,
    delta: float = 0.5,
) -> SpecVerifyStepStats:
    """
    Exact speculative grammar-constrained verification over GAMMA draft tokens:
    - O(1) bitmask reject if M_j[d_j] == 0 (0 logit reads for acceptance).
    - 1-pass fused online softmax + S_{> z[d_j]} + 16-bin histogram -> bounds W_p in [W_lo, W_hi].
    - Resolves accept/reject in 1 pass whenever u_j falls outside [q_d/(W_hi*q_draft), q_d/(W_lo*q_draft)].
    - On first rejection at j*, samples exact residual norm(max(0, q_tilde_target - q_draft))
      and skips positions j*+1 .. GAMMA completely!
    - If all GAMMA accepted, samples bonus token at position GAMMA.
    """
    gamma = draft_ids.shape[0]
    V = target_logits_seq.shape[1]

    pos_scanned = 0
    pos_o1_rej = 0
    pos_1pass_res = 0
    pos_pass2_wp = 0

    for j in range(gamma):
        d = int(draft_ids[j])
        mask_j = bitmasks_seq[j]
        # Step 1: O(1) bitmask check
        d_valid = ((int(mask_j[d >> 5]) >> (d & 31)) & 1) != 0
        if not d_valid:
            pos_o1_rej += 1
            # Target prob is 0 -> exact rejection! Sample from exact target nucleus at pos j
            # (since residual max(0, q_tilde - q_draft) still requires exact q_tilde at pos j)
            ref_j = fp64_reference_topp_mask(target_logits_seq[j], mask_j, top_p=top_p)
            res_dist = np.maximum(0.0, ref_j.q_tilde - draft_probs_seq[j])
            res_sum = float(np.sum(res_dist))
            tok = int(rng.choice(V, p=res_dist / res_sum)) if res_sum > 0 else int(np.argmax(ref_j.q_tilde))
            return SpecVerifyStepStats(j, tok, pos_scanned + 1, pos_o1_rej, pos_1pass_res, pos_pass2_wp)

        # Step 2: 1-Pass fused online softmax + S_{> z_d} + 16-bin histogram
        pos_scanned += 1
        valid_j = unpack_bitmask(mask_j, V)
        valid_idx = np.flatnonzero(valid_j)
        z_v = target_logits_seq[j, valid_idx].astype(np.float64)
        z_d = float(target_logits_seq[j, d])
        m_star = float(np.max(z_v))
        m_hat = math.ceil(m_star / delta) * delta
        exp_v = np.exp(z_v - m_star)
        z_sum = float(np.sum(exp_v))
        s_gt_d = float(np.sum(exp_v[z_v > z_d]))

        if s_gt_d >= top_p * z_sum:
            # d not in S_p -> exact 1-pass rejection!
            pos_1pass_res += 1
            ref_j = fp64_reference_topp_mask(target_logits_seq[j], mask_j, top_p=top_p)
            res_dist = np.maximum(0.0, ref_j.q_tilde - draft_probs_seq[j])
            res_dist /= float(np.sum(res_dist))
            tok = int(rng.choice(V, p=res_dist))
            return SpecVerifyStepStats(j, tok, pos_scanned, pos_o1_rej, pos_1pass_res, pos_pass2_wp)

        # Build 16-bin histogram in probability scale to bound W_p in [W_lo, W_hi]
        b_idx = np.clip(np.ceil((m_hat - z_v) / delta).astype(np.int64) - 1, 0, n_bins - 1)
        h_probs = np.bincount(b_idx, weights=exp_v / z_sum, minlength=n_bins)
        h_cum = np.cumsum(h_probs)
        b_star = min(int(np.searchsorted(h_cum, top_p, side="left")), n_bins - 1)
        w_hi = float(h_cum[b_star])
        w_lo = max(top_p, float(h_cum[b_star - 1]) if b_star > 0 else top_p)

        q_d = math.exp(z_d - m_star) / z_sum
        q_draft_d = float(draft_probs_seq[j, d])
        u_j = float(u_accept[j])

        # Exact 1-Pass Sandwich Decision!
        if u_j * q_draft_d * w_hi <= q_d:
            pos_1pass_res += 1
            continue  # Accepted in 1 pass!
        elif u_j * q_draft_d * w_lo > q_d:
            pos_1pass_res += 1
            # Rejected in 1 pass! Sample exact residual at position j
            ref_j = fp64_reference_topp_mask(target_logits_seq[j], mask_j, top_p=top_p)
            res_dist = np.maximum(0.0, ref_j.q_tilde - draft_probs_seq[j])
            res_dist /= float(np.sum(res_dist))
            tok = int(rng.choice(V, p=res_dist))
            return SpecVerifyStepStats(j, tok, pos_scanned, pos_o1_rej, pos_1pass_res, pos_pass2_wp)
        else:
            # Rare sandwich ambiguity: refine exact W_p on boundary bin b_star
            pos_pass2_wp += 1
            ref_j = fp64_reference_topp_mask(target_logits_seq[j], mask_j, top_p=top_p)
            q_tilde_d = float(ref_j.q_tilde[d])
            if u_j * q_draft_d <= q_tilde_d:
                continue  # Exact accept
            else:
                res_dist = np.maximum(0.0, ref_j.q_tilde - draft_probs_seq[j])
                res_dist /= float(np.sum(res_dist))
                tok = int(rng.choice(V, p=res_dist))
                return SpecVerifyStepStats(j, tok, pos_scanned, pos_o1_rej, pos_1pass_res, pos_pass2_wp)

    # All GAMMA draft tokens accepted -> sample bonus token at position GAMMA
    pos_scanned += 1
    bonus = pathway_b_online_hist_sample(
        target_logits_seq[gamma], bitmasks_seq[gamma], top_p=top_p, rng=rng, n_bins=n_bins, delta=delta
    )
    return SpecVerifyStepStats(gamma, bonus.token_id, pos_scanned, pos_o1_rej, pos_1pass_res, pos_pass2_wp)


# =============================================================================
# BENCHMARK & VERIFICATION DRIVERS
# =============================================================================

def bench_pathway_a() -> List[Dict]:
    print("=== PATHWAY A: Sub-Tile (64/128/1024) Early-Out + SRAM Compaction (K=1024) ===")
    rng = np.random.default_rng(20261)
    V = 131072
    top_p = 0.9
    sparsities = [0.50, 0.90, 0.95, 0.99, 0.995, 0.999]
    patterns = ["clustered", "uniform"]
    subtile_sizes = [1024, 128, 64]
    n_trials = 10

    rows = []
    print(f"{'Sparsity':>8} | {'Pattern':>9} | {'SubTile':>7} | {'P1Skip%':>7} | {'SRAM%':>5} | {'P2HBM%':>6} | {'FusKB':>6} | {'vsUnf':>6}")
    print("-" * 76)
    for sp in sparsities:
        for pat in patterns:
            # Generate shared instances across subtile sizes for fair apples-to-apples comparison
            instances = []
            for _ in range(n_trials):
                logits = make_llm_logits(V, rng, regime="peaked")
                _, mask = make_bitmask(V, sp, rng, pattern=pat)
                ref = fp64_reference_topp_mask(logits, mask, top_p=top_p)
                instances.append((logits, mask, ref))

            for st in subtile_sizes:
                p1_reads, p2_reads, sram_hits, rounds_l = [], [], 0, []
                for logits, mask, ref in instances:
                    res = pathway_a_subtile_sram_sample(logits, mask, top_p, rng, subtile_size=st, k_sram=1024)
                    assert ref.support_mask[res.token_id], f"Pathway A out-of-support token!"
                    p1_reads.append(res.pass1_tiles_read / res.num_tiles)
                    p2_reads.append(res.pass2plus_hbm_tiles_read / res.num_tiles)
                    rounds_l.append(res.rounds_done)
                    if res.used_sram_fastpath:
                        sram_hits += 1

                p1_skip_pct = (1.0 - float(np.mean(p1_reads))) * 100.0
                sram_pct = 100.0 * sram_hits / n_trials
                p2_hbm_pct = float(np.mean(p2_reads)) * 100.0
                hbm = estimate_hbm_traffic(
                    vocab_size=V,
                    dtype_bytes=2,
                    avg_pass1_tile_read_frac=float(np.mean(p1_reads)),
                    avg_pass2plus_tile_read_frac=float(np.mean(p2_reads)),
                    avg_extra_passes=max(0.0, float(np.mean(rounds_l)) - 1.0),
                )
                rows.append({
                    "V": V, "sparsity": sp, "pattern": pat, "subtile_size": st,
                    "p1_skip_pct": p1_skip_pct, "sram_fastpath_pct": sram_pct,
                    "p2_hbm_read_pct": p2_hbm_pct, "fused_kb": hbm.fused_with_skip_bytes / 1024.0,
                    "speedup_vs_unfused": hbm.reduction_vs_full,
                })
                print(
                    f"{sp*100:>7.1f}% | {pat:>9} | {st:>7d} | {p1_skip_pct:>6.1f}% | "
                    f"{sram_pct:>4.0f}% | {p2_hbm_pct:>5.1f}% | {hbm.fused_with_skip_bytes/1024:>6.1f} | "
                    f"{hbm.reduction_vs_full:>5.2f}x"
                )
    print("  [PASS] All Pathway A containment checks passed (0 out-of-nucleus tokens).")
    return rows


def bench_pathway_b() -> Dict:
    print("\n=== PATHWAY B: 16-Bin Online Histogram Exactness, Pivot Shootout & Split-V Roofline ===")
    rng = np.random.default_rng(20262)

    # 1. Adversarial Tie + Monte Carlo Chi-Squared Exactness Verification of 16-Bin Online Hist
    V_mc = 1024
    logits_mc = rng.normal(-5.0, 1.0, size=V_mc)
    hot = np.array([3, 17, 42, 88, 129, 255, 311, 404, 512, 600, 777, 900])
    logits_mc[hot] = np.array([4.2, 3.9, 3.5, 3.2, 2.9, 2.6, 2.4, 2.1, 1.9, 1.7, 1.5, 1.2])
    valid_mc = np.zeros(V_mc, dtype=bool)
    valid_mc[hot] = True
    valid_mc[rng.choice(np.setdiff1d(np.arange(V_mc), hot), size=200, replace=False)] = True
    mask_mc = pack_bitmask(valid_mc)
    ref_mc = fp64_reference_topp_mask(logits_mc, mask_mc, top_p=0.85)
    sup_idx = np.flatnonzero(ref_mc.support_mask)
    q_exact = ref_mc.q_tilde[sup_idx]

    N_draws = 30_000
    counts = np.zeros(V_mc, dtype=np.int64)
    one_pass_hits = 0
    total_rounds = 0
    for _ in range(N_draws):
        res = pathway_b_online_hist_sample(logits_mc, mask_mc, top_p=0.85, rng=rng, n_bins=16, delta=0.5, subtile_size=128)
        assert ref_mc.support_mask[res.token_id], "Pathway B Hist out-of-support!"
        counts[res.token_id] += 1
        total_rounds += res.rounds_done
        if res.early_1pass:
            one_pass_hits += 1

    emp_q = counts[sup_idx] / float(N_draws)
    emp_tvd = 0.5 * float(np.sum(np.abs(emp_q - q_exact)))
    expected_floor = float(np.sum(np.sqrt(q_exact * (1.0 - q_exact) / (2.0 * math.pi * N_draws))))
    chi2_stat = float(np.sum((counts[sup_idx] - N_draws * q_exact) ** 2 / (N_draws * q_exact)))
    dof = len(sup_idx) - 1
    chi2_z = (chi2_stat - dof) / math.sqrt(2.0 * max(dof, 1))
    assert abs(chi2_z) < 3.5, f"Pathway B Hist distribution mismatch! chi2={chi2_stat}, z={chi2_z}"
    print(
        f"  [PASS] 16-Bin Online Hist Monte Carlo (N={N_draws:,}, |S_p|={len(sup_idx)}): "
        f"TVD={emp_tvd:.5f} (floor={expected_floor:.5f}), chi2={chi2_stat:.2f} (z={chi2_z:+.2f}), "
        f"1-Pass Exit={100.0*one_pass_hits/N_draws:.1f}%, avg_rounds={total_rounds/N_draws:.2f}"
    )

    # 2. Pivot Strategy Shootout: Loop1 Dual-Pivot vs 4-Pivot vs 8-Bin Hist vs 16-Bin Hist
    V = 131072
    n_trials = 25
    shootout = []
    print(f"\n  {'Regime':>6} | {'p':>4} | {'Method':>14} | {'AvgRnds':>7} | {'MaxR':>4} | {'1-Pass%':>7} | {'P2Rd%':>6} | {'FusKB':>6} | {'vsUnf':>6}")
    print("  " + "-" * 84)
    for regime in ("peaked", "flat"):
        for top_p in (0.5, 0.9, 0.99):
            instances = []
            for _ in range(n_trials):
                logits = make_llm_logits(V, rng, regime=regime)
                _, mask = make_bitmask(V, 0.50, rng, pattern="uniform")
                ref = fp64_reference_topp_mask(logits, mask, top_p=top_p)
                instances.append((logits, mask, ref))

            methods = [
                ("Dual-Pivot", lambda l, m: fused_pipelined_dual_pivot_sample_sim(l, m, top_p, rng, block_size=1024)),
                ("4-Pivot", lambda l, m: pathway_b_four_pivot_sample(l, m, top_p, rng, subtile_size=128)),
                ("8-Bin Hist", lambda l, m: pathway_b_online_hist_sample(l, m, top_p, rng, n_bins=8, delta=0.5, subtile_size=128)),
                ("16-Bin Hist", lambda l, m: pathway_b_online_hist_sample(l, m, top_p, rng, n_bins=16, delta=0.25, subtile_size=128)),
            ]
            for name, fn in methods:
                rnds, p2s, early1 = [], [], 0
                for logits, mask, ref in instances:
                    r = fn(logits, mask)
                    assert ref.support_mask[r.token_id], f"{name} out-of-support!"
                    rnds.append(r.rounds_done)
                    p2s.append(r.pass2plus_tiles_read / r.num_tiles)
                    if r.rounds_done == 1:
                        early1 += 1
                avg_r = float(np.mean(rnds))
                max_r = int(np.max(rnds))
                e1_pct = 100.0 * early1 / n_trials
                p2_pct = float(np.mean(p2s)) * 100.0
                hbm = estimate_hbm_traffic(
                    vocab_size=V, dtype_bytes=2, avg_pass1_tile_read_frac=1.0,
                    avg_pass2plus_tile_read_frac=float(np.mean(p2s)), avg_extra_passes=max(0.0, avg_r - 1.0),
                )
                shootout.append({
                    "regime": regime, "top_p": top_p, "method": name,
                    "avg_rounds": avg_r, "max_rounds": max_r, "early_1pass_pct": e1_pct,
                    "p2_read_pct": p2_pct, "fused_kb": hbm.fused_with_skip_bytes / 1024.0,
                    "speedup_vs_unfused": hbm.reduction_vs_full,
                })
                print(
                    f"  {regime:>6} | {top_p:>4.2f} | {name:>14} | {avg_r:>7.2f} | {max_r:>4d} | "
                    f"{e1_pct:>6.1f}% | {p2_pct:>5.1f}% | {hbm.fused_with_skip_bytes/1024:>6.1f} | "
                    f"{hbm.reduction_vs_full:>5.2f}x"
                )

    # 3. Multi-CTA Split-V Roofline Analysis (1-CTA vs 2-Launch Split-V vs 1-Launch Atomic Split-V)
    print("\n  --- Multi-CTA Split-V SM-Occupancy Roofline (B=1..64) ---")
    splitv_rows = []
    for label, unf_kb, fus_kb in (
        ("V=128K BF16", 1808.0, 280.0),
        ("V=256K FP32", 5152.0, 1060.0),
    ):
        for gpu, bw, sat in (("H100 SXM5", 3.35, 20.0), ("RTX 4090", 1.008, 16.0)):
            for B in (1, 4, 8, 32, 64):
                p_split = 16 if B <= 8 else 4
                r_2launch = project_splitv_latency_us(
                    gpu, bw, sat, B, unf_kb * 1024, fus_kb * 1024, p_split=p_split, reduce_overhead_us=1.5
                )
                r_atomic = project_splitv_latency_us(
                    gpu, bw, sat, B, unf_kb * 1024, fus_kb * 1024, p_split=p_split, reduce_overhead_us=0.3
                )
                splitv_rows.append({
                    "config": label, "gpu": gpu, "B": B, "p_split": p_split,
                    "unfused_us": r_2launch.unfused_us,
                    "single_cta_us": r_2launch.fused_single_cta_us,
                    "splitv_2launch_us": r_2launch.fused_splitv_us,
                    "splitv_atomic_us": r_atomic.fused_splitv_us,
                    "atomic_vs_1cta": r_atomic.speedup_vs_single_cta,
                    "atomic_vs_unfused": r_atomic.speedup_vs_unfused,
                })
                if B in (1, 4, 8, 64):
                    print(
                        f"  {label} | {gpu:>9} | B={B:>2d} (P={p_split:>2d}) | "
                        f"Unf={r_2launch.unfused_us:>6.2f}us | 1-CTA={r_2launch.fused_single_cta_us:>5.2f}us | "
                        f"SplitV(2L)={r_2launch.fused_splitv_us:>5.2f}us | SplitV(Atom)={r_atomic.fused_splitv_us:>5.2f}us "
                        f"({r_atomic.speedup_vs_single_cta:.2f}x vs 1-CTA)"
                    )

    return {
        "monte_carlo": {
            "n_draws": N_draws, "empirical_tvd": emp_tvd, "expected_floor": expected_floor,
            "chi2": chi2_stat, "chi2_z": chi2_z, "early_1pass_pct": 100.0 * one_pass_hits / N_draws,
            "avg_rounds": total_rounds / N_draws,
        },
        "shootout": shootout,
        "splitv_roofline": splitv_rows,
    }


def bench_pathway_c() -> List[Dict]:
    print("\n=== PATHWAY C: Zero-Pass Fusion of RepPenalty + Temp + top_k + min_p + top_p ===")
    rng = np.random.default_rng(20263)
    V = 131072
    configs = [
        {"rep_penalty": 1.15, "temp": 0.8, "top_k": 0,   "min_p": 0.05, "top_p": 0.90},
        {"rep_penalty": 1.15, "temp": 0.8, "top_k": 0,   "min_p": 0.10, "top_p": 0.90},
        {"rep_penalty": 1.20, "temp": 1.0, "top_k": 50,  "min_p": 0.00, "top_p": 0.90},
        {"rep_penalty": 1.20, "temp": 1.0, "top_k": 50,  "min_p": 0.05, "top_p": 0.90},
        {"rep_penalty": 1.00, "temp": 0.7, "top_k": 100, "min_p": 0.02, "top_p": 0.95},
        {"rep_penalty": 1.30, "temp": 1.2, "top_k": 40,  "min_p": 0.05, "top_p": 0.50},
    ]

    rows = []
    print(f"  {'repP':>4} | {'T':>3} | {'topK':>4} | {'minP':>4} | {'topP':>4} | {'Exact':>5} | {'MaxTVD':>8} | {'P2TileRd%':>9} | {'|S_p|':>5}")
    print("  " + "-" * 68)
    for cfg in configs:
        max_tvd = 0.0
        p2_fracs = []
        sup_sizes = []
        for _ in range(10):
            logits = make_llm_logits(V, rng, regime="peaked")
            _, mask = make_bitmask(V, 0.90, rng, pattern="clustered")
            # Simulate 256 previously generated tokens for repetition penalty
            seen_bool = np.zeros(V, dtype=bool)
            seen_bool[rng.choice(V, size=256, replace=False)] = True
            seen_mask = pack_bitmask(seen_bool)

            ref_sup, ref_mass, ref_q = fp64_reference_full_pipeline(
                logits, mask, seen_mask, cfg["rep_penalty"], cfg["temp"], cfg["top_k"], cfg["min_p"], cfg["top_p"]
            )
            fus_sup, fus_mass, fus_q, p2_frac = pathway_c_fused_full_pipeline(
                logits, mask, seen_mask, cfg["rep_penalty"], cfg["temp"], cfg["top_k"], cfg["min_p"], cfg["top_p"]
            )
            assert np.array_equal(fus_sup, ref_sup), f"Pathway C support mismatch for {cfg}"
            assert abs(fus_mass - ref_mass) < 1e-12
            tvd = 0.5 * float(np.sum(np.abs(fus_q - ref_q)))
            assert tvd < 1e-12, f"Pathway C TVD={tvd}"
            max_tvd = max(max_tvd, tvd)
            p2_fracs.append(p2_frac)
            sup_sizes.append(int(np.sum(ref_sup)))

        avg_p2 = float(np.mean(p2_fracs)) * 100.0
        rows.append({**cfg, "max_tvd": max_tvd, "avg_p2_tile_read_pct": avg_p2, "avg_nucleus_size": float(np.mean(sup_sizes))})
        print(
            f"  {cfg['rep_penalty']:>4.2f} | {cfg['temp']:>3.1f} | {cfg['top_k']:>4d} | {cfg['min_p']:>4.2f} | "
            f"{cfg['top_p']:>4.2f} |  PASS | {max_tvd:>8.1e} | {avg_p2:>8.2f}% | {np.mean(sup_sizes):>5.1f}"
        )

    print("  [PASS] All Pathway C fused pipeline checks achieved exact TVD = 0 parity with FP64 reference.")
    return rows


def bench_pathway_d() -> Dict:
    print("\n=== PATHWAY D: Speculative Grammar-Constrained Verification Fusion ===")
    rng = np.random.default_rng(20264)

    # 1. Exact Distribution Parity (Monte Carlo Chi-Squared: Speculative Output == Exact Target q_tilde!)
    V_mc = 512
    target_logits = rng.normal(-4.0, 1.2, size=V_mc)
    hot = np.array([5, 19, 44, 77, 128, 211, 305, 412])
    target_logits[hot] = np.array([4.0, 3.6, 3.2, 2.8, 2.5, 2.1, 1.8, 1.5])
    valid_mc = np.zeros(V_mc, dtype=bool)
    valid_mc[hot] = True
    valid_mc[rng.choice(np.setdiff1d(np.arange(V_mc), hot), size=100, replace=False)] = True
    mask_mc = pack_bitmask(valid_mc)
    ref_target = fp64_reference_topp_mask(target_logits, mask_mc, top_p=0.9)
    sup_idx = np.flatnonzero(ref_target.support_mask)
    q_exact = ref_target.q_tilde[sup_idx]

    # Imperfect draft model (perturbed logits, some mass on masked tokens!)
    draft_logits = target_logits + rng.normal(0.0, 0.9, size=V_mc)
    draft_exp = np.exp(draft_logits - np.max(draft_logits))
    q_draft = draft_exp / np.sum(draft_exp)

    N_draws = 30_000
    counts = np.zeros(V_mc, dtype=np.int64)
    o1_rej = 0
    sandwich_1p = 0
    pass2_wp = 0
    for _ in range(N_draws):
        d = int(rng.choice(V_mc, p=q_draft))
        u = float(rng.uniform(0.0, 1.0))
        st = fused_spec_verify_step(
            target_logits_seq=np.stack([target_logits, target_logits]),
            bitmasks_seq=[mask_mc, mask_mc],
            draft_ids=np.array([d], dtype=np.int64),
            draft_probs_seq=q_draft[None, :],
            u_accept=np.array([u]),
            top_p=0.9,
            rng=rng,
        )
        emitted = d if st.accepted_len == 1 else st.final_token
        assert ref_target.support_mask[emitted], f"Spec verify emitted illegal token {emitted}!"
        counts[emitted] += 1
        o1_rej += st.positions_o1_mask_rejected
        sandwich_1p += st.positions_1pass_sandwich_resolved
        pass2_wp += st.positions_needed_pass2_wp

    emp_q = counts[sup_idx] / float(N_draws)
    emp_tvd = 0.5 * float(np.sum(np.abs(emp_q - q_exact)))
    expected_floor = float(np.sum(np.sqrt(q_exact * (1.0 - q_exact) / (2.0 * math.pi * N_draws))))
    chi2_stat = float(np.sum((counts[sup_idx] - N_draws * q_exact) ** 2 / (N_draws * q_exact)))
    dof = len(sup_idx) - 1
    chi2_z = (chi2_stat - dof) / math.sqrt(2.0 * max(dof, 1))
    assert abs(chi2_z) < 3.5, f"Pathway D distribution mismatch! chi2={chi2_stat}, z={chi2_z}"
    print(
        f"  [PASS] Speculative Verify Monte Carlo (N={N_draws:,}): TVD={emp_tvd:.5f} (floor={expected_floor:.5f}), "
        f"chi2={chi2_stat:.2f} (z={chi2_z:+.2f}), O(1)-mask-rej={100*o1_rej/N_draws:.1f}%, "
        f"1-Pass-Sandwich={100*sandwich_1p/N_draws:.1f}%, Pass2-Wp-refine={100*pass2_wp/N_draws:.2f}%"
    )

    # 2. Multi-Step Speculative Verification HBM Benchmark (gamma in {4, 8}, V=128K BF16)
    V = 131072
    spec_rows = []
    print(f"\n  {'Gamma':>5} | {'Noise':>5} | {'AvgAcc':>6} | {'PosScan':>7} | {'SkipPos%':>8} | {'UnfMB':>6} | {'FusMB':>6} | {'HBMCut':>6}")
    print("  " + "-" * 70)
    for gamma in (4, 8):
        for noise_std in (0.3, 0.8, 1.5):
            acc_lens, pos_scans = [], []
            for _ in range(15):
                t_seq = np.stack([make_llm_logits(V, rng, "peaked") for _ in range(gamma + 1)])
                m_seq = [make_bitmask(V, 0.90, rng, "clustered")[1] for _ in range(gamma + 1)]
                d_ids = np.zeros(gamma, dtype=np.int64)
                d_probs = np.zeros((gamma, V), dtype=np.float64)
                for j in range(gamma):
                    # Draft model is grammar-aware on 85% of steps, slightly noisy on logits
                    dl = t_seq[j] + rng.normal(0.0, noise_std, size=V)
                    vj = unpack_bitmask(m_seq[j], V)
                    if rng.random() < 0.85:
                        dl = np.where(vj, dl, -1e9)
                    de = np.exp(dl - np.max(dl))
                    dp = de / np.sum(de)
                    d_probs[j] = dp
                    d_ids[j] = int(rng.choice(V, p=dp))
                u_acc = rng.uniform(0.0, 1.0, size=gamma)
                st = fused_spec_verify_step(t_seq, m_seq, d_ids, d_probs, u_acc, top_p=0.9, rng=rng)
                acc_lens.append(st.accepted_len)
                pos_scans.append(st.positions_scanned)

            avg_acc = float(np.mean(acc_lens))
            avg_scan = float(np.mean(pos_scans))
            skip_pos_pct = (1.0 - avg_scan / (gamma + 1.0)) * 100.0
            # Unfused: runs XGrammar + Softmax + FlashInfer on ALL (gamma + 1) positions = (gamma + 1) * 1808 KB
            unf_mb = (gamma + 1) * 1808.0 / 1024.0
            # Fused: scans only avg_scan positions at ~272 KB/pos (1 pass BF16 logits + bitmask)
            fus_mb = avg_scan * (2.125 * V / 1024.0) / 1024.0
            hbm_cut = unf_mb / fus_mb
            spec_rows.append({
                "gamma": gamma, "noise_std": noise_std, "avg_accepted": avg_acc,
                "avg_positions_scanned": avg_scan, "skipped_positions_pct": skip_pos_pct,
                "unfused_mb": unf_mb, "fused_mb": fus_mb, "hbm_reduction": hbm_cut,
            })
            print(
                f"  {gamma:>5d} | {noise_std:>5.1f} | {avg_acc:>6.2f} | {avg_scan:>4.2f}/{gamma+1:<2d} | "
                f"{skip_pos_pct:>7.1f}% | {unf_mb:>6.2f} | {fus_mb:>6.2f} | {hbm_cut:>5.2f}x"
            )

    return {
        "monte_carlo": {
            "n_draws": N_draws, "empirical_tvd": emp_tvd, "expected_floor": expected_floor,
            "chi2": chi2_stat, "chi2_z": chi2_z,
            "o1_mask_reject_pct": 100.0 * o1_rej / N_draws,
            "sandwich_1pass_pct": 100.0 * sandwich_1p / N_draws,
            "pass2_wp_refine_pct": 100.0 * pass2_wp / N_draws,
        },
        "multistep_bench": spec_rows,
    }


def main() -> None:
    t0 = time.perf_counter()
    res_a = bench_pathway_a()
    res_b = bench_pathway_b()
    res_c = bench_pathway_c()
    res_d = bench_pathway_d()
    elapsed = time.perf_counter() - t0

    out_path = Path(__file__).parent / "loop2_benchmark_results.json"
    with out_path.open("w") as f:
        json.dump(
            {
                "elapsed_sec": elapsed,
                "pathway_a": res_a,
                "pathway_b": res_b,
                "pathway_c": res_c,
                "pathway_d": res_d,
            },
            f,
            indent=2,
        )
    print(f"\n[LOOP 2 ALL PASSED] Saved full results to {out_path.name} in {elapsed:.2f}s.")


if __name__ == "__main__":
    main()
