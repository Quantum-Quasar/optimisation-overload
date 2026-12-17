"""
CPU Verification & HBM Simulation Harness for Fused Sorting-Free Top-p + XGrammar Mask Sampling.

Tests:
1. Exact numerical parity (TVD = 0, exact filtered support & probability mass vs. FP64 reference)
   across V in {32K, 128K, 256K}, p in {0.5, 0.9, 0.99}, and mask sparsity 1%--99%.
2. Adversarial edge cases: boundary ties, argmax ties, single valid token, all-masked row,
   p=1.0, p=0.01, extreme logit magnitudes (+/-500), and flat/high-entropy distributions.
3. Monte Carlo distribution parity (chi-squared goodness-of-fit & empirical TVD convergence)
   for the fused pipelined dual-pivot Gumbel-Max rejection sampler.
4. Pivot iteration counts, Pass-1 bitmask tile skip rate, Pass-2+ tile_max pruning rate,
   and simulated HBM traffic / roofline latency reduction vs. separate XGrammar + FlashInfer.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from fused_topp_mask_triton import estimate_hbm_traffic, project_gpu_latency_us


# =============================================================================
# Packed XGrammar Bitmask Utilities
# =============================================================================

def pack_bitmask(valid_bool: np.ndarray) -> np.ndarray:
    """Pack a boolean mask [V] (True = allowed) into uint32 words [ceil(V/32)]."""
    V = valid_bool.shape[0]
    n_words = (V + 31) // 32
    padded = np.zeros(n_words * 32, dtype=np.uint8)
    padded[:V] = valid_bool.astype(np.uint8)
    # Little-endian bit order within each uint32 word: bit (i % 32) of word (i // 32)
    bits = padded.reshape(n_words, 32)
    shifts = (np.uint32(1) << np.arange(32, dtype=np.uint32))
    words = np.sum(bits.astype(np.uint32) * shifts[None, :], axis=1, dtype=np.uint32)
    return words


def unpack_bitmask(words: np.ndarray, V: int) -> np.ndarray:
    """Unpack uint32 XGrammar bitmask words into a boolean array [V]."""
    idx = np.arange(V, dtype=np.int64)
    return ((words[idx >> 5] >> np.uint32(idx & 31)) & np.uint32(1)) != 0


# =============================================================================
# Synthetic Realistic Logits & XGrammar Bitmask Generators
# =============================================================================

def make_llm_logits(V: int, rng: np.random.Generator, regime: str = "peaked") -> np.ndarray:
    """
    Generate realistic LLM vocab logits:
    - 'peaked': mimics Llama-3-8B / Qwen-2.5 on JSON-schema extraction (heavy-tailed
      top-K candidates with realistic entropy H ~ 1.0--3.0 nats over valid tokens).
    - 'flat': high-entropy stress test (large nucleus size, worst case for rejection sampling).
    """
    if regime == "peaked":
        # Base background logits ~ N(-3.0, 2.0^2)
        logits = rng.normal(loc=-3.0, scale=2.0, size=V)
        # Inject ~64 plausible semantic/structural candidates with Zipfian decay
        k_hot = min(64, V)
        hot_idx = rng.choice(V, size=k_hot, replace=False)
        ranks = np.arange(1, k_hot + 1, dtype=np.float64)
        logits[hot_idx] = 10.0 - 2.2 * np.log(ranks) + rng.normal(0.0, 0.35, size=k_hot)
        return logits
    elif regime == "flat":
        return rng.normal(loc=0.0, scale=0.8, size=V)
    else:
        raise ValueError(f"Unknown regime: {regime}")


def make_bitmask(
    V: int,
    sparsity: float,
    rng: np.random.Generator,
    pattern: str = "clustered",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate an XGrammar bitmask where `sparsity` is the fraction of tokens MASKED OUT
    (e.g., sparsity=0.99 => 99% masked out, 1% valid tokens).

    Patterns:
    - 'clustered': realistic BPE/JSON-schema mask where valid tokens (e.g., digits, JSON
      punctuation, schema-valid ASCII subwords) cluster in contiguous vocab ID ranges,
      plus a small 10% scattered tail.
    - 'uniform': i.i.d. Bernoulli(1 - sparsity) across all V tokens (worst case for tile skip).
    """
    valid_frac = max(1.0 / V, 1.0 - sparsity)
    n_valid_target = max(1, int(round(V * valid_frac)))
    valid = np.zeros(V, dtype=bool)

    if pattern == "uniform":
        chosen = rng.choice(V, size=n_valid_target, replace=False)
        valid[chosen] = True
    elif pattern == "clustered":
        # 90% of valid tokens placed in 4--16 contiguous BPE-like clusters, 10% scattered
        n_clustered = max(1, int(round(0.90 * n_valid_target)))
        n_scattered = n_valid_target - n_clustered
        n_clusters = min(max(2, n_clustered // 64), 16)
        cluster_len = max(1, n_clustered // n_clusters)
        starts = rng.integers(0, max(1, V - cluster_len), size=n_clusters)
        for s in starts:
            valid[s : min(V, s + cluster_len)] = True
        if n_scattered > 0:
            scatter_idx = rng.choice(V, size=n_scattered, replace=False)
            valid[scatter_idx] = True
        # Guarantee at least 1 valid token
        if not np.any(valid):
            valid[rng.integers(0, V)] = True
    else:
        raise ValueError(f"Unknown pattern: {pattern}")

    return valid, pack_bitmask(valid)


# =============================================================================
# 1. Exact FP64 Reference Implementation (Sorting-Based Ground Truth)
# =============================================================================

@dataclass
class ReferenceResult:
    valid_count: int
    m_star: float
    z_sum: float
    theta_star: float          # Exact logit threshold: S_p = {i in A : z_i >= theta_star}
    tau_star: float            # Exact prob threshold:  S_p = {i in A : q_i >= tau_star}
    support_mask: np.ndarray   # bool [V]
    filtered_mass: float       # sum_{i in S_p} q_i
    q_tilde: np.ndarray        # float64 [V] renormalized nucleus distribution


def fp64_reference_topp_mask(
    logits: np.ndarray,
    bitmask_words: np.ndarray,
    top_p: float,
    temperature: float = 1.0,
) -> ReferenceResult:
    """Exact FP64 ground-truth masked Top-p (threshold-based, tie-invariant)."""
    V = logits.shape[0]
    valid = unpack_bitmask(bitmask_words, V)
    valid_idx = np.flatnonzero(valid)

    if valid_idx.size == 0:
        return ReferenceResult(
            valid_count=0,
            m_star=-math.inf,
            z_sum=0.0,
            theta_star=math.inf,
            tau_star=1.0,
            support_mask=np.zeros(V, dtype=bool),
            filtered_mass=0.0,
            q_tilde=np.zeros(V, dtype=np.float64),
        )

    z_valid = logits[valid_idx].astype(np.float64) / float(temperature)
    m_star = float(np.max(z_valid))
    exp_valid = np.exp(z_valid - m_star)
    z_sum = float(np.sum(exp_valid))
    q_valid = exp_valid / z_sum

    if top_p >= 1.0:
        theta_star = float(np.min(z_valid))
        tau_star = float(np.min(q_valid))
        support_mask = valid.copy()
        q_tilde = np.zeros(V, dtype=np.float64)
        q_tilde[valid_idx] = q_valid
        return ReferenceResult(
            valid_count=int(valid_idx.size),
            m_star=m_star,
            z_sum=z_sum,
            theta_star=theta_star,
            tau_star=tau_star,
            support_mask=support_mask,
            filtered_mass=float(np.sum(q_valid)),
            q_tilde=q_tilde,
        )

    # Sort descending by logit (strictly monotone with probability; preserves exact ties)
    order = np.argsort(-z_valid, kind="mergesort")
    z_sorted = z_valid[order]
    q_sorted = q_valid[order]

    # Group ties so threshold is exact and permutation-invariant:
    # theta_star = max{t in z_valid : sum_{z_i >= t} q_i >= top_p}
    # Since z_sorted is descending, at the last index of any tied group of value t,
    # cumsum[last_idx] == sum_{z_i >= t} q_i.
    cumsum = np.cumsum(q_sorted)
    # Find first index where cumsum >= top_p
    hit = int(np.searchsorted(cumsum, top_p, side="left"))
    if hit >= z_sorted.size:
        hit = z_sorted.size - 1
    theta_star = float(z_sorted[hit])
    tau_star = float(q_sorted[hit])

    # Support includes ALL valid tokens with z_i >= theta_star (exact tie-inclusion)
    in_support_valid = z_valid >= theta_star
    support_mask = np.zeros(V, dtype=bool)
    support_mask[valid_idx[in_support_valid]] = True

    filtered_mass = float(np.sum(q_valid[in_support_valid]))
    q_tilde = np.zeros(V, dtype=np.float64)
    q_tilde[valid_idx[in_support_valid]] = q_valid[in_support_valid] / filtered_mass

    return ReferenceResult(
        valid_count=int(valid_idx.size),
        m_star=m_star,
        z_sum=z_sum,
        theta_star=theta_star,
        tau_star=tau_star,
        support_mask=support_mask,
        filtered_mass=filtered_mass,
        q_tilde=q_tilde,
    )


# =============================================================================
# 2. Fused Sorting-Free Deterministic Dual-Pivot Threshold Finder (Exact Parity)
# =============================================================================

@dataclass
class DeterministicSimResult:
    theta_star: float
    support_mask: np.ndarray
    filtered_mass: float
    q_tilde: np.ndarray
    passes: int
    pass1_tiles_read: int
    pass2plus_tiles_read: int
    num_tiles: int


def fused_dual_pivot_threshold_sim(
    logits: np.ndarray,
    bitmask_words: np.ndarray,
    top_p: float,
    temperature: float = 1.0,
    block_size: int = 1024,
) -> DeterministicSimResult:
    """
    Sorting-free fused bitmask + online softmax + dual-pivot threshold finder.
    Finds the EXACT threshold theta_star without sorting by maintaining a logit bracket
    [theta_l, theta_h] and evaluating two pivots (trisection / midpoint) per streaming
    pass, skipping empty bitmask tiles in Pass 1 and tiles with tile_max <= theta_l in Pass 2+.
    """
    V = logits.shape[0]
    num_tiles = (V + block_size - 1) // block_size
    words_per_tile = block_size // 32
    inv_temp = 1.0 / float(temperature)

    # Pass 1: Fused bitmask early-out + online softmax + tile_max + min_valid
    tile_max = np.full(num_tiles, -math.inf, dtype=np.float64)
    m_star = -math.inf
    min_valid = math.inf
    z_sum = 0.0
    pass1_tiles_read = 0
    valid_count = 0

    for t in range(num_tiles):
        w_start = t * words_per_tile
        w_end = min(bitmask_words.shape[0], w_start + words_per_tile)
        if not np.any(bitmask_words[w_start:w_end]):
            continue

        pass1_tiles_read += 1
        s = t * block_size
        e = min(V, s + block_size)
        local_idx = np.arange(s, e, dtype=np.int64)
        is_valid = ((bitmask_words[local_idx >> 5] >> np.uint32(local_idx & 31)) & np.uint32(1)) != 0
        if not np.any(is_valid):
            continue

        z_tile = logits[s:e].astype(np.float64) * inv_temp
        z_v = z_tile[is_valid]
        valid_count += int(z_v.size)

        t_max = float(np.max(z_v))
        t_min = float(np.min(z_v))
        tile_max[t] = t_max
        if t_min < min_valid:
            min_valid = t_min

        new_m = max(m_star, t_max)
        scale_old = math.exp(m_star - new_m) if m_star > -math.inf else 0.0
        z_sum = z_sum * scale_old + float(np.sum(np.exp(z_v - new_m)))
        m_star = new_m

    if valid_count == 0 or m_star == -math.inf:
        return DeterministicSimResult(
            theta_star=math.inf,
            support_mask=np.zeros(V, dtype=bool),
            filtered_mass=0.0,
            q_tilde=np.zeros(V, dtype=np.float64),
            passes=1,
            pass1_tiles_read=pass1_tiles_read,
            pass2plus_tiles_read=0,
            num_tiles=num_tiles,
        )

    # 1-Pass Early Exits
    target_mass = top_p * z_sum
    if top_p >= 1.0:
        theta_star = min_valid
        passes = 1
        pass2plus_tiles_read = 0
    elif 1.0 >= target_mass:
        # Even a single token at m_star already meets or exceeds target_mass
        theta_star = m_star
        passes = 1
        pass2plus_tiles_read = 0
    else:
        # Dual-pivot bracket search on [lo, hi] where:
        #   Invariant: sum_{z >= lo} exp(z - m*) >= target_mass
        #              sum_{z > hi}  exp(z - m*) <  target_mass
        # We want the largest valid logit theta_star with sum_{z >= theta_star} >= target_mass.
        lo = min_valid
        hi = m_star
        passes = 1
        pass2plus_tiles_read = 0

        for _ in range(64):
            # Two interior pivots (trisection of [lo, hi])
            p1 = lo + (hi - lo) / 3.0
            p2 = lo + 2.0 * (hi - lo) / 3.0

            s_ge_p1 = 0.0
            s_ge_p2 = 0.0
            # Track exact snapping logits inside (lo, hi) so we terminate in finite steps!
            max_lt_p1 = lo
            min_ge_p1 = hi
            max_lt_p2 = lo
            min_ge_p2 = hi
            any_strict_inside = False

            passes += 1
            for t in range(num_tiles):
                if tile_max[t] < lo:
                    continue
                pass2plus_tiles_read += 1
                s = t * block_size
                e = min(V, s + block_size)
                local_idx = np.arange(s, e, dtype=np.int64)
                is_valid = ((bitmask_words[local_idx >> 5] >> np.uint32(local_idx & 31)) & np.uint32(1)) != 0
                z_v = logits[s:e].astype(np.float64)[is_valid] * inv_temp

                ge_p1 = z_v >= p1
                ge_p2 = z_v >= p2
                if np.any(ge_p1):
                    z_p1 = z_v[ge_p1]
                    s_ge_p1 += float(np.sum(np.exp(z_p1 - m_star)))
                    mn = float(np.min(z_p1))
                    if mn < min_ge_p1:
                        min_ge_p1 = mn
                if np.any(ge_p2):
                    z_p2 = z_v[ge_p2]
                    s_ge_p2 += float(np.sum(np.exp(z_p2 - m_star)))
                    mn = float(np.min(z_p2))
                    if mn < min_ge_p2:
                        min_ge_p2 = mn

                in_lo_p1 = (z_v >= lo) & (z_v < p1)
                if np.any(in_lo_p1):
                    mx = float(np.max(z_v[in_lo_p1]))
                    if mx > max_lt_p1:
                        max_lt_p1 = mx
                in_lo_p2 = (z_v >= lo) & (z_v < p2)
                if np.any(in_lo_p2):
                    mx = float(np.max(z_v[in_lo_p2]))
                    if mx > max_lt_p2:
                        max_lt_p2 = mx

                if np.any((z_v > lo) & (z_v < hi)):
                    any_strict_inside = True

            if s_ge_p2 >= target_mass:
                lo = min_ge_p2
            elif s_ge_p1 >= target_mass:
                lo = min_ge_p1
                hi = max_lt_p2
            else:
                hi = max_lt_p1

            if lo >= hi or not any_strict_inside:
                # Final check: can theta_star be hi?
                break

        # Verify whether hi itself has sum_{z >= hi} >= target_mass
        if hi > lo:
            s_ge_hi = 0.0
            for t in range(num_tiles):
                if tile_max[t] < hi:
                    continue
                s = t * block_size
                e = min(V, s + block_size)
                local_idx = np.arange(s, e, dtype=np.int64)
                is_valid = ((bitmask_words[local_idx >> 5] >> np.uint32(local_idx & 31)) & np.uint32(1)) != 0
                z_v = logits[s:e].astype(np.float64)[is_valid] * inv_temp
                ge_hi = z_v >= hi
                if np.any(ge_hi):
                    s_ge_hi += float(np.sum(np.exp(z_v[ge_hi] - m_star)))
            theta_star = hi if s_ge_hi >= target_mass else lo
        else:
            theta_star = lo

    # Reconstruct exact filtered support and renormalized distribution for parity verification
    valid = unpack_bitmask(bitmask_words, V)
    z_all = logits.astype(np.float64) * inv_temp
    support_mask = valid & (z_all >= theta_star)
    q_tilde = np.zeros(V, dtype=np.float64)
    exp_sup = np.exp(z_all[support_mask] - m_star)
    filtered_mass = float(np.sum(exp_sup)) / z_sum
    q_tilde[support_mask] = exp_sup / float(np.sum(exp_sup))

    return DeterministicSimResult(
        theta_star=theta_star,
        support_mask=support_mask,
        filtered_mass=filtered_mass,
        q_tilde=q_tilde,
        passes=passes,
        pass1_tiles_read=pass1_tiles_read,
        pass2plus_tiles_read=pass2plus_tiles_read,
        num_tiles=num_tiles,
    )


# =============================================================================
# 3. Fused Pipelined Dual-Pivot Gumbel-Max Sampler (Exact Triton Kernel Twin)
# =============================================================================

@dataclass
class SamplerSimResult:
    token_id: int
    rounds_done: int
    early_exited_1pass: bool
    pass1_tiles_read: int
    pass2plus_tiles_read: int
    num_tiles: int


def fused_pipelined_dual_pivot_sample_sim(
    logits: np.ndarray,
    bitmask_words: np.ndarray,
    top_p: float,
    rng: np.random.Generator,
    temperature: float = 1.0,
    block_size: int = 1024,
    max_rounds: int = 32,
) -> SamplerSimResult:
    """
    Exact CPU functional twin of `_fused_mask_topp_kernel` in `fused_topp_mask_triton.py`.
    Tracks exact tile-level HBM reads for Pass 1 (bitmask early-out) and Pass 2+
    (tile_max pruning).
    """
    V = logits.shape[0]
    num_tiles = (V + block_size - 1) // block_size
    words_per_tile = block_size // 32
    inv_temp = 1.0 / float(temperature)

    # Pass 1: Fused bitmask early-out + online softmax + Gumbel-Max c0 + tile_max
    tile_max = np.full(num_tiles, -math.inf, dtype=np.float64)
    m_star = -math.inf
    z_sum = 0.0
    argmax_id = -1
    argmax_count = 0
    best_g = -math.inf
    cand_id = -1
    cand_logit = -math.inf
    pass1_tiles_read = 0

    for t in range(num_tiles):
        w_start = t * words_per_tile
        w_end = min(bitmask_words.shape[0], w_start + words_per_tile)
        if not np.any(bitmask_words[w_start:w_end]):
            continue

        pass1_tiles_read += 1
        s = t * block_size
        e = min(V, s + block_size)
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
        t_max_cnt = int(np.sum(is_tmax))
        if t_max > m_star:
            argmax_id = int(valid_local[np.flatnonzero(is_tmax)[0]])
            argmax_count = t_max_cnt
        elif t_max == m_star:
            argmax_count += t_max_cnt
        m_star = new_m

        # Independent Gumbel(0, 1) noise in registers
        u = rng.uniform(1e-12, 1.0 - 1e-12, size=z_v.size)
        g = -np.log(-np.log(u))
        g_score = z_v + g
        pos = int(np.argmax(g_score))
        if float(g_score[pos]) > best_g:
            best_g = float(g_score[pos])
            cand_id = int(valid_local[pos])
            cand_logit = float(z_v[pos])

    if m_star == -math.inf or z_sum <= 0.0:
        return SamplerSimResult(-1, 1, True, pass1_tiles_read, 0, num_tiles)

    # 1-Pass Early Exits (exact, tie-safe)
    if top_p >= 1.0:
        return SamplerSimResult(cand_id, 1, True, pass1_tiles_read, 0, num_tiles)
    if (1.0 / z_sum) >= top_p and argmax_count == 1:
        return SamplerSimResult(argmax_id, 1, True, pass1_tiles_read, 0, num_tiles)
    if cand_logit >= m_star:
        return SamplerSimResult(cand_id, 1, True, pass1_tiles_read, 0, num_tiles)

    # Pass 2+: Pipelined Dual-Pivot Rejection Verification + Tile-Max Pruning
    theta_p = cand_logit
    theta_h = m_star
    target_mass = top_p * z_sum
    rounds_done = 1
    pass2plus_tiles_read = 0

    for _ in range(1, max_rounds + 1):
        rounds_done += 1
        theta_q = 0.5 * (theta_p + theta_h)

        s_gt_p = 0.0
        s_gt_q = 0.0

        best_gp = -math.inf
        next_id_p = argmax_id
        next_logit_p = m_star

        best_gq = -math.inf
        next_id_q = argmax_id
        next_logit_q = m_star

        for t in range(num_tiles):
            if tile_max[t] <= theta_p:
                continue
            pass2plus_tiles_read += 1
            s = t * block_size
            e = min(V, s + block_size)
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
            g = -np.log(-np.log(u))
            gp = z_p + g
            pos_p = int(np.argmax(gp))
            if float(gp[pos_p]) > best_gp:
                best_gp = float(gp[pos_p])
                next_id_p = int(idx_p[pos_p])
                next_logit_p = float(z_p[pos_p])

            gt_q = z_p > theta_q
            if np.any(gt_q):
                s_gt_q += float(np.sum(exp_p[gt_q]))
                gq = gp[gt_q]
                idx_q = idx_p[gt_q]
                z_q = z_p[gt_q]
                pos_q = int(np.argmax(gq))
                if float(gq[pos_q]) > best_gq:
                    best_gq = float(gq[pos_q])
                    next_id_q = int(idx_q[pos_q])
                    next_logit_q = float(z_q[pos_q])

        if s_gt_p < target_mass:
            return SamplerSimResult(cand_id, rounds_done, False, pass1_tiles_read, pass2plus_tiles_read, num_tiles)

        if s_gt_q >= target_mass:
            cand_id = next_id_q
            theta_p = next_logit_q
        else:
            cand_id = next_id_p
            theta_p = next_logit_p
            theta_h = theta_q

        if theta_p >= m_star:
            return SamplerSimResult(cand_id, rounds_done, False, pass1_tiles_read, pass2plus_tiles_read, num_tiles)

    return SamplerSimResult(cand_id, rounds_done, False, pass1_tiles_read, pass2plus_tiles_read, num_tiles)


# =============================================================================
# 4. Verification Suites
# =============================================================================

def run_edge_case_tests() -> None:
    print("=== 1. Adversarial Edge-Case Verification ===")
    rng = np.random.default_rng(2026)

    # Case A: Exact 2-way tie at argmax with top_p=0.5 (tests tie-safe argmax_count!)
    V = 2048
    logits = np.full(V, -100.0, dtype=np.float64)
    logits[10] = 5.0
    logits[1500] = 5.0
    valid = np.zeros(V, dtype=bool)
    valid[[10, 1500, 500]] = True
    mask = pack_bitmask(valid)
    ref = fp64_reference_topp_mask(logits, mask, top_p=0.5)
    det = fused_dual_pivot_threshold_sim(logits, mask, top_p=0.5)
    assert np.array_equal(det.support_mask, ref.support_mask), "Case A support mismatch"
    assert abs(det.filtered_mass - ref.filtered_mass) < 1e-14
    tvd = 0.5 * float(np.sum(np.abs(det.q_tilde - ref.q_tilde)))
    assert tvd < 1e-14
    # Draw 4000 samples and verify both tied tokens get ~50% (not 100% token 10!)
    counts = {10: 0, 1500: 0}
    for _ in range(4000):
        res = fused_pipelined_dual_pivot_sample_sim(logits, mask, top_p=0.5, rng=rng)
        assert res.token_id in counts, f"Out-of-support token {res.token_id}"
        counts[res.token_id] += 1
    assert 0.45 < counts[10] / 4000.0 < 0.55, f"Tie-breaking bias detected: {counts}"
    print(f"  [PASS] Case A (2-way argmax tie, p=0.5): TVD={tvd:.2e}, empirical split={counts[10]}/{counts[1500]}")

    # Case B: 5-way tie straddling the tau* boundary
    logits = np.full(V, -50.0, dtype=np.float64)
    logits[0] = 3.0
    for idx in (100, 200, 300, 400, 500):
        logits[idx] = 2.0
    valid = np.ones(V, dtype=bool)
    mask = pack_bitmask(valid)
    ref = fp64_reference_topp_mask(logits, mask, top_p=0.6)
    det = fused_dual_pivot_threshold_sim(logits, mask, top_p=0.6)
    assert np.array_equal(det.support_mask, ref.support_mask), "Case B support mismatch"
    tvd = 0.5 * float(np.sum(np.abs(det.q_tilde - ref.q_tilde)))
    assert tvd < 1e-14
    for _ in range(200):
        res = fused_pipelined_dual_pivot_sample_sim(logits, mask, top_p=0.6, rng=rng)
        assert ref.support_mask[res.token_id], f"Case B out-of-support {res.token_id}"
    print(f"  [PASS] Case B (5-way boundary tie, p=0.6): |S_p|={int(np.sum(ref.support_mask))}, TVD={tvd:.2e}")

    # Case C: Single valid token (sparsity = 99.95%)
    valid = np.zeros(V, dtype=bool)
    valid[1337] = True
    mask = pack_bitmask(valid)
    logits = rng.normal(0.0, 3.0, size=V)
    ref = fp64_reference_topp_mask(logits, mask, top_p=0.9)
    det = fused_dual_pivot_threshold_sim(logits, mask, top_p=0.9)
    res = fused_pipelined_dual_pivot_sample_sim(logits, mask, top_p=0.9, rng=rng)
    assert np.array_equal(det.support_mask, ref.support_mask)
    assert res.token_id == 1337 and res.rounds_done == 1 and res.early_exited_1pass
    print(f"  [PASS] Case C (single valid token): token={res.token_id}, rounds={res.rounds_done}, tiles_read={res.pass1_tiles_read}/{res.num_tiles}")

    # Case D: All-masked fail-safe (|A| = 0)
    mask_empty = pack_bitmask(np.zeros(V, dtype=bool))
    res = fused_pipelined_dual_pivot_sample_sim(logits, mask_empty, top_p=0.9, rng=rng)
    assert res.token_id == -1 and res.pass1_tiles_read == 0
    print(f"  [PASS] Case D (all-masked fail-safe): token={res.token_id}, pass1_tiles_read={res.pass1_tiles_read}")

    # Case E: Extreme logit magnitudes (+/-500) + temperature=0.7
    logits_ext = rng.uniform(-500.0, 500.0, size=V)
    valid_ext, mask_ext = make_bitmask(V, 0.9, rng, "clustered")
    ref = fp64_reference_topp_mask(logits_ext, mask_ext, top_p=0.9, temperature=0.7)
    det = fused_dual_pivot_threshold_sim(logits_ext, mask_ext, top_p=0.9, temperature=0.7)
    assert np.array_equal(det.support_mask, ref.support_mask)
    tvd = 0.5 * float(np.sum(np.abs(det.q_tilde - ref.q_tilde)))
    assert tvd < 1e-14
    res = fused_pipelined_dual_pivot_sample_sim(logits_ext, mask_ext, top_p=0.9, rng=rng, temperature=0.7)
    assert ref.support_mask[res.token_id]
    print(f"  [PASS] Case E (extreme logits +/-500, T=0.7): TVD={tvd:.2e}, sampled in S_p")

    # Case F: Uniform flat logits (all equal, p=0.5)
    logits_flat = np.full(V, 1.25, dtype=np.float64)
    valid_f, mask_f = make_bitmask(V, 0.5, rng, "uniform")
    ref = fp64_reference_topp_mask(logits_flat, mask_f, top_p=0.5)
    det = fused_dual_pivot_threshold_sim(logits_flat, mask_f, top_p=0.5)
    assert np.array_equal(det.support_mask, ref.support_mask)
    tvd = 0.5 * float(np.sum(np.abs(det.q_tilde - ref.q_tilde)))
    assert tvd < 1e-14
    res = fused_pipelined_dual_pivot_sample_sim(logits_flat, mask_f, top_p=0.5, rng=rng)
    assert ref.support_mask[res.token_id] and res.rounds_done == 1
    print(f"  [PASS] Case F (all-equal flat logits, p=0.5): TVD={tvd:.2e}, rounds={res.rounds_done}")


def run_monte_carlo_tvd_test() -> Dict[str, float]:
    print("\n=== 2. Monte Carlo Exact Distribution Parity (Chi-Squared & TVD) ===")
    rng = np.random.default_rng(777)
    V = 1024
    # Construct a non-trivial distribution with ~12 tokens in S_p for p=0.9
    logits = rng.normal(-5.0, 1.0, size=V)
    hot = np.array([3, 17, 42, 88, 129, 255, 311, 404, 512, 600, 777, 900])
    logits[hot] = np.array([4.2, 3.9, 3.5, 3.2, 2.9, 2.6, 2.4, 2.1, 1.9, 1.7, 1.5, 1.2])
    valid = np.zeros(V, dtype=bool)
    valid[hot] = True
    # Also allow 200 tail tokens so rejection sampling genuinely rejects out-of-nucleus draws
    tail = rng.choice(np.setdiff1d(np.arange(V), hot), size=200, replace=False)
    valid[tail] = True
    mask = pack_bitmask(valid)

    ref = fp64_reference_topp_mask(logits, mask, top_p=0.85)
    sup_idx = np.flatnonzero(ref.support_mask)
    q_exact = ref.q_tilde[sup_idx]

    N_draws = 50_000
    counts = np.zeros(V, dtype=np.int64)
    total_rounds = 0
    for _ in range(N_draws):
        res = fused_pipelined_dual_pivot_sample_sim(logits, mask, top_p=0.85, rng=rng, block_size=256)
        assert ref.support_mask[res.token_id], f"Sampled token {res.token_id} not in S_p!"
        counts[res.token_id] += 1
        total_rounds += res.rounds_done

    emp_q = counts[sup_idx] / float(N_draws)
    emp_tvd = 0.5 * float(np.sum(np.abs(emp_q - q_exact)))
    # Expected finite-sample TVD of an EXACT multinomial sampler: sum_i sqrt(q_i(1-q_i) / (2*pi*N))
    expected_finite_tvd = float(np.sum(np.sqrt(q_exact * (1.0 - q_exact) / (2.0 * math.pi * N_draws))))
    # Pearson chi-squared statistic
    expected_counts = N_draws * q_exact
    chi2_stat = float(np.sum((counts[sup_idx] - expected_counts) ** 2 / expected_counts))
    dof = len(sup_idx) - 1
    # Normal approx z-score for chi2(dof): (chi2 - dof) / sqrt(2 * dof)
    chi2_z = (chi2_stat - dof) / math.sqrt(2.0 * max(dof, 1))
    assert abs(chi2_z) < 3.5, f"Distribution mismatch! chi2={chi2_stat:.2f}, dof={dof}, z={chi2_z:.2f}"

    print(
        f"  [PASS] N={N_draws:,} draws, |S_p|={len(sup_idx)}, "
        f"empirical TVD={emp_tvd:.5f} (exact finite-sample floor={expected_finite_tvd:.5f}), "
        f"chi2={chi2_stat:.2f} (dof={dof}, z={chi2_z:+.2f}), avg_rounds={total_rounds/N_draws:.2f}"
    )
    return {
        "n_draws": N_draws,
        "nucleus_size": len(sup_idx),
        "empirical_tvd": emp_tvd,
        "expected_finite_sample_tvd": expected_finite_tvd,
        "chi2_stat": chi2_stat,
        "chi2_dof": dof,
        "chi2_z": chi2_z,
        "avg_rounds": total_rounds / N_draws,
    }


def run_full_matrix_benchmark() -> List[Dict]:
    print("\n=== 3. Full Test Matrix: Exactness Parity & Simulated HBM Traffic ===")
    rng = np.random.default_rng(12345)

    vocab_sizes = [32768, 131072, 262144]
    top_p_values = [0.5, 0.9, 0.99]
    sparsities = [0.01, 0.50, 0.90, 0.99]  # fraction masked out
    patterns = ["clustered", "uniform"]
    n_trials_sampler = 15  # 15 independent draws/instances per (V, p, sparsity, pattern)

    results = []
    max_tvd_global = 0.0
    max_mass_err_global = 0.0
    total_parity_checks = 0
    total_sampler_checks = 0

    header = (
        f"{'V':>7} | {'p':>4} | {'Spar':>4} | {'Pattern':>9} | {'Exact':>5} | "
        f"{'Rnds':>4} | {'1P%':>4} | {'P1Rd%':>5} | {'P2+Rd%':>6} | "
        f"{'UnfKB':>7} | {'FusKB':>7} | {'Save':>5}"
    )
    print(header)
    print("-" * len(header))

    for V in vocab_sizes:
        for top_p in top_p_values:
            for sparsity in sparsities:
                for pattern in patterns:
                    # 1. Exact deterministic parity check against FP64 reference
                    logits = make_llm_logits(V, rng, regime="peaked")
                    _, mask = make_bitmask(V, sparsity, rng, pattern=pattern)

                    ref = fp64_reference_topp_mask(logits, mask, top_p=top_p)
                    det = fused_dual_pivot_threshold_sim(logits, mask, top_p=top_p, block_size=1024)

                    assert np.array_equal(det.support_mask, ref.support_mask), (
                        f"Support mismatch at V={V}, p={top_p}, sp={sparsity}, pat={pattern}"
                    )
                    mass_err = abs(det.filtered_mass - ref.filtered_mass)
                    tvd = 0.5 * float(np.sum(np.abs(det.q_tilde - ref.q_tilde)))
                    assert mass_err < 1e-12, f"Mass err {mass_err}"
                    assert tvd < 1e-12, f"TVD err {tvd}"
                    max_tvd_global = max(max_tvd_global, tvd)
                    max_mass_err_global = max(max_mass_err_global, mass_err)
                    total_parity_checks += 1

                    # 2. Multi-trial sampler telemetry & containment verification
                    rounds_list = []
                    early_1p = 0
                    p1_read_fracs = []
                    p2_read_fracs = []

                    for trial in range(n_trials_sampler):
                        if trial > 0:
                            logits_t = make_llm_logits(V, rng, regime="peaked")
                            _, mask_t = make_bitmask(V, sparsity, rng, pattern=pattern)
                            ref_t = fp64_reference_topp_mask(logits_t, mask_t, top_p=top_p)
                        else:
                            logits_t, mask_t, ref_t = logits, mask, ref

                        sres = fused_pipelined_dual_pivot_sample_sim(
                            logits_t, mask_t, top_p=top_p, rng=rng, block_size=1024
                        )
                        assert ref_t.support_mask[sres.token_id], (
                            f"Sampled out-of-nucleus token at V={V}, p={top_p}, sp={sparsity}"
                        )
                        total_sampler_checks += 1
                        rounds_list.append(sres.rounds_done)
                        if sres.early_exited_1pass:
                            early_1p += 1
                        p1_read_fracs.append(sres.pass1_tiles_read / sres.num_tiles)
                        p2_read_fracs.append(sres.pass2plus_tiles_read / sres.num_tiles)

                    avg_rounds = float(np.mean(rounds_list))
                    max_rounds = int(np.max(rounds_list))
                    early_pct = 100.0 * early_1p / n_trials_sampler
                    avg_p1_frac = float(np.mean(p1_read_fracs))
                    avg_p2_frac = float(np.mean(p2_read_fracs))

                    # Analytical HBM traffic (BF16 logits: dtype_bytes=2)
                    hbm = estimate_hbm_traffic(
                        vocab_size=V,
                        dtype_bytes=2,
                        avg_pass1_tile_read_frac=avg_p1_frac,
                        avg_pass2plus_tile_read_frac=avg_p2_frac,
                        avg_extra_passes=max(0.0, avg_rounds - 1.0),
                    )
                    # Also compute FP32 logit HBM traffic
                    hbm_fp32 = estimate_hbm_traffic(
                        vocab_size=V,
                        dtype_bytes=4,
                        avg_pass1_tile_read_frac=avg_p1_frac,
                        avg_pass2plus_tile_read_frac=avg_p2_frac,
                        avg_extra_passes=max(0.0, avg_rounds - 1.0),
                    )

                    row = {
                        "V": V,
                        "top_p": top_p,
                        "sparsity": sparsity,
                        "pattern": pattern,
                        "tvd_fp64": tvd,
                        "mass_err_fp64": mass_err,
                        "avg_rounds": avg_rounds,
                        "max_rounds": max_rounds,
                        "early_1pass_pct": early_pct,
                        "pass1_tile_read_frac": avg_p1_frac,
                        "pass2plus_tile_read_frac": avg_p2_frac,
                        "bf16_unfused_full_kb": hbm.unfused_full_bytes / 1024.0,
                        "bf16_unfused_semi_kb": hbm.unfused_semi_fused_bytes / 1024.0,
                        "bf16_fused_noskip_kb": hbm.fused_no_skip_bytes / 1024.0,
                        "bf16_fused_skip_kb": hbm.fused_with_skip_bytes / 1024.0,
                        "bf16_speedup_vs_full": hbm.reduction_vs_full,
                        "bf16_speedup_vs_semi": hbm.reduction_vs_semi,
                        "fp32_speedup_vs_full": hbm_fp32.reduction_vs_full,
                        "fp32_speedup_vs_semi": hbm_fp32.reduction_vs_semi,
                    }
                    results.append(row)

                    print(
                        f"{V:>7d} | {top_p:>4.2f} | {int(sparsity*100):>3d}% | {pattern:>9} |  PASS | "
                        f"{avg_rounds:>4.2f} | {early_pct:>3.0f}% | {avg_p1_frac*100:>4.1f}% | {avg_p2_frac*100:>5.1f}% | "
                        f"{hbm.unfused_full_bytes/1024:>7.1f} | {hbm.fused_with_skip_bytes/1024:>7.1f} | "
                        f"{hbm.reduction_vs_full:>4.2f}x"
                    )

    print(
        f"\n[ALL PASSED] {total_parity_checks} deterministic FP64 parity checks "
        f"(max TVD={max_tvd_global:.2e}, max mass err={max_mass_err_global:.2e}) and "
        f"{total_sampler_checks} stochastic sampler containment checks."
    )
    return results


def run_flat_stress_test() -> Dict[str, float]:
    print("\n=== 4. High-Entropy Flat Logit Stress Test (Worst-Case Rejection Rounds) ===")
    rng = np.random.default_rng(999)
    V = 131072
    stress = {}
    for top_p in (0.5, 0.9, 0.99):
        rounds = []
        p2_fracs = []
        for _ in range(30):
            logits = make_llm_logits(V, rng, regime="flat")
            _, mask = make_bitmask(V, 0.50, rng, pattern="uniform")
            ref = fp64_reference_topp_mask(logits, mask, top_p=top_p)
            res = fused_pipelined_dual_pivot_sample_sim(logits, mask, top_p=top_p, rng=rng, block_size=1024)
            assert ref.support_mask[res.token_id]
            rounds.append(res.rounds_done)
            p2_fracs.append(res.pass2plus_tiles_read / res.num_tiles)
        avg_r = float(np.mean(rounds))
        max_r = int(np.max(rounds))
        avg_p2 = float(np.mean(p2_fracs))
        hbm = estimate_hbm_traffic(
            vocab_size=V,
            dtype_bytes=2,
            avg_pass1_tile_read_frac=1.0,
            avg_pass2plus_tile_read_frac=avg_p2,
            avg_extra_passes=max(0.0, avg_r - 1.0),
        )
        stress[f"p={top_p}"] = {
            "avg_rounds": avg_r,
            "max_rounds": max_r,
            "avg_pass2plus_tile_read_frac": avg_p2,
            "bf16_speedup_vs_full": hbm.reduction_vs_full,
        }
        print(
            f"  Flat V={V}, p={top_p:>4.2f}, 50% uniform mask: "
            f"avg_rounds={avg_r:.2f}, max_rounds={max_r}, "
            f"Pass2+ tile reads={avg_p2*100:.1f}%, BF16 HBM speedup vs full={hbm.reduction_vs_full:.2f}x"
        )
    return stress


def run_roofline_latency_projection(matrix: List[Dict]) -> List[Dict]:
    print("\n=== 5. Projected GPU Roofline Latency (From Measured Matrix HBM Bytes, V=128K, BF16, p=0.9) ===")
    rows = []
    for sp in (0.90, 0.99):
        rec = next(r for r in matrix if r["V"] == 131072 and r["top_p"] == 0.9 and r["sparsity"] == sp and r["pattern"] == "clustered")
        unf_bytes = rec["bf16_unfused_full_kb"] * 1024.0
        fus_bytes = rec["bf16_fused_skip_kb"] * 1024.0
        print(f"  -- Sparsity={int(sp*100)}% clustered (Unfused={rec['bf16_unfused_full_kb']:.1f} KB/row, Fused={rec['bf16_fused_skip_kb']:.1f} KB/row, {rec['bf16_speedup_vs_full']:.2f}x HBM cut) --")
        for gpu_name, bw in (("H100 SXM5", 3.35), ("RTX 4090", 1.008)):
            for B in (1, 8, 32, 64):
                t_unf = project_gpu_latency_us(unf_bytes, B, bw, num_kernel_launches=3, launch_overhead_us=4.0)
                t_fus = project_gpu_latency_us(fus_bytes, B, bw, num_kernel_launches=1, launch_overhead_us=4.0)
                speedup = t_unf / t_fus
                lat_cut_pct = (1.0 - t_fus / t_unf) * 100.0
                rows.append({
                    "sparsity": sp,
                    "gpu": gpu_name,
                    "batch_size": B,
                    "unfused_us": t_unf,
                    "fused_us": t_fus,
                    "speedup": speedup,
                    "latency_reduction_pct": lat_cut_pct,
                })
                print(
                    f"  {gpu_name:>9} | B={B:>2d} | Unfused={t_unf:>6.2f} us | "
                    f"Fused={t_fus:>5.2f} us | {speedup:.2f}x (-{lat_cut_pct:.1f}%)"
                )
    return rows


def main() -> None:
    t0 = time.perf_counter()
    run_edge_case_tests()
    mc = run_monte_carlo_tvd_test()
    matrix = run_full_matrix_benchmark()
    stress = run_flat_stress_test()
    roofline = run_roofline_latency_projection(matrix)
    elapsed = time.perf_counter() - t0

    out_path = Path(__file__).parent / "benchmark_results.json"
    with out_path.open("w") as f:
        json.dump(
            {
                "elapsed_sec": elapsed,
                "monte_carlo": mc,
                "matrix": matrix,
                "flat_stress": stress,
                "roofline": roofline,
            },
            f,
            indent=2,
        )
    print(f"\nSaved full benchmark results to {out_path.name} in {elapsed:.2f}s.")


if __name__ == "__main__":
    main()
