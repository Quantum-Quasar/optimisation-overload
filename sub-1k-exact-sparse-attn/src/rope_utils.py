"""
RoPE rotation utilities, Dirichlet phase-cancellation analysis, and deterministic
multi-needle / RoPE-adversarial benchmark generators for sub-1k-exact-sparse-attn.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple
import numpy as np


def build_rope_cos_sin(L: int, d: int, base: float = 10000.0) -> Tuple[np.ndarray, np.ndarray]:
    """Build exact FP64 RoPE cos/sin tables of shape (L, d // 2)."""
    if d % 2 != 0:
        raise ValueError(f"Head dimension d must be even, got {d}")
    inv_freq = 1.0 / (base ** (np.arange(0, d, 2, dtype=np.float64) / float(d)))
    positions = np.arange(L, dtype=np.float64)
    angles = np.outer(positions, inv_freq)  # (L, d // 2)
    return np.cos(angles), np.sin(angles)


def apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Apply exact 2D rotary position embedding to x of shape (L, d)."""
    x_even = x[:, 0::2]
    x_odd = x[:, 1::2]
    out = np.empty_like(x, dtype=np.float64)
    out[:, 0::2] = x_even * cos - x_odd * sin
    out[:, 1::2] = x_even * sin + x_odd * cos
    return out


def dirichlet_attenuation(block_size: int, theta: float) -> float:
    """Exact Dirichlet kernel attenuation |sin(B*theta/2) / (B*sin(theta/2))|."""
    half = 0.5 * theta
    denom = block_size * abs(math.sin(half))
    if denom < 1e-12:
        return 1.0
    return abs(math.sin(0.5 * block_size * theta)) / denom


def compute_band_slices(d: int, n_bands: int = 8) -> Tuple[Tuple[int, int], ...]:
    """Partition even head dimension d into n_bands contiguous groups of 2D RoPE pairs."""
    if d % 2 != 0:
        raise ValueError(f"d must be even, got {d}")
    n_pairs = d // 2
    n_bands = max(1, min(n_bands, n_pairs))
    edges = np.linspace(0, n_pairs, n_bands + 1, dtype=int)
    slices = []
    for i in range(n_bands):
        p0, p1 = int(edges[i]), int(edges[i + 1])
        if p1 > p0:
            slices.append((2 * p0, 2 * p1))
    return tuple(slices)


def generate_multi_needle_rope_instance(
    L: int = 512,
    d: int = 64,
    beta: float = 8.0,
    num_needles: int = 1,
    block_size: int = 64,
    seed: int = 42,
    high_freq_rope_adversarial: bool = False,
) -> Dict[str, object]:
    """Generate a realistic clustered KV cache with RoPE and distant 1- or K-needle retrieval.

    Design:
      - Background keys/queries form smooth topic clusters (clustered KV manifold) rotated by RoPE,
        with intra-block variance small enough that far-field multipole/low-rank summaries are
        accurate, while RoPE rotates high-frequency pairs rapidly across each 64-token block.
      - For queries in the final query tile (indices [L - block_size, L)), `num_needles` distant
        needle keys are planted in distinct earlier blocks (outside the local causal window).
      - Each needle key k_needle is aligned with the RoPE-rotated query q_i so that its logit
        reaches `beta * sqrt(d)` (after 1/sqrt(d) scaling -> logit ~ beta), creating sharp
        low-entropy spikes across beta in {1, 4, 8, 12}.
      - When `high_freq_rope_adversarial=True`, needle energy is concentrated in the high-frequency
        RoPE dimensions (first quarter of pairs) and background keys in the needle's block have
        nearly opposite phase so mean-pooling cancels the needle signal completely.
    """
    rng = np.random.default_rng(seed)
    n_blocks = L // block_size
    if n_blocks < 4:
        raise ValueError(f"L={L} must contain at least 4 blocks of size {block_size}")

    cos, sin = build_rope_cos_sin(L, d)

    # Smooth clustered background in pre-RoPE space
    n_clusters = max(4, n_blocks // 2)
    centers_k = rng.normal(0.0, 1.0, size=(n_clusters, d))
    centers_k /= np.linalg.norm(centers_k, axis=-1, keepdims=True)
    centers_v = rng.normal(0.0, 1.0, size=(n_clusters, d))

    K_raw = np.zeros((L, d), dtype=np.float64)
    V = np.zeros((L, d), dtype=np.float64)
    Q_raw = np.zeros((L, d), dtype=np.float64)

    for b in range(n_blocks):
        c_idx = b % n_clusters
        s0, s1 = b * block_size, (b + 1) * block_size
        # Tightly clustered semantic keys within each block
        K_raw[s0:s1] = centers_k[c_idx] + rng.normal(0.0, 0.06, size=(block_size, d))
        V[s0:s1] = centers_v[c_idx] + rng.normal(0.0, 0.08, size=(block_size, d))
        q_cluster = (b + 1) % n_clusters
        Q_raw[s0:s1] = centers_k[q_cluster] + rng.normal(0.0, 0.06, size=(block_size, d))

    # Normalize pre-RoPE background vectors to unit norm
    K_raw /= np.linalg.norm(K_raw, axis=-1, keepdims=True)
    Q_raw /= np.linalg.norm(Q_raw, axis=-1, keepdims=True)

    # Apply RoPE to background Q and K
    Q = apply_rope(Q_raw, cos, sin)
    K = apply_rope(K_raw, cos, sin)

    # Scale Q so background logits have well-controlled magnitude ~ O(1) while needles scale with beta
    # Actually scale Q by sqrt(beta_bg) where background scale is 1.0 and needle norm scales with beta
    # Better: keep Q unit-norm, scale all logits by `beta` (exact softmax temperature beta/sqrt(d)),
    # OR equivalently scale Q by `beta` and use standard 1/sqrt(d) scaling!
    # Scaling Q by sqrt(d) * 0.25? Let's match subquadratic-kernel-attn convention:
    # In exact softmax(Q K^T / sqrt(d)), if ||q|| = ||k|| = 1, max dot product is 1 -> logit = 1/sqrt(d).
    # To achieve logit scale `beta` (e.g. beta in {1, 4, 8, 12}), set ||q||_2 = sqrt(beta * sqrt(d))
    # or multiply logits by beta directly (i.e. Q_scaled = Q * sqrt(beta) * d**0.25, K_scaled = K * sqrt(beta) * d**0.25).
    # Wait: keeping K unit-norm (so background dot product <q, k>/sqrt(d) ~ O(0.2*beta)) and setting
    # needle alignment <q, k_needle>/sqrt(d) = beta makes beta directly the exact softmax inverse temperature!
    scale_q = math.sqrt(float(d)) * 0.35
    Q_eff = Q * scale_q
    K_eff = K.copy()

    # Select distinct distant blocks (excluding the last block so all needles are out-of-window)
    candidate_blocks = list(range(0, n_blocks - 2))
    step = max(1, len(candidate_blocks) // max(1, num_needles))
    needle_blocks = [candidate_blocks[(i * step) % len(candidate_blocks)] for i in range(num_needles)]
    # Ensure strictly distinct blocks
    needle_blocks = sorted(list(dict.fromkeys(needle_blocks)))
    while len(needle_blocks) < num_needles:
        for b in candidate_blocks:
            if b not in needle_blocks:
                needle_blocks.append(b)
                if len(needle_blocks) == num_needles:
                    break

    # Plant needles in the chosen distant blocks, targeted by queries in the last block
    query_start = (n_blocks - 1) * block_size
    needle_positions = []
    needle_query_indices = list(range(query_start, L))
    # All queries in the last block (or evenly assigned subsets for multi-needle) attend strongly to needles
    # To test simultaneous multi-needle retrieval per query, every query in the last tile shares
    # a component aligned with all K needles (or each query retrieves all K needles simultaneously).
    target_q_dir = Q_eff[query_start:L].mean(axis=0)
    target_q_norm = np.linalg.norm(target_q_dir)
    if target_q_norm < 1e-9:
        target_q_dir = np.ones(d, dtype=np.float64)
        target_q_norm = np.linalg.norm(target_q_dir)
    target_q_unit = target_q_dir / target_q_norm

    if high_freq_rope_adversarial:
        # Concentrate query needle direction in high-frequency RoPE pairs (dims 0..d//4)
        hf_mask = np.zeros(d, dtype=np.float64)
        hf_end = max(4, (d // 4) - ((d // 4) % 2))
        hf_mask[:hf_end] = 1.0
        hf_dir = rng.normal(0.0, 1.0, size=(d,)) * hf_mask
        hf_dir /= np.linalg.norm(hf_dir)
        # Set last-block queries to have strong high-frequency component
        Q_eff[query_start:L] = (0.25 * Q[query_start:L] + 0.95 * hf_dir[None, :]) * math.sqrt(float(d))
        target_q_unit = hf_dir

    # Align each planted needle key so <q, k_needle> / sqrt(d) >= beta
    # Using orthogonal-ish needle value vectors so missing any needle causes large L2 & recall drop
    needle_values = np.zeros((num_needles, d), dtype=np.float64)
    for idx, b in enumerate(needle_blocks):
        pos = b * block_size + (block_size // 2) + (idx % 5)
        needle_positions.append(pos)
        # Key direction aligned with target_q_unit, scaled so logit ~ beta
        # Since ||Q_eff[i]|| ~ scale_q (or sqrt(d) in adversarial), compute exact scale needed
        mean_q_proj = float(np.mean(Q_eff[query_start:L] @ target_q_unit))
        desired_dot = beta * math.sqrt(float(d))
        k_scale = desired_dot / max(mean_q_proj, 1e-6)
        K_eff[pos] = target_q_unit * k_scale

        if high_freq_rope_adversarial:
            # Make surrounding keys in the same block oscillate in high-freq RoPE so block mean ~ 0
            s0, s1 = b * block_size, (b + 1) * block_size
            hf_end = max(4, (d // 4) - ((d // 4) % 2))
            # Counter-phase partner right next to needle cancels needle in block mean!
            partner = pos - 1 if pos > s0 else pos + 1
            K_eff[partner] = -K_eff[pos]
            # Zero out low-freq mean in that block so mean-pool sees near-zero score
            K_eff[s0:s1, hf_end:] *= 0.15

        # Distinct high-signal value vector for each needle
        nv = rng.normal(0.0, 1.0, size=(d,))
        nv /= np.linalg.norm(nv)
        nv *= 5.0
        V[pos] = nv
        needle_values[idx] = nv

    return {
        "Q": Q_eff,
        "K": K_eff,
        "V": V,
        "L": L,
        "d": d,
        "beta": beta,
        "block_size": block_size,
        "needle_positions": needle_positions,
        "needle_blocks": needle_blocks,
        "needle_query_indices": needle_query_indices,
        "needle_values": needle_values,
    }
