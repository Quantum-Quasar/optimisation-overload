"""
Pathway A: Adversarial Long-Context Attention Stress Harness.

Generates realistic LLM KV-cache tensors and multi-regime query workloads modeling:
1. Persistent per-channel Key outliers (KIVI / KVQuant phenomenon)
2. Per-token Value norm variance (heavy-tailed token magnitudes)
3. Attention sinks at positions 0..n_sink-1
4. Cross-layer subspace alignment across adjacent layers (for xKV evaluation)
5. Buried Needle-in-a-Haystack (NIAH) tokens & multi-turn topic-shift clusters
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax."""
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / np.sum(e, axis=axis, keepdims=True)


def exact_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    indices: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute scaled dot-product attention for a single query vector q (d,)
    against K (N, d) and V (N, d), optionally restricted to token `indices`.

    Returns:
        out: (d,) attention output vector
        weights: (M,) softmax weights over selected keys
        logits: (M,) pre-softmax scaled logits
    """
    if indices is not None:
        k_sel = k[indices]
        v_sel = v[indices]
    else:
        k_sel = k
        v_sel = v
    d = q.shape[-1]
    logits = (k_sel @ q) / np.sqrt(d)
    weights = softmax(logits, axis=-1)
    out = weights @ v_sel
    return out, weights, logits


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def rel_l2_error(approx: np.ndarray, exact: np.ndarray) -> float:
    denom = float(np.linalg.norm(exact))
    if denom == 0.0:
        return float(np.linalg.norm(approx))
    return float(np.linalg.norm(approx - exact) / denom)


@dataclass
class KVConfig:
    seq_len: int = 8192
    head_dim: int = 128
    n_sink: int = 4
    n_outlier_channels: int = 6
    outlier_scale: float = 18.0
    outlier_bias: float = 14.0
    value_token_sigma: float = 0.85  # lognormal sigma for per-token V variance
    needle_len: int = 8
    needle_depth: float = 0.42       # buried ~42% into context
    topic_a_range: Tuple[float, float] = (0.12, 0.22)
    topic_b_range: Tuple[float, float] = (0.58, 0.68)
    local_window: int = 128
    obs_window: int = 32
    seed: int = 42


@dataclass
class StressContext:
    """Single-head long-context KV cache with planted ground-truth regimes."""
    K: np.ndarray                     # (N, d) float32
    V: np.ndarray                     # (N, d) float32
    config: KVConfig
    outlier_channels: np.ndarray      # (n_outlier_channels,)
    sink_indices: np.ndarray          # (n_sink,)
    needle_indices: np.ndarray        # (needle_len,)
    needle_value_proto: np.ndarray    # (d,) ground-truth needle value signature
    distractor_value_protos: np.ndarray  # (num_distractors, d) for passkey decoding
    topic_a_indices: np.ndarray       # indices of Topic A tokens
    topic_b_indices: np.ndarray       # indices of Topic B tokens
    # Queries & prefill history
    obs_queries: np.ndarray           # (obs_window, d) queries from last prompt tokens (for SnapKV)
    turn1_queries: np.ndarray         # (T1, d) earlier decode queries (for H2O cumulative scores)
    q_local: np.ndarray               # (d,) local-decay query
    q_niah: np.ndarray                # (d,) buried needle retrieval query
    q_topic_shift: np.ndarray         # (d,) Turn-2 topic-shift query targeting Topic B
    passkey_queries: np.ndarray       # (needle_len, d) queries for multi-digit exact passkey copying
    passkey_true_digits: np.ndarray   # (needle_len,) ground-truth digit IDs 0..9
    digit_codebook: np.ndarray        # (10, d) orthogonal value prototypes for digits 0..9


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / (n + 1e-12)


def generate_stress_context(cfg: KVConfig) -> StressContext:
    """
    Synthesize a realistic single-head LLM KV cache exhibiting:
    - Persistent per-channel Key outliers (large DC bias + high variance on fixed channels)
    - Per-token Value norm variance (log-normal token scales, uniform across channels)
    - Attention sinks at positions 0..n_sink-1
    - Buried NIAH passkey tokens (distinct semantic subspace, low prior attention)
    - Two disjoint topic clusters (Topic A active in Turn 1 / obs window, Topic B dormant until Turn 2)
    """
    rng = np.random.default_rng(cfg.seed)
    N, d = cfg.seq_len, cfg.head_dim

    # 1. Base haystack Keys & Values
    K = rng.normal(0.0, 0.85, size=(N, d)).astype(np.float32)
    # Slow local drift in Keys so adjacent tokens have mild semantic correlation
    drift = np.cumsum(rng.normal(0.0, 0.015, size=(N, d)), axis=0)
    drift -= np.mean(drift, axis=0, keepdims=True)
    K += (0.25 * drift / (np.std(drift) + 1e-6)).astype(np.float32)

    # Base Values with strong per-token norm variance (uniform across channels within a token)
    V_raw = rng.normal(0.0, 0.7, size=(N, d)).astype(np.float32)
    token_scales = rng.lognormal(mean=0.0, sigma=cfg.value_token_sigma, size=(N, 1)).astype(np.float32)
    # Clip extreme tails to realistic LLM range [0.2, 12.0]
    token_scales = np.clip(token_scales, 0.2, 12.0)
    V = V_raw * token_scales

    # 2. Reserve clean semantic subspaces (non-outlier channels) for sinks, needle, topics, local
    outlier_channels = rng.choice(d, size=cfg.n_outlier_channels, replace=False)
    outlier_channels.sort()
    clean_mask = np.ones(d, dtype=bool)
    clean_mask[outlier_channels] = False
    clean_idx = np.where(clean_mask)[0]

    # Build orthonormal basis vectors in the clean subspace
    rand_mat = rng.normal(0.0, 1.0, size=(len(clean_idx), 24))
    Q_orth, _ = np.linalg.qr(rand_mat)

    def embed_clean(vec_clean: np.ndarray) -> np.ndarray:
        full = np.zeros(d, dtype=np.float32)
        full[clean_idx] = vec_clean.astype(np.float32)
        return full

    u_sink = embed_clean(Q_orth[:, 0])
    u_local = embed_clean(Q_orth[:, 1])
    u_topic_a = embed_clean(Q_orth[:, 2])
    u_topic_b = embed_clean(Q_orth[:, 3])
    u_needle_base = embed_clean(Q_orth[:, 4])
    # Per-digit key offsets for 8-digit passkey copying
    u_digit_pos = [embed_clean(Q_orth[:, 5 + i]) for i in range(min(cfg.needle_len, 10))]
    # Digit codebook for Value payloads (10 orthogonal unit vectors in clean subspace)
    digit_codebook = np.stack([embed_clean(Q_orth[:, 14 + i]) for i in range(10)], axis=0)

    # 3. Inject persistent per-channel Key outliers across ALL tokens
    signs = rng.choice([-1.0, 1.0], size=cfg.n_outlier_channels).astype(np.float32)
    for idx_c, ch in enumerate(outlier_channels):
        # Persistent channel bias + smaller within-channel token variation
        K[:, ch] = (
            signs[idx_c] * cfg.outlier_bias
            + rng.normal(0.0, cfg.outlier_scale * 0.18, size=N).astype(np.float32)
        )

    # 4. Inject Attention Sinks (positions 0..n_sink-1)
    sink_indices = np.arange(cfg.n_sink, dtype=np.int64)
    for s in sink_indices:
        K[s] += 8.5 * u_sink + rng.normal(0.0, 0.15, size=d).astype(np.float32)
        # Sinks carry low-norm stabilizing values
        V[s] = 0.35 * _unit(rng.normal(0.0, 1.0, size=d)).astype(np.float32)

    # 5. Inject Local Window semantic alignment (last `local_window` tokens)
    local_start = N - cfg.local_window
    for pos in range(local_start, N):
        recency = (pos - local_start) / max(cfg.local_window - 1, 1)
        K[pos] += (4.5 + 3.0 * recency) * u_local

    # 6. Inject Topic A (active in Turn 1 & observation window) and Topic B (dormant until Turn 2)
    ta_start, ta_end = int(cfg.topic_a_range[0] * N), int(cfg.topic_a_range[1] * N)
    tb_start, tb_end = int(cfg.topic_b_range[0] * N), int(cfg.topic_b_range[1] * N)
    # Sparse 48 anchor tokens within each topic band
    topic_a_indices = np.sort(rng.choice(np.arange(ta_start, ta_end), size=48, replace=False))
    topic_b_indices = np.sort(rng.choice(np.arange(tb_start, tb_end), size=48, replace=False))

    v_topic_a = embed_clean(Q_orth[:, 12]) * 4.0
    v_topic_b = embed_clean(Q_orth[:, 13]) * 4.0
    for idx in topic_a_indices:
        K[idx] += 7.5 * u_topic_a
        V[idx] = v_topic_a + rng.normal(0.0, 0.3, size=d).astype(np.float32)
    for idx in topic_b_indices:
        K[idx] += 7.8 * u_topic_b
        V[idx] = v_topic_b + rng.normal(0.0, 0.3, size=d).astype(np.float32)

    # 7. Inject Buried Needle / Multi-Digit Passkey
    needle_start = int(cfg.needle_depth * N)
    # Avoid colliding with topic clusters
    needle_indices = np.arange(needle_start, needle_start + cfg.needle_len, dtype=np.int64)
    passkey_true_digits = rng.integers(0, 10, size=cfg.needle_len)
    needle_value_proto = np.zeros(d, dtype=np.float32)
    for i, pos in enumerate(needle_indices):
        pos_vec = u_digit_pos[i % len(u_digit_pos)]
        # High-norm sharp key in clean subspace, orthogonal to Topic A & local
        K[pos] += 9.5 * u_needle_base + 5.5 * pos_vec
        # Distinct value vector encoding the passkey digit
        digit_v = 5.0 * digit_codebook[passkey_true_digits[i]]
        V[pos] = digit_v + rng.normal(0.0, 0.2, size=d).astype(np.float32)
        needle_value_proto += digit_v
    needle_value_proto = _unit(needle_value_proto)

    # Distractor value prototypes for passkey retrieval scoring
    distractor_value_protos = digit_codebook.copy()

    # 8. Construct Realistic Queries
    # Outlier channels in queries have small non-zero components (as in real LLMs)
    def make_query(components: List[Tuple[float, np.ndarray]], noise: float = 0.25) -> np.ndarray:
        q = rng.normal(0.0, noise, size=d).astype(np.float32)
        # Keep query small on outlier channels so outlier K noise hurts badly when quantized per-token!
        q[outlier_channels] = rng.normal(0.0, 0.12, size=cfg.n_outlier_channels).astype(np.float32)
        for weight, vec in components:
            q += weight * vec
        return q

    # Observation-window queries (SnapKV): attend to sinks + local + Topic A (NOT Topic B or needle!)
    obs_queries = np.stack(
        [make_query([(8.0, u_sink), (6.5, u_local), (6.5, u_topic_a)]) for _ in range(cfg.obs_window)],
        axis=0,
    )

    # Turn-1 decode queries (H2O cumulative history): 32 steps attending to sinks + local + Topic A
    turn1_queries = np.stack(
        [make_query([(8.0, u_sink), (6.0, u_local), (7.0, u_topic_a)]) for _ in range(32)],
        axis=0,
    )

    # Regime (i): Local-decay query (attends to sinks + recent local window + mild Topic A)
    q_local = make_query([(8.2, u_sink), (8.5, u_local), (3.5, u_topic_a)], noise=0.2)

    # Regime (ii): Buried NIAH query (attends to sinks + buried needle block)
    q_niah = make_query([(6.5, u_sink), (11.5, u_needle_base)], noise=0.18)

    # Regime (iii): Multi-turn topic-shift query (shifts from Topic A to Topic B!)
    q_topic_shift = make_query([(7.0, u_sink), (9.5, u_topic_b), (3.5, u_local)], noise=0.2)

    # Multi-digit passkey queries (one per needle position, targeting exact digit)
    passkey_queries = np.stack(
        [
            make_query(
                [(5.5, u_sink), (9.0, u_needle_base), (8.5, u_digit_pos[i % len(u_digit_pos)])],
                noise=0.15,
            )
            for i in range(cfg.needle_len)
        ],
        axis=0,
    )

    return StressContext(
        K=K,
        V=V,
        config=cfg,
        outlier_channels=outlier_channels,
        sink_indices=sink_indices,
        needle_indices=needle_indices,
        needle_value_proto=needle_value_proto,
        distractor_value_protos=distractor_value_protos,
        topic_a_indices=topic_a_indices,
        topic_b_indices=topic_b_indices,
        obs_queries=obs_queries,
        turn1_queries=turn1_queries,
        q_local=q_local,
        q_niah=q_niah,
        q_topic_shift=q_topic_shift,
        passkey_queries=passkey_queries,
        passkey_true_digits=passkey_true_digits,
        digit_codebook=digit_codebook,
    )


def generate_multilayer_kv(
    seq_len: int = 8192,
    head_dim: int = 128,
    num_layers: int = 8,
    cross_layer_alignment: float = 0.92,
    shared_rank: int = 24,
    needle_len: int = 4,
    seed: int = 101,
) -> Dict[str, np.ndarray]:
    """
    Generate a multi-layer KV cache (L, N, d) with tunable cross-layer subspace alignment
    for testing xKV (online cross-layer SVD) vs. rare needle survival.

    When `cross_layer_alignment` is high (e.g. 0.92), layers share a low-rank token basis
    U_shared (N, shared_rank) projected through distinct per-layer matrices.
    A rare buried needle is injected with a layer-specific or sharp token spike so we can
    measure whether global Frobenius-optimal truncated SVD preserves or destroys rare needles.
    """
    rng = np.random.default_rng(seed)
    L, N, d = num_layers, seq_len, head_dim
    rho = float(np.clip(cross_layer_alignment, 0.0, 1.0))

    # Shared token basis across layers (N, shared_rank)
    U_k = rng.normal(0.0, 1.0, size=(N, shared_rank)).astype(np.float32)
    U_v = rng.normal(0.0, 1.0, size=(N, shared_rank)).astype(np.float32)

    K_layers = np.zeros((L, N, d), dtype=np.float32)
    V_layers = np.zeros((L, N, d), dtype=np.float32)

    # Plant needle at 45% depth
    needle_start = int(0.45 * N)
    needle_indices = np.arange(needle_start, needle_start + needle_len, dtype=np.int64)
    sink_indices = np.arange(4, dtype=np.int64)

    # Ground-truth query & needle value per layer
    q_local_layers = np.zeros((L, d), dtype=np.float32)
    q_niah_layers = np.zeros((L, d), dtype=np.float32)
    needle_val_layers = np.zeros((L, d), dtype=np.float32)

    for l in range(L):
        # Per-layer projection of shared basis
        W_k = rng.normal(0.0, 1.0 / np.sqrt(shared_rank), size=(shared_rank, d)).astype(np.float32)
        W_v = rng.normal(0.0, 1.0 / np.sqrt(shared_rank), size=(shared_rank, d)).astype(np.float32)

        k_shared = U_k @ W_k
        v_shared = U_v @ W_v
        k_indep = rng.normal(0.0, 1.0, size=(N, d)).astype(np.float32)
        v_indep = rng.normal(0.0, 1.0, size=(N, d)).astype(np.float32)

        K_l = np.sqrt(rho) * k_shared + np.sqrt(1.0 - rho) * k_indep
        V_l = np.sqrt(rho) * v_shared + np.sqrt(1.0 - rho) * v_indep

        # Attention sinks
        u_sink = _unit(rng.normal(0.0, 1.0, size=d)).astype(np.float32)
        K_l[sink_indices] += 8.0 * u_sink
        V_l[sink_indices] *= 0.3

        # Local cluster (last 64 tokens)
        u_local = _unit(rng.normal(0.0, 1.0, size=d)).astype(np.float32)
        K_l[N - 64 :] += 6.5 * u_local

        # Rare buried needle: sharp key & distinct value (small global Frobenius share!)
        u_needle = _unit(rng.normal(0.0, 1.0, size=d)).astype(np.float32)
        v_needle = 5.0 * _unit(rng.normal(0.0, 1.0, size=d)).astype(np.float32)
        K_l[needle_indices] += 10.5 * u_needle
        V_l[needle_indices] = v_needle

        K_layers[l] = K_l
        V_layers[l] = V_l
        q_local_layers[l] = 7.5 * u_sink + 8.0 * u_local + rng.normal(0.0, 0.2, size=d).astype(np.float32)
        q_niah_layers[l] = 6.0 * u_sink + 11.5 * u_needle + rng.normal(0.0, 0.2, size=d).astype(np.float32)
        needle_val_layers[l] = _unit(v_needle)

    return {
        "K": K_layers,
        "V": V_layers,
        "q_local": q_local_layers,
        "q_niah": q_niah_layers,
        "needle_indices": needle_indices,
        "sink_indices": sink_indices,
        "needle_val": needle_val_layers,
    }
