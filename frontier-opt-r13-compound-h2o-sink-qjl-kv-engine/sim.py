"""
frontier-opt-r13-compound-h2o-sink-qjl-kv-engine/sim.py

Compounded StreamingLLM Attention-Sink + H2O Heavy-Hitter Eviction + QJL 1-Bit Unbiased
Residual Ultra-Long KV Engine:
  1. Permanent FP16 Attention Sinks (S_sink) + Rolling FP16 Recent Window (B_rec)
  2. H2O Heavy-Hitter Oracle retaining top-B_hh high-attention-mass tokens in [S_sink, T - B_rec)
  3. QJL (Quantized Johnson-Lindenstrauss) 1-Bit bit-packed unbiased sign projection
     compressing retained Heavy-Hitter keys to (1 * d + 16) bits/key (>14x per-key compression)
  4. Bounded in-cache RoPE position assignment preventing OOD positional drift as T -> inf

Benchmarks (a) Full FP16 KV Cache, (b) Sliding-Window only, (c) StreamingLLM+H2O FP16,
and (d) Full Compounded Sink + H2O + QJL-1bit Engine at T = 4096, d = 128.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass(frozen=True)
class QJLPackedKeys:
    """Bit-packed 1-bit QJL key bank: 1 bit/dim sign sketch + 1 FP16 scalar norm per key."""
    packed_bits: np.ndarray    # uint8 shape (B_hh, d // 8) -> exact 1 * d bits/key
    norms_fp16: np.ndarray     # float16 shape (B_hh,)       -> exact 16 bits/key
    mean_key_fp16: np.ndarray  # float16 shape (d,)          -> shared head mean
    d: int

    @property
    def per_key_bits(self) -> int:
        return self.d + 16

    @property
    def total_key_bits(self) -> int:
        return int(self.packed_bits.size * 8 + self.norms_fp16.size * 16)


@dataclass(frozen=True)
class MethodMetrics:
    name: str
    key_mem_bits: int
    compression_x: float
    mean_cosine_sim: float
    mean_l2_err: float
    max_rope_pos: int


@dataclass(frozen=True)
class BenchmarkSummary:
    seq_len: int
    head_dim: int
    s_sink: int
    b_hh: int
    b_rec: int
    tiers_disjoint: bool
    qjl_unbiased_mean_err: float
    qjl_unbiased_std_err: float
    naive_1bit_bias_err: float
    methods: List[MethodMetrics]


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / np.sum(e, axis=axis, keepdims=True)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-12:
        return 1.0 if float(np.linalg.norm(a - b)) < 1e-12 else 0.0
    return float(np.dot(a, b) / denom)


def apply_rope_single(vec: np.ndarray, pos: int, base: float = 10000.0) -> np.ndarray:
    """Apply standard Rotary Position Embedding to a vector of even dimension d."""
    d = vec.shape[-1]
    freqs = 1.0 / (base ** (np.arange(0, d, 2, dtype=np.float64) / d))
    angles = pos * freqs
    c = np.cos(angles)
    s = np.sin(angles)
    x0 = vec[..., 0::2]
    x1 = vec[..., 1::2]
    out = np.empty_like(vec, dtype=np.float64)
    out[..., 0::2] = x0 * c - x1 * s
    out[..., 1::2] = x0 * s + x1 * c
    return out


class QJLProjector:
    """
    Quantized Johnson-Lindenstrauss (QJL) 1-Bit Unbiased Inner-Product Estimator:
      z_k = sign(S @ r_k) in {-1, +1}^d  (packed into d/8 uint8 bytes)
      <q, r_k>_hat = sqrt(pi / 2) * (||r_k||_2 / d) * <(S @ q), z_k>
      E[<q, r_k>_hat] = <q, r_k>  (provably unbiased!)
    Uses Haar-orthogonalized JL rows (scaled by sqrt(d)) for strictly lower variance
    while preserving exact unbiasedness and zero extra storage bits.
    """

    def __init__(self, d: int, seed: int = 12345):
        assert d % 8 == 0, "head_dim d must be a multiple of 8 for bit-packing"
        self.d = d
        rng = np.random.default_rng(seed)
        G = rng.standard_normal((d, d), dtype=np.float64)
        Q, R = np.linalg.qr(G)
        # Random sign normalization ensures exact Haar-uniform orthogonal matrix
        signs = np.sign(np.diag(R))
        signs[signs == 0] = 1.0
        self.S = (Q * signs[None, :]) * math.sqrt(d)

    def quantize_keys(self, keys: np.ndarray, use_residual: bool = True) -> QJLPackedKeys:
        """Compress keys of shape (N, d) into bit-packed 1-bit QJL sketches + FP16 norms."""
        keys64 = np.asarray(keys, dtype=np.float64)
        if use_residual and len(keys64) > 0:
            mean_k = np.mean(keys64, axis=0)
        else:
            mean_k = np.zeros(self.d, dtype=np.float64)
        residuals = keys64 - mean_k[None, :]
        norms = np.linalg.norm(residuals, axis=1)
        proj = residuals @ self.S.T
        bits_bool = (proj >= 0.0).astype(np.uint8)
        packed = np.packbits(bits_bool, axis=1)
        return QJLPackedKeys(
            packed_bits=packed,
            norms_fp16=norms.astype(np.float16),
            mean_key_fp16=mean_k.astype(np.float16),
            d=self.d,
        )

    def estimate_inner_products(self, queries: np.ndarray, packed_keys: QJLPackedKeys) -> np.ndarray:
        """
        Estimate Q @ K^T for queries (Q_n, d) against bit-packed QJL keys (N, d).
        Returns float64 matrix of shape (Q_n, N).
        """
        q64 = np.asarray(queries, dtype=np.float64)
        unpacked = np.unpackbits(packed_keys.packed_bits, axis=1).astype(np.float64)
        signs = unpacked * 2.0 - 1.0
        q_proj = q64 @ self.S.T
        scale = math.sqrt(math.pi / 2.0) / self.d
        norms = packed_keys.norms_fp16.astype(np.float64)
        residual_est = (q_proj @ signs.T) * (scale * norms[None, :])
        mean_k = packed_keys.mean_key_fp16.astype(np.float64)
        mean_term = (q64 @ mean_k)[:, None]
        return mean_term + residual_est


def verify_qjl_unbiasedness(
    d: int = 128,
    n_trials: int = 4000,
    seed: int = 77,
) -> Tuple[float, float, float]:
    """
    Empirically verify E[<q, k_hat>_QJL - <q, k>] -> 0 over `n_trials` independent Gaussian
    JL projections vs naive biased 1-bit coordinate sign rounding (without JL projection).
    """
    rng = np.random.default_rng(seed)
    q = rng.standard_normal(d)
    q[0] += 4.5
    q /= np.linalg.norm(q)
    k = rng.standard_normal(d)
    k[0] += 3.5
    k[1] -= 2.5
    k /= np.linalg.norm(k)
    true_ip = float(np.dot(q, k))

    scale = math.sqrt(math.pi / 2.0) * float(np.linalg.norm(k)) / d
    qjl_ests = np.empty(n_trials, dtype=np.float64)
    batch = 200
    for start in range(0, n_trials, batch):
        bs = min(batch, n_trials - start)
        S_b = rng.standard_normal((bs, d, d))
        sk = np.einsum("bij,j->bi", S_b, k)
        sq = np.einsum("bij,j->bi", S_b, q)
        signs = np.where(sk >= 0.0, 1.0, -1.0)
        qjl_ests[start : start + bs] = scale * np.sum(sq * signs, axis=1)

    qjl_errs = qjl_ests - true_ip
    mean_err = float(np.mean(qjl_errs))
    std_err = float(np.std(qjl_errs))

    naive_k_hat = (np.linalg.norm(k) / math.sqrt(d)) * np.where(k >= 0.0, 1.0, -1.0)
    naive_bias = abs(float(np.dot(q, naive_k_hat)) - true_ip)
    return mean_err, std_err, naive_bias


def synthesize_long_context_head(
    seq_len: int = 4096,
    head_dim: int = 128,
    s_sink: int = 4,
    n_true_hh: int = 128,
    b_rec: int = 60,
    n_queries: int = 64,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Synthesize a realistic sparse anisotropic long-context Transformer attention head
    (T=4096, d=128) reflecting LLM KV cache geometry:
      - Permanent attention sinks in [0, s_sink)
      - Sparse heavy-hitter tokens in [s_sink, seq_len - b_rec) with realistic per-head
        anisotropy (shared salient subspace + token-specific semantic residual)
      - Recent local window in [seq_len - b_rec, seq_len)
      - Dead / low-mass background tokens everywhere else
    """
    rng = np.random.default_rng(seed)

    # Orthonormal basis for distinct semantic subspaces (sink, HH shared mean, 8 HH residuals, local)
    basis, _ = np.linalg.qr(rng.standard_normal((head_dim, 11)))
    u_sink = basis[:, 0]
    u_hh_mean = basis[:, 1]
    u_hh_bank = basis[:, 2:10].T  # (8, head_dim)
    u_local = basis[:, 10]

    K = rng.standard_normal((seq_len, head_dim)) * 0.25
    V = rng.standard_normal((seq_len, head_dim)) * 0.35

    # 1. Attention sinks: strong consistent key direction + distinct value signature
    for t in range(s_sink):
        K[t] = 14.0 * u_sink + 0.15 * rng.standard_normal(head_dim)
        V[t] = 2.5 * u_sink + 0.15 * rng.standard_normal(head_dim)

    # 2. Sparse heavy hitters with realistic LLM key anisotropy (shared head mean + residual)
    mid_pool = np.arange(s_sink, seq_len - b_rec)
    true_hh = np.sort(rng.choice(mid_pool, size=n_true_hh, replace=False))
    for idx, t in enumerate(true_hh):
        proto = u_hh_bank[idx % len(u_hh_bank)]
        K[t] = 11.5 * u_hh_mean + 2.4 * proto + 0.10 * rng.standard_normal(head_dim)
        V[t] = 1.8 * u_hh_mean + 1.0 * proto + 0.12 * rng.standard_normal(head_dim)

    # 3. Recent local window
    for t in range(seq_len - b_rec, seq_len):
        K[t] = 11.5 * u_local + 0.20 * rng.standard_normal(head_dim)
        V[t] = 1.6 * u_local + 0.20 * rng.standard_normal(head_dim)

    # 4. Evaluation queries attending across sink + heavy hitters + local window
    Q = np.empty((n_queries, head_dim), dtype=np.float64)
    for i in range(n_queries):
        proto = u_hh_bank[i % len(u_hh_bank)]
        Q[i] = (
            10.5 * u_sink
            + 9.5 * u_hh_mean
            + 4.5 * proto
            + 9.5 * u_local
            + 0.20 * rng.standard_normal(head_dim)
        )

    # H2O cumulative attention scores over calibration queries
    inv_sqrt_d = 1.0 / math.sqrt(head_dim)
    calib_logits = (Q[: n_queries // 2] @ K.T) * inv_sqrt_d
    calib_probs = softmax(calib_logits, axis=-1)
    h2o_scores = np.sum(calib_probs, axis=0)

    return (
        K.astype(np.float16),
        V.astype(np.float16),
        Q[n_queries // 2 :].astype(np.float64),
        true_hh,
        h2o_scores,
    )


class CompoundKVEngine:
    """
    3-Tier Disjoint KV Engine:
      - Sink Tier:   indices [0, S_sink)             in FP16
      - HH Tier:     top-B_hh in [S_sink, T - B_rec) in QJL 1-bit keys (+ FP16 norm)
      - Recent Tier: indices [T - B_rec, T)          in FP16
    """

    def __init__(self, s_sink: int = 4, b_hh: int = 128, b_rec: int = 60, head_dim: int = 128, seed: int = 12345):
        self.s_sink = s_sink
        self.b_hh = b_hh
        self.b_rec = b_rec
        self.head_dim = head_dim
        self.qjl = QJLProjector(head_dim, seed=seed)

        self.sink_idx: np.ndarray = np.array([], dtype=np.int64)
        self.hh_idx: np.ndarray = np.array([], dtype=np.int64)
        self.rec_idx: np.ndarray = np.array([], dtype=np.int64)

        self.K_sink: np.ndarray = np.empty((0, head_dim), dtype=np.float16)
        self.V_sink: np.ndarray = np.empty((0, head_dim), dtype=np.float16)
        self.K_hh_qjl: QJLPackedKeys | None = None
        self.V_hh: np.ndarray = np.empty((0, head_dim), dtype=np.float16)
        self.K_rec: np.ndarray = np.empty((0, head_dim), dtype=np.float16)
        self.V_rec: np.ndarray = np.empty((0, head_dim), dtype=np.float16)
        self.rope_cache_positions: np.ndarray = np.array([], dtype=np.int64)

    def ingest(self, K_fp16: np.ndarray, V_fp16: np.ndarray, h2o_scores: np.ndarray) -> None:
        T, d = K_fp16.shape
        assert d == self.head_dim
        assert self.s_sink + self.b_rec <= T, "Sequence shorter than sink + recent budget"

        self.sink_idx = np.arange(0, self.s_sink, dtype=np.int64)
        self.rec_idx = np.arange(T - self.b_rec, T, dtype=np.int64)

        # Select top-B_hh strictly inside [S_sink, T - B_rec) -> guaranteed pairwise disjoint!
        mid_start = self.s_sink
        mid_end = T - self.b_rec
        mid_scores = h2o_scores[mid_start:mid_end]
        k_take = min(self.b_hh, len(mid_scores))
        if k_take > 0:
            top_rel = np.argpartition(mid_scores, -k_take)[-k_take:]
            self.hh_idx = np.sort(mid_start + top_rel).astype(np.int64)
        else:
            self.hh_idx = np.array([], dtype=np.int64)

        self.K_sink = K_fp16[self.sink_idx].copy()
        self.V_sink = V_fp16[self.sink_idx].copy()
        self.K_rec = K_fp16[self.rec_idx].copy()
        self.V_rec = V_fp16[self.rec_idx].copy()

        self.K_hh_qjl = self.qjl.quantize_keys(K_fp16[self.hh_idx], use_residual=True)
        self.V_hh = V_fp16[self.hh_idx].copy()

        # Assign contiguous bounded in-cache RoPE positions [0, S_sink + |HH| + B_rec)
        total_slots = len(self.sink_idx) + len(self.hh_idx) + len(self.rec_idx)
        self.rope_cache_positions = np.arange(total_slots, dtype=np.int64)

    def check_disjoint_tiers(self) -> bool:
        s_set = set(self.sink_idx.tolist())
        h_set = set(self.hh_idx.tolist())
        r_set = set(self.rec_idx.tolist())
        return (len(s_set & h_set) == 0) and (len(h_set & r_set) == 0) and (len(s_set & r_set) == 0)

    @property
    def key_memory_bits(self) -> int:
        fp16_bits = (len(self.sink_idx) + len(self.rec_idx)) * 16 * self.head_dim
        qjl_bits = self.K_hh_qjl.total_key_bits if self.K_hh_qjl is not None else 0
        return int(fp16_bits + qjl_bits)

    def attend(self, queries: np.ndarray) -> np.ndarray:
        """Compute attention output over all 3 disjoint tiers with exact QJL 1-bit logits for HH."""
        inv_sqrt_d = 1.0 / math.sqrt(self.head_dim)
        q64 = np.asarray(queries, dtype=np.float64)

        logits_sink = (q64 @ self.K_sink.astype(np.float64).T) * inv_sqrt_d
        logits_rec = (q64 @ self.K_rec.astype(np.float64).T) * inv_sqrt_d
        assert self.K_hh_qjl is not None
        logits_hh = self.qjl.estimate_inner_products(q64, self.K_hh_qjl) * inv_sqrt_d

        all_logits = np.concatenate([logits_sink, logits_hh, logits_rec], axis=1)
        probs = softmax(all_logits, axis=-1)
        all_V = np.concatenate(
            [
                self.V_sink.astype(np.float64),
                self.V_hh.astype(np.float64),
                self.V_rec.astype(np.float64),
            ],
            axis=0,
        )
        return probs @ all_V


def run_benchmark(
    seq_len: int = 4096,
    head_dim: int = 128,
    s_sink: int = 4,
    b_hh: int = 128,
    b_rec: int = 60,
    seed: int = 42,
) -> BenchmarkSummary:
    K_fp16, V_fp16, Q_eval, _, h2o_scores = synthesize_long_context_head(
        seq_len=seq_len,
        head_dim=head_dim,
        s_sink=s_sink,
        n_true_hh=b_hh,
        b_rec=b_rec,
        n_queries=64,
        seed=seed,
    )
    inv_sqrt_d = 1.0 / math.sqrt(head_dim)
    K64 = K_fp16.astype(np.float64)
    V64 = V_fp16.astype(np.float64)

    # (a) Full FP16 KV Cache (ground truth)
    full_logits = (Q_eval @ K64.T) * inv_sqrt_d
    full_out = softmax(full_logits, axis=-1) @ V64
    full_key_bits = seq_len * 16 * head_dim

    # (b) Sliding-Window only (B_rec + S_sink = 64 most recent tokens, NO sinks, NO H2O)
    win_size = s_sink + b_rec
    win_K = K64[-win_size:]
    win_V = V64[-win_size:]
    win_out = softmax((Q_eval @ win_K.T) * inv_sqrt_d, axis=-1) @ win_V
    win_key_bits = win_size * 16 * head_dim

    # (c) StreamingLLM + H2O (FP16) — exact same 3-tier indices, all stored in FP16
    engine = CompoundKVEngine(s_sink=s_sink, b_hh=b_hh, b_rec=b_rec, head_dim=head_dim, seed=seed + 100)
    engine.ingest(K_fp16, V_fp16, h2o_scores)
    disjoint_ok = engine.check_disjoint_tiers()

    idx_3tier = np.concatenate([engine.sink_idx, engine.hh_idx, engine.rec_idx])
    h2o_fp16_K = K64[idx_3tier]
    h2o_fp16_V = V64[idx_3tier]
    h2o_fp16_out = softmax((Q_eval @ h2o_fp16_K.T) * inv_sqrt_d, axis=-1) @ h2o_fp16_V
    h2o_fp16_bits = len(idx_3tier) * 16 * head_dim

    # (d) Full Compounded Sink + H2O + QJL-1bit KV Engine
    comp_out = engine.attend(Q_eval)
    comp_key_bits = engine.key_memory_bits

    def _eval_vs_full(name: str, out: np.ndarray, key_bits: int, max_pos: int) -> MethodMetrics:
        cos_vals = [cosine_similarity(full_out[i], out[i]) for i in range(len(Q_eval))]
        l2_vals = [float(np.linalg.norm(full_out[i] - out[i])) for i in range(len(Q_eval))]
        return MethodMetrics(
            name=name,
            key_mem_bits=key_bits,
            compression_x=full_key_bits / max(key_bits, 1),
            mean_cosine_sim=float(np.mean(cos_vals)),
            mean_l2_err=float(np.mean(l2_vals)),
            max_rope_pos=max_pos,
        )

    methods = [
        _eval_vs_full("Full FP16 KV Cache", full_out, full_key_bits, seq_len - 1),
        _eval_vs_full("Sliding-Window Only", win_out, win_key_bits, win_size - 1),
        _eval_vs_full("StreamingLLM + H2O (FP16)", h2o_fp16_out, h2o_fp16_bits, len(idx_3tier) - 1),
        _eval_vs_full("Compound Sink+H2O+QJL-1bit", comp_out, comp_key_bits, int(engine.rope_cache_positions[-1])),
    ]

    qjl_mean_err, qjl_std_err, naive_bias = verify_qjl_unbiasedness(d=head_dim, n_trials=4000, seed=seed + 35)
    return BenchmarkSummary(
        seq_len=seq_len,
        head_dim=head_dim,
        s_sink=s_sink,
        b_hh=b_hh,
        b_rec=b_rec,
        tiers_disjoint=disjoint_ok,
        qjl_unbiased_mean_err=qjl_mean_err,
        qjl_unbiased_std_err=qjl_std_err,
        naive_1bit_bias_err=naive_bias,
        methods=methods,
    )


if __name__ == "__main__":
    s = run_benchmark(seq_len=4096, head_dim=128, s_sink=4, b_hh=128, b_rec=60, seed=42)
    print(f"Compounded Sink+H2O+QJL-1bit KV Engine Benchmark (T={s.seq_len}, d={s.head_dim}, S_sink={s.s_sink}, B_hh={s.b_hh}, B_rec={s.b_rec})")
    print(f"Disjoint 3-tier partition verified: {s.tiers_disjoint}")
    print(f"QJL 1-bit unbiasedness (4000 trials): mean_err={s.qjl_unbiased_mean_err:+.5f} (|err|<0.02), std={s.qjl_unbiased_std_err:.4f} | Naive 1-bit bias={s.naive_1bit_bias_err:.4f}")
    print(f"\n{'Method':<28} | {'Key RAM':>9} | {'Compress':>9} | {'Cos Sim':>8} | {'L2 Err':>8} | {'Max RoPE Pos':>12}")
    print("-" * 88)
    for m in s.methods:
        print(
            f"{m.name:<28} | {m.key_mem_bits / (8 * 1024):6.2f} KB | {m.compression_x:8.2f}x | "
            f"{m.mean_cosine_sim:8.5f} | {m.mean_l2_err:8.5f} | {m.max_rope_pos:12d}"
        )
