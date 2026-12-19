"""Simulator for INT8 per-token asymmetric KV-cache quantization with outlier sink preservation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


@dataclass(frozen=True)
class KvQuantResult:
    method: str
    attn_sqnr_db: float
    softmax_kl: float
    eff_bits_per_elem: float
    needle_top1_acc: float
    sink_mse: float


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def _quant_asym_axis(x: np.ndarray, axis: int, bits: int = 8) -> np.ndarray:
    """Unsigned affine asymmetric quantization along `axis` (axis=1 per-token, axis=0 per-channel)."""
    x_min = np.min(x, axis=axis, keepdims=True)
    x_max = np.max(x, axis=axis, keepdims=True)
    span = np.maximum(x_max - x_min, 1e-12)
    q_max = float((1 << bits) - 1)
    q = np.clip(np.round((x - x_min) / span * q_max), 0.0, q_max)
    return x_min + (q / q_max) * span


def _quant_sym_axis(x: np.ndarray, axis: int | None, bits: int = 8) -> np.ndarray:
    """Signed symmetric quantization along `axis` (None = per-tensor)."""
    amax = np.max(np.abs(x), axis=axis, keepdims=True) if axis is not None else np.max(np.abs(x))
    safe_a = np.where(amax > 1e-12, amax, 1.0)
    q_max = float((1 << (bits - 1)) - 1)
    q = np.clip(np.round(x / safe_a * q_max), -q_max, q_max)
    return (q / q_max) * amax


def _eval_kv_attention(
    q: np.ndarray,
    k_ref: np.ndarray,
    v_ref: np.ndarray,
    k_hat: np.ndarray,
    v_hat: np.ndarray,
    sink_len: int,
    needle_pos: int,
    eff_bits: float,
    method: str,
) -> KvQuantResult:
    d = q.shape[1]
    scale = 1.0 / np.sqrt(float(d))
    p_ref = _softmax((q @ k_ref.T) * scale)
    p_hat = _softmax((q @ k_hat.T) * scale)
    o_ref = p_ref @ v_ref
    o_hat = p_hat @ v_hat

    diff = o_ref - o_hat
    mse = float(np.mean(diff * diff))
    sig = float(np.mean(o_ref * o_ref))
    sqnr = 10.0 * np.log10(max(sig, 1e-30) / max(mse, 1e-30))

    eps = 1e-12
    kl = float(np.mean(np.sum(p_ref * np.log((p_ref + eps) / (p_hat + eps)), axis=-1)))

    # Needle top-1 retrieval accuracy on non-sink positions for the needle-targeted queries (first 8 queries)
    non_sink_hat = p_hat[:8, sink_len:]
    top1_idx = np.argmax(non_sink_hat, axis=-1) + sink_len
    needle_acc = float(np.mean(top1_idx == needle_pos))

    sink_k_err = float(np.mean((k_ref[:sink_len] - k_hat[:sink_len]) ** 2))
    sink_v_err = float(np.mean((v_ref[:sink_len] - v_hat[:sink_len]) ** 2))
    sink_mse = 0.5 * (sink_k_err + sink_v_err)
    return KvQuantResult(method, sqnr, kl, eff_bits, needle_acc, sink_mse)


def run_alg1_int8_asym_pertoken_sink(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, sink_len: int, needle_pos: int
) -> KvQuantResult:
    """
    Novel Algorithm 1: INT8 Per-Token Asymmetric KV-Cache Quantization with FP16 Sink Pinning.
    Pins first `sink_len` tokens in exact FP16; quantizes remaining K and V per-token asymmetrically.
    """
    seq_len, d = k.shape
    k_hat = k.copy()
    v_hat = v.copy()
    k_hat[sink_len:] = _quant_asym_axis(k[sink_len:], axis=1, bits=8)
    v_hat[sink_len:] = _quant_asym_axis(v[sink_len:], axis=1, bits=8)
    # Effective bits/elem: sink_len*d*16 + (seq_len - sink_len)*(d*8 + 32) / (seq_len*d)
    total_bits = sink_len * d * 16 + (seq_len - sink_len) * (d * 8 + 32)
    eff_bits = float(total_bits) / float(seq_len * d)
    return _eval_kv_attention(
        q, k, v, k_hat, v_hat, sink_len, needle_pos, eff_bits, "INT8-AsymPerToken-SinkFP16"
    )


def run_alg2_int8_hybrid_kchan_vtok_sink(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, sink_len: int, needle_pos: int
) -> KvQuantResult:
    """
    Novel Algorithm 2: INT8 Hybrid K-PerChannel / V-PerToken Asymmetric Quantization with FP16 Sinks.
    Matches the physical anisotropy of Transformer KV caches:
      - Keys have static channel outliers across time -> per-channel asymmetric INT8.
      - Values have dynamic per-token shifts -> per-token asymmetric INT8.
      - First S=4 attention-sink tokens pinned in exact FP16.
    """
    seq_len, d = k.shape
    k_hat = k.copy()
    v_hat = v.copy()
    k_hat[sink_len:] = _quant_asym_axis(k[sink_len:], axis=0, bits=8)
    v_hat[sink_len:] = _quant_asym_axis(v[sink_len:], axis=1, bits=8)
    # K metadata: d * 32 bits (per channel); V metadata: (seq_len - sink_len) * 32 bits (per token)
    k_bits = sink_len * d * 16 + (seq_len - sink_len) * d * 8 + d * 32
    v_bits = sink_len * d * 16 + (seq_len - sink_len) * (d * 8 + 32)
    eff_bits = float(k_bits + v_bits) / float(2 * seq_len * d)
    return _eval_kv_attention(
        q, k, v, k_hat, v_hat, sink_len, needle_pos, eff_bits, "INT8-HybridKChannelVToken-SinkPin"
    )


def run_d1_int8_sym_pertensor_nosink(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, sink_len: int, needle_pos: int
) -> KvQuantResult:
    """Dead End D1: Global per-tensor symmetric INT8 with no sink preservation."""
    seq_len, d = k.shape
    k_hat = _quant_sym_axis(k, axis=None, bits=8)
    v_hat = _quant_sym_axis(v, axis=None, bits=8)
    eff_bits = 8.0 + 16.0 / float(seq_len * d)
    return _eval_kv_attention(
        q, k, v, k_hat, v_hat, sink_len, needle_pos, eff_bits, "INT8-Symmetric-PerTensor-NoSink"
    )


def run_d2_int8_sym_pertoken_nosink(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, sink_len: int, needle_pos: int
) -> KvQuantResult:
    """Dead End D2: Per-token symmetric INT8 without zero-point or sink preservation."""
    seq_len, d = k.shape
    k_hat = _quant_sym_axis(k, axis=1, bits=8)
    v_hat = _quant_sym_axis(v, axis=1, bits=8)
    eff_bits = 8.0 + 16.0 / float(d)
    return _eval_kv_attention(
        q, k, v, k_hat, v_hat, sink_len, needle_pos, eff_bits, "INT8-Symmetric-PerToken-NoSink"
    )


def run_d3_int4_sym_nosink(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, sink_len: int, needle_pos: int
) -> KvQuantResult:
    """Dead End D3: Aggressive INT4 per-token symmetric quantization without sink preservation."""
    seq_len, d = k.shape
    k_hat = _quant_sym_axis(k, axis=1, bits=4)
    v_hat = _quant_sym_axis(v, axis=1, bits=4)
    eff_bits = 4.0 + 16.0 / float(d)
    return _eval_kv_attention(
        q, k, v, k_hat, v_hat, sink_len, needle_pos, eff_bits, "INT4-Symmetric-PerToken-NoSink"
    )


def generate_kv_workload(
    name: str, seed: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Generate realistic long-context (Q, K, V, sink_len, needle_pos) with sinks, channel outliers, and asymmetric shifts."""
    rng = np.random.default_rng(seed)
    seq_len, d, n_q, sink_len = 1024, 128, 32, 4

    # Base K and V with strong non-zero asymmetric bias
    k = rng.normal(0.0, 0.4, size=(seq_len, d))
    v = rng.normal(0.0, 0.35, size=(seq_len, d))

    # Asymmetric per-token positive shifts in V (typical post-SiLU/GeLU or attention-head bias)
    v_shifts = rng.uniform(1.8, 3.5, size=(seq_len, 1))
    v = v + v_shifts

    # Static per-channel outliers + mean shifts in K (massive channel anisotropy)
    if name == "longctx_needle_1k_sinks":
        outlier_ch = [0, 7, 15, 31, 63, 95]
        ch_mult, sink_mult, needle_pos = 12.0, 16.0, 512
    elif name == "heavy_asym_post_silu_head":
        outlier_ch = [1, 5, 11, 23, 47, 71, 103]
        ch_mult, sink_mult, needle_pos = 15.0, 18.0, 777
    elif name == "extreme_sink_outlier_head":
        outlier_ch = [0, 2, 4, 8, 16, 32, 64, 120]
        ch_mult, sink_mult, needle_pos = 14.0, 22.0, 333
    else:
        raise ValueError(f"Unknown workload: {name}")

    k[:, outlier_ch] = k[:, outlier_ch] * ch_mult + rng.uniform(4.0, 8.0, size=(1, len(outlier_ch)))

    # First S=4 attention-sink tokens have huge norms and distinct key direction
    sink_dir = rng.normal(0.0, 1.0, size=(1, d))
    sink_dir /= np.linalg.norm(sink_dir)
    k[:sink_len] = k[:sink_len] * sink_mult + sink_mult * 0.8 * sink_dir
    v[:sink_len] = rng.normal(0.0, 2.5, size=(sink_len, d))

    # Needle token at needle_pos with a distinct semantic key signature in non-outlier channels
    needle_dir = rng.normal(0.0, 1.0, size=(d,))
    needle_dir[outlier_ch] = 0.0
    needle_dir /= np.linalg.norm(needle_dir)
    k[needle_pos] = 6.5 * needle_dir + rng.normal(0.0, 0.15, size=(d,))
    v[needle_pos] = rng.normal(3.0, 0.4, size=(d,))

    # Queries: first 8 target the needle + sink; remaining 24 are general queries
    q = rng.normal(0.0, 0.5, size=(n_q, d))
    for i in range(8):
        q[i] = 4.5 * needle_dir + 0.25 * sink_dir[0] + rng.normal(0.0, 0.08, size=(d,))
        q[i, outlier_ch] = 0.0
    return q, k, v, sink_len, needle_pos


def run_all_benchmarks() -> List[Dict[str, object]]:
    workloads = [
        ("longctx_needle_1k_sinks", 7231),
        ("heavy_asym_post_silu_head", 7232),
        ("extreme_sink_outlier_head", 7233),
    ]
    rows: List[Dict[str, object]] = []
    for name, seed in workloads:
        q, k, v, sink_len, needle_pos = generate_kv_workload(name, seed)
        rows.append(
            {
                "workload": name,
                "alg1": run_alg1_int8_asym_pertoken_sink(q, k, v, sink_len, needle_pos),
                "alg2": run_alg2_int8_hybrid_kchan_vtok_sink(q, k, v, sink_len, needle_pos),
                "d1": run_d1_int8_sym_pertensor_nosink(q, k, v, sink_len, needle_pos),
                "d2": run_d2_int8_sym_pertoken_nosink(q, k, v, sink_len, needle_pos),
                "d3": run_d3_int4_sym_nosink(q, k, v, sink_len, needle_pos),
            }
        )
    return rows


if __name__ == "__main__":
    for r in run_all_benchmarks():
        print(
            f"{r['workload']:26s} | A1={r['alg1'].attn_sqnr_db:5.2f}dB (KL={r['alg1'].softmax_kl:.1e}) "
            f"| A2={r['alg2'].attn_sqnr_db:5.2f}dB (KL={r['alg2'].softmax_kl:.1e}, {r['alg2'].eff_bits_per_elem:.2f}b) "
            f"| D1={r['d1'].attn_sqnr_db:5.2f}dB | D2={r['d2'].attn_sqnr_db:5.2f}dB | D3={r['d3'].attn_sqnr_db:5.2f}dB"
        )
