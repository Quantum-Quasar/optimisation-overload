"""
disaggregated-pd-kv-quant-wire/simulator.py
===========================================
Wave 33 Research Lab: Asymmetric Wire-Format KV Quantization (INT4-Channel K +
INT2-g32 / FP4-Token V) for Prefill-to-Decode RDMA Transfer Eliminating Network
Bottlenecks.

Implements:
  1. AsymKV-Wire-K4C-V2T / K4C-V4T (NOVEL, PROMISING):
     Asymmetric per-channel 4-bit Key quantization (absorbing persistent +-12sigma
     single-sign channel bias outliers via per-channel min/scale) + group-32 per-token
     2-bit or FP4-E2M1 Value quantization. Achieves 4.57x (K4C+V2T-g32) and 3.88x
     (K4C+V4T-FP4) wire compression vs BF16 with tight FP64 attention fidelity.
  2. LayerPipelined-RDMA-WireQuant (NOVEL, PROMISING):
     Overlaps layer-l quantized KV RDMA transfer with layer-(l+1) prefill compute
     on an 8x B200 TP=8 prefill node over a 200 Gbps (25 GB/s) RoCEv2 / shared-IB
     P->D link: BF16 is strictly network-bottlenecked even when pipelined (t_net =
     5.38 ms > t_comp = 3.19 ms), whereas K4C+V2T-g32 shrinks t_net to 1.19 ms <
     t_comp, hiding 98.8% of RDMA transfer latency.
  3. BF16-Blocking-Bulk-RDMA (BASELINE, NOT PROMISING):
     Unquantized BF16 KV bulk transfer after prefill; adds >430 ms network stall.
  4. Sym-PerToken-INT2-KV (BASELINE, NOT PROMISING):
     Symmetric per-token 2-bit quantization on both K and V; suffers catastrophic
     attention logit & softmax collapse under +-12sigma K channel outliers.
  5. PerTensor-Static-INT4-KV (BASELINE, NOT PROMISING):
     Global per-tensor 4-bit quantization; outlier-dominated scale yields severe
     logit error and >4x higher softmax TVD than K4C+V2T-g32 despite more bits.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np


def quantize_asymmetric_uniform(x: np.ndarray, bits: int, axis: int | None) -> np.ndarray:
    """Uniform asymmetric affine quantize-dequantize along `axis` (None = per-tensor)."""
    qmax = (1 << bits) - 1
    if axis is None:
        xmin = float(np.min(x))
        xmax = float(np.max(x))
        scale = max((xmax - xmin) / qmax, 1e-12)
        q = np.clip(np.round((x - xmin) / scale), 0, qmax)
        return xmin + q * scale
    xmin = np.min(x, axis=axis, keepdims=True)
    xmax = np.max(x, axis=axis, keepdims=True)
    scale = np.maximum((xmax - xmin) / qmax, 1e-12)
    q = np.clip(np.round((x - xmin) / scale), 0, qmax)
    return xmin + q * scale


def quantize_per_token_group(x: np.ndarray, bits: int, group_size: int = 32) -> np.ndarray:
    """Per-token group-wise asymmetric uniform quantization along head_dim."""
    seq_len, head_dim = x.shape
    assert head_dim % group_size == 0
    xg = x.reshape(seq_len, head_dim // group_size, group_size)
    qmax = (1 << bits) - 1
    xmin = np.min(xg, axis=-1, keepdims=True)
    xmax = np.max(xg, axis=-1, keepdims=True)
    scale = np.maximum((xmax - xmin) / qmax, 1e-12)
    q = np.clip(np.round((xg - xmin) / scale), 0, qmax)
    return (xmin + q * scale).reshape(seq_len, head_dim)


def quantize_fp4_e2m1(x: np.ndarray, axis: int) -> np.ndarray:
    """Simulated FP4 E2M1 (15 signed representable levels) per-axis absmax quantization."""
    levels = np.array([-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0,
                       0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
    absmax = np.maximum(np.max(np.abs(x), axis=axis, keepdims=True), 1e-12)
    scale = absmax / 6.0
    x_norm = x / scale
    idx = np.argmin(np.abs(x_norm[..., None] - levels), axis=-1)
    return levels[idx] * scale


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def generate_outlier_kv(
    seq_len: int = 512,
    head_dim: int = 128,
    num_queries: int = 16,
    outlier_sigma: float = 12.0,
    num_outlier_channels: int = 4,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate realistic LLM Q, K, V with:
    - Low-rank semantic structure (peaky attention distribution)
    - Persistent +-12sigma single-sign channel bias outliers in K (KIVI/SmoothQuant structure)
    - Token-wise magnitude variation in V (no fixed channel spikes).
    """
    rng = np.random.default_rng(seed)
    rank = 16
    basis_qk = rng.normal(0.0, 1.0 / np.sqrt(rank), size=(rank, head_dim))
    q_lat = rng.normal(0.0, 1.4, size=(num_queries, rank))
    k_lat = rng.normal(0.0, 1.4, size=(seq_len, rank))
    q = q_lat @ basis_qk + rng.normal(0.0, 0.25, size=(num_queries, head_dim))
    k = k_lat @ basis_qk + rng.normal(0.0, 0.25, size=(seq_len, head_dim))

    # Persistent channel-wise bias outliers in K (each outlier channel has fixed sign +12 or -12)
    outlier_cols = np.arange(num_outlier_channels)
    ch_signs = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(num_outlier_channels)])
    k[:, outlier_cols] = ch_signs[None, :] * outlier_sigma + rng.normal(
        0.0, 0.4, size=(seq_len, num_outlier_channels)
    )

    # Values: smooth low-rank semantic signal + token-wise scale variation
    basis_v = rng.normal(0.0, 1.0 / np.sqrt(rank), size=(rank, head_dim))
    v_lat = rng.normal(0.0, 1.2, size=(seq_len, rank))
    tok_scales = rng.uniform(0.4, 1.8, size=(seq_len, 1))
    v = (v_lat @ basis_v + rng.normal(0.0, 0.15, size=(seq_len, head_dim))) * tok_scales
    return q, k, v


def evaluate_attention_fidelity(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    k_hat: np.ndarray,
    v_hat: np.ndarray,
) -> Dict[str, float]:
    """Compute exact FP64 attention parity metrics: output rel L2, cosine sim, max logit err, softmax TVD."""
    scale = 1.0 / np.sqrt(q.shape[-1])
    logits_ref = (q @ k.T) * scale
    probs_ref = softmax(logits_ref, axis=-1)
    out_ref = probs_ref @ v

    logits_hat = (q @ k_hat.T) * scale
    probs_hat = softmax(logits_hat, axis=-1)
    out_hat = probs_hat @ v_hat

    rel_l2 = float(np.linalg.norm(out_hat - out_ref) / max(np.linalg.norm(out_ref), 1e-12))
    cos_sim = float(
        np.sum(out_hat * out_ref)
        / max(np.linalg.norm(out_hat) * np.linalg.norm(out_ref), 1e-12)
    )
    max_logit_err = float(np.max(np.abs(logits_hat - logits_ref)))
    mean_tvd = float(np.mean(0.5 * np.sum(np.abs(probs_hat - probs_ref), axis=-1)))
    return {
        "rel_l2": rel_l2,
        "cos_sim": cos_sim,
        "max_logit_err": max_logit_err,
        "mean_tvd": mean_tvd,
    }


def wire_bytes_per_layer(
    seq_len: int,
    n_kv_heads: int,
    head_dim: int,
    k_bits: int,
    v_bits: int,
    v_group_size: int = 32,
) -> float:
    """Exact RDMA wire payload in bytes per layer including FP16 scale/zero-point metadata."""
    elems = seq_len * n_kv_heads * head_dim
    payload_bytes = elems * (k_bits + v_bits) / 8.0
    k_meta = n_kv_heads * head_dim * 4.0
    v_groups = head_dim // v_group_size
    v_meta = seq_len * n_kv_heads * v_groups * 4.0
    return payload_bytes + k_meta + v_meta


@dataclass(frozen=True)
class DisaggClusterSpec:
    name: str
    num_layers: int = 80
    n_kv_heads: int = 8
    head_dim: int = 128
    model_params_b: float = 70.0
    # 8x B200 TP=8 prefill node @ 50% MFU of 4500 TFLOP/s/GPU = 18,000 TFLOP/s effective
    prefill_tflops: float = 18_000.0
    rdma_gb_s: float = 25.0         # 200 Gbps RoCEv2 / shared 400G IB per-request link (25 GB/s)
    rdma_rtt_ms: float = 0.015      # 15 us RDMA one-way latency per layer message


def simulate_pd_transfer(
    spec: DisaggClusterSpec,
    seq_len: int,
    k_bits: int,
    v_bits: int,
    pipelined: bool,
    v_group_size: int = 32,
) -> Dict[str, float]:
    """Compute Prefill-to-Decode TTFT and exposed RDMA stall for bulk vs layer-pipelined transfer."""
    flops_per_layer = 2.0 * (spec.model_params_b * 1e9 / spec.num_layers) * seq_len
    t_comp_layer_ms = (flops_per_layer / (spec.prefill_tflops * 1e12)) * 1e3

    bf16_layer_bytes = float(seq_len * spec.n_kv_heads * spec.head_dim * 4)
    if k_bits == 16 and v_bits == 16:
        b_layer = bf16_layer_bytes
    else:
        b_layer = wire_bytes_per_layer(
            seq_len, spec.n_kv_heads, spec.head_dim, k_bits, v_bits, v_group_size=v_group_size
        )
    t_net_layer_ms = (b_layer / (spec.rdma_gb_s * 1e9)) * 1e3 + spec.rdma_rtt_ms

    t_comp_total_ms = spec.num_layers * t_comp_layer_ms
    t_net_total_ms = spec.num_layers * t_net_layer_ms

    if pipelined:
        ttft_ms = t_comp_layer_ms + (spec.num_layers - 1) * max(t_comp_layer_ms, t_net_layer_ms) + t_net_layer_ms
    else:
        ttft_ms = t_comp_total_ms + t_net_total_ms

    exposed_net_ms = ttft_ms - t_comp_total_ms
    return {
        "total_wire_gb": (b_layer * spec.num_layers) / 1e9,
        "wire_compression_x": bf16_layer_bytes / b_layer,
        "t_comp_layer_ms": t_comp_layer_ms,
        "t_net_layer_ms": t_net_layer_ms,
        "t_comp_total_ms": t_comp_total_ms,
        "ttft_ms": ttft_ms,
        "exposed_net_ms": exposed_net_ms,
        "net_hidden_pct": max(0.0, (1.0 - exposed_net_ms / max(t_net_total_ms, 1e-9)) * 100.0),
    }


def run_benchmark_suite(seed: int = 42) -> Dict[str, object]:
    q, k, v = generate_outlier_kv(seq_len=512, head_dim=128, num_queries=16, outlier_sigma=12.0, seed=seed)

    # 1. Novel AsymKV-Wire-K4C-V2T-g32 (per-channel INT4 K + group-32 per-token INT2 V)
    k_4c = quantize_asymmetric_uniform(k, bits=4, axis=0)
    v_2t_g32 = quantize_per_token_group(v, bits=2, group_size=32)
    m_k4c_v2t = evaluate_attention_fidelity(q, k, v, k_4c, v_2t_g32)

    # 2. Novel AsymKV-Wire-K4C-V4T-FP4 (per-channel INT4 K + per-token FP4 E2M1 V)
    v_4t_fp4 = quantize_fp4_e2m1(v, axis=1)
    m_k4c_v4t = evaluate_attention_fidelity(q, k, v, k_4c, v_4t_fp4)

    # 3. Falsified Baseline: Sym-PerToken-INT2-KV (per-token INT2 on both K and V)
    k_2t = quantize_asymmetric_uniform(k, bits=2, axis=1)
    v_2t = quantize_asymmetric_uniform(v, bits=2, axis=1)
    m_sym_2t = evaluate_attention_fidelity(q, k, v, k_2t, v_2t)

    # 4. Falsified Baseline: PerTensor-Static-INT4-KV (global per-tensor INT4 on K and V)
    k_4g = quantize_asymmetric_uniform(k, bits=4, axis=None)
    v_4g = quantize_asymmetric_uniform(v, bits=4, axis=None)
    m_pertensor_4 = evaluate_attention_fidelity(q, k, v, k_4g, v_4g)

    # 5. Disaggregated P->D RDMA transfer at L=32,768 on 8x B200 TP=8 + 200 Gbps RoCEv2
    spec = DisaggClusterSpec(name="8xB200-TP8-200Gbps-RoCEv2")
    seq_len = 32_768
    rdma_bf16_bulk = simulate_pd_transfer(spec, seq_len, 16, 16, pipelined=False)
    rdma_bf16_pipe = simulate_pd_transfer(spec, seq_len, 16, 16, pipelined=True)
    rdma_k4c_v2t_pipe = simulate_pd_transfer(spec, seq_len, 4, 2, pipelined=True, v_group_size=32)
    rdma_k4c_v4t_pipe = simulate_pd_transfer(spec, seq_len, 4, 4, pipelined=True, v_group_size=128)

    return {
        "fidelity": {
            "k4c_v2t_g32": m_k4c_v2t,
            "k4c_v4t_fp4": m_k4c_v4t,
            "sym_int2_tok": m_sym_2t,
            "pertensor_int4": m_pertensor_4,
        },
        "rdma_32k": {
            "bf16_bulk": rdma_bf16_bulk,
            "bf16_pipe": rdma_bf16_pipe,
            "k4c_v2t_pipe": rdma_k4c_v2t_pipe,
            "k4c_v4t_pipe": rdma_k4c_v4t_pipe,
        },
    }
