"""Exact decode HBM memory, bandwidth roofline, and state-capacity theory.

Computes:
  1. Per-sequence state / KV-cache HBM footprint across L in {4K, 32K, 128K, 1M}.
  2. Batch-1 & Batched decode HBM bandwidth per token and H100 SXM roofline tok/s.
  3. Exact memory crossover sequence length L*_mem = (n_h * d_s) / (2 * n_kv).
  4. State-capacity information-theoretic & algebraic walls M*(d_h, d_s).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List

from models import HybridArchitectureConfig, build_hybrid_presets


@dataclass(frozen=True)
class HardwareSpec:
    name: str
    hbm_capacity_gb: float
    hbm_bw_tb_s: float
    bf16_tflops: float


H100_SXM = HardwareSpec(
    name="NVIDIA H100 SXM 80GB",
    hbm_capacity_gb=80.0,
    hbm_bw_tb_s=3.35,
    bf16_tflops=989.0,
)


def state_memory_bytes_per_seq(
    cfg: HybridArchitectureConfig,
    seq_len: int,
    bytes_per_elem: int = 2,
    conv_width: int = 4,
) -> Dict[str, int]:
    """Exact per-sequence recurrent state + KV-cache footprint in bytes.

    - Global attention layer: 2 * n_kv_heads * d_head * seq_len * bytes_per_elem
      (If cfg.shared_kv_attn is True, only 1 global KV cache is materialized.)
    - SWA layer: 2 * n_kv_heads * d_head * min(seq_len, swa_window) * bytes_per_elem
    - SSM / DeltaNet layer: (n_heads * d_head * d_state + d_model * conv_width) * bytes_per_elem
    """
    n_global_kv_caches = (
        1 if (cfg.shared_kv_attn and len(cfg.attn_layers) > 0) else len(cfg.attn_layers)
    )
    global_kv_bytes = n_global_kv_caches * 2 * cfg.n_kv_heads * cfg.d_head * seq_len * bytes_per_elem

    eff_swa_len = min(seq_len, cfg.swa_window) if cfg.swa_window > 0 else 0
    swa_kv_bytes = len(cfg.swa_layers) * 2 * cfg.n_kv_heads * cfg.d_head * eff_swa_len * bytes_per_elem

    per_ssm_state = (cfg.n_heads * cfg.d_head * cfg.d_state + cfg.d_model * conv_width) * bytes_per_elem
    ssm_state_bytes = cfg.n_ssm_layers * per_ssm_state

    return {
        "global_kv_bytes": global_kv_bytes,
        "swa_kv_bytes": swa_kv_bytes,
        "ssm_state_bytes": ssm_state_bytes,
        "total_bytes": global_kv_bytes + swa_kv_bytes + ssm_state_bytes,
    }


def decode_hbm_bytes_per_token(
    cfg: HybridArchitectureConfig,
    seq_len: int,
    batch_size: int = 1,
    model_params_billions: float = 7.5,
    bytes_per_elem: int = 2,
    conv_width: int = 4,
) -> Dict[str, float]:
    """Exact HBM bytes transferred per decode step across all sequences in a batch.

    - Model weights are read once per step (amortized across batch_size).
    - Global KV cache is read once per global attention layer (for shared_kv_attn,
      each attention invocation reads the shared KV cache unless fused across layers,
      so we count len(cfg.attn_layers) reads — conservative/unfused — while capacity is 1x).
    - SWA KV cache is read once per SWA layer over min(seq_len, swa_window) tokens.
    - SSM recurrent state is read AND written (2x state size) once per SSM layer.
    """
    weight_bytes = int(model_params_billions * 1e9 * bytes_per_elem)

    global_kv_read = (
        len(cfg.attn_layers) * 2 * cfg.n_kv_heads * cfg.d_head * seq_len * bytes_per_elem * batch_size
    )
    eff_swa_len = min(seq_len, cfg.swa_window) if cfg.swa_window > 0 else 0
    swa_kv_read = (
        len(cfg.swa_layers) * 2 * cfg.n_kv_heads * cfg.d_head * eff_swa_len * bytes_per_elem * batch_size
    )
    per_ssm_state = (cfg.n_heads * cfg.d_head * cfg.d_state + cfg.d_model * conv_width) * bytes_per_elem
    # Read + write recurrent state
    ssm_rw_bytes = cfg.n_ssm_layers * 2 * per_ssm_state * batch_size

    state_bw_bytes = global_kv_read + swa_kv_read + ssm_rw_bytes
    total_step_bytes = weight_bytes + state_bw_bytes
    return {
        "weight_bytes": float(weight_bytes),
        "state_bw_bytes": float(state_bw_bytes),
        "total_step_bytes": float(total_step_bytes),
        "bytes_per_generated_token": float(total_step_bytes) / float(batch_size),
    }


def memory_crossover_length(
    n_heads: int,
    d_state: int,
    n_kv_heads: int,
    d_head: int = 128,
    conv_width: int = 4,
    include_conv: bool = False,
) -> float:
    """Exact sequence length L*_mem where per-layer SSM state equals GQA KV-cache size.

    Without conv state:
        n_heads * d_head * d_state = 2 * n_kv_heads * d_head * L*_mem
        => L*_mem = (n_heads * d_state) / (2 * n_kv_heads)
    """
    num = float(n_heads * d_head * d_state)
    if include_conv:
        num += float(n_heads * d_head * conv_width)
    den = float(2 * n_kv_heads * d_head)
    return num / den


def state_capacity_walls(
    d_head: int,
    d_state: int,
    n_heads: int = 1,
    vocab_classes: int = 32,
    error_tol: float = 0.05,
    bits_per_state_elem: float = 16.0,
    bits_per_value: Optional[float] = None,
) -> Dict[str, float]:
    """Compute exact state-capacity walls M*(d_h, d_s) for linear-state models.

    Returns:
      - M_exact_per_head: d_s (exact zero-error rank limit for linear readout y = S q).
      - M_exact_total: n_heads * d_s (with disjoint head routing).
      - M_additive_sir1: d_s + 1 (where additive superposition SIR = d_s / (M - 1) hits 1.0).
      - M_additive_reliable: 1 + d_s / (2 * ln(C / delta)) (sub-Gaussian top-1 union bound).
      - M_info_bits: (n_heads * d_head * d_state * b_eff) / H(V) (Shannon bit-capacity wall).
    """
    h_v = math.log2(vocab_classes) if bits_per_value is None else float(bits_per_value)
    m_exact_per_head = float(d_state)
    m_exact_total = float(n_heads * d_state)
    m_add_sir1 = float(d_state + 1)
    m_add_reliable = 1.0 + float(d_state) / (2.0 * math.log(float(vocab_classes) / float(error_tol)))
    m_info_bits = float(n_heads * d_head * d_state * bits_per_state_elem) / h_v
    return {
        "M_exact_per_head": m_exact_per_head,
        "M_exact_total": m_exact_total,
        "M_additive_sir1": m_add_sir1,
        "M_additive_reliable": m_add_reliable,
        "M_info_bits": m_info_bits,
    }


def evaluate_roofline_sweep(
    seq_lens: List[int] = [4096, 32768, 131072, 1048576],
    hw: HardwareSpec = H100_SXM,
    model_params_billions: float = 7.5,
    bytes_per_elem: int = 2,
) -> List[Dict[str, object]]:
    """Run exact HBM footprint, max batch size, and H100 decode throughput sweep."""
    presets = build_hybrid_presets()
    weight_gb = model_params_billions * bytes_per_elem  # 15.0 GB for 7.5B BF16
    avail_state_gb = hw.hbm_capacity_gb - weight_gb - 5.0  # 5 GB activation/runtime headroom

    rows: List[Dict[str, object]] = []
    for L in seq_lens:
        full_cfg = presets[-1]
        full_mem = state_memory_bytes_per_seq(full_cfg, L, bytes_per_elem)["total_bytes"]
        full_bw = decode_hbm_bytes_per_token(full_cfg, L, batch_size=1, model_params_billions=model_params_billions)["total_step_bytes"]

        for cfg in presets:
            mem = state_memory_bytes_per_seq(cfg, L, bytes_per_elem)
            mem_gb = mem["total_bytes"] / (1024.0 ** 3)
            max_batch = int(avail_state_gb // mem_gb) if mem_gb > 0 else 0
            fits_single_gpu = mem_gb <= avail_state_gb

            bw_b1 = decode_hbm_bytes_per_token(
                cfg, L, batch_size=1, model_params_billions=model_params_billions
            )
            step_time_b1_ms = (bw_b1["total_step_bytes"] / (hw.hbm_bw_tb_s * 1e12)) * 1e3
            tok_s_b1 = 1e3 / step_time_b1_ms

            # Batched throughput at B=16 (if fits, else max_batch)
            b_eval = min(16, max(1, max_batch))
            bw_batched = decode_hbm_bytes_per_token(
                cfg, L, batch_size=b_eval, model_params_billions=model_params_billions
            )
            step_time_batched_ms = (bw_batched["total_step_bytes"] / (hw.hbm_bw_tb_s * 1e12)) * 1e3
            agg_tok_s = (b_eval * 1e3) / step_time_batched_ms if fits_single_gpu else 0.0

            rows.append(
                {
                    "seq_len": L,
                    "arch": cfg.name,
                    "attn_ratio": cfg.attn_ratio,
                    "state_mem_gb": mem_gb,
                    "mem_reduction_vs_full": full_mem / max(1, mem["total_bytes"]),
                    "fits_h100_80gb": fits_single_gpu,
                    "max_batch_h100": max_batch,
                    "b1_step_gb": bw_b1["total_step_bytes"] / 1e9,
                    "b1_tok_s": tok_s_b1,
                    "b1_speedup_vs_full": full_bw / bw_b1["total_step_bytes"],
                    "b16_eval_batch": b_eval if fits_single_gpu else 0,
                    "b16_agg_tok_s": agg_tok_s,
                }
            )
    return rows
