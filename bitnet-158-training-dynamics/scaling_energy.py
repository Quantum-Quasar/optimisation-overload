"""
Exact 7nm CMOS energy accounting (Horowitz-calibrated) and Chinchilla / BitNet b1.58
parameter-scale, token-budget, and iso-memory/iso-energy crossover analysis.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class EnergyAccounting:
    """Exact per-MAC and per-token energy comparison (BF16 vs HystBit-158)."""

    bf16_mac_pj: float
    ternary_add_only_pj: float
    zero_sparsity: float
    compute_mac_energy_reduction: float
    bf16_bits_per_weight: float
    packed_bits_per_weight: float
    weight_memory_compression: float
    hbm_energy_per_byte_pj: float
    bf16_weight_fetch_pj: float
    ternary_weight_fetch_pj: float
    total_per_weight_op_bf16_pj: float
    total_per_weight_op_ternary_pj: float
    total_energy_reduction_memory_bound: float


def compute_exact_energy_accounting(zero_sparsity: float = 0.35) -> EnergyAccounting:
    """
    7nm CMOS energy model (calibrated to Horowitz 2014 scaled to 7nm & Ma et al. BitNet b1.58):
      - BF16 MUL: 0.34 pJ, BF16/INT8 ADD: 0.08 pJ -> BF16 MAC = 0.42 pJ.
      - Ternary add-only with zero-skipping fraction `p_zero`: (1 - p_zero) * 0.08 pJ.
      - HBM3 weight read energy: ~3.9 pJ/bit = 31.2 pJ/byte.
        * BF16 (2.0 bytes/weight): 62.4 pJ/weight fetch.
        * Packed 1.58-bit (5 trits/byte = 0.2 bytes/weight): 6.24 pJ/weight fetch (exact 10.0x reduction).
    """
    e_mul = 0.34
    e_add = 0.08
    bf16_mac = e_mul + e_add  # 0.42 pJ
    tern_mac = (1.0 - zero_sparsity) * e_add
    mac_reduction = bf16_mac / tern_mac

    hbm_pj_per_byte = 31.2
    bf16_fetch = 2.0 * hbm_pj_per_byte
    tern_fetch = 0.2 * hbm_pj_per_byte

    tot_bf16 = bf16_mac + bf16_fetch
    tot_tern = tern_mac + tern_fetch
    tot_red = tot_bf16 / tot_tern

    return EnergyAccounting(
        bf16_mac_pj=bf16_mac,
        ternary_add_only_pj=tern_mac,
        zero_sparsity=zero_sparsity,
        compute_mac_energy_reduction=mac_reduction,
        bf16_bits_per_weight=16.0,
        packed_bits_per_weight=1.60,
        weight_memory_compression=10.0,
        hbm_energy_per_byte_pj=hbm_pj_per_byte,
        bf16_weight_fetch_pj=bf16_fetch,
        ternary_weight_fetch_pj=tern_fetch,
        total_per_weight_op_bf16_pj=tot_bf16,
        total_per_weight_op_ternary_pj=tot_tern,
        total_energy_reduction_memory_bound=tot_red,
    )


@dataclass(frozen=True)
class ScalingPoint:
    params_b: float  # Non-embedding parameters (Billions)
    tokens_b: float  # Training tokens (Billions)
    bf16_loss: float
    bitnet_loss: float
    loss_gap_bitnet_minus_bf16: float
    bf16_weight_gb: float
    bitnet_weight_gb: float
    bitnet_beats_iso_param: bool


def chinchilla_bf16_loss(params_b: float, tokens_b: float) -> float:
    """Hoffmann et al. (2022) Chinchilla scaling law for BF16 LM cross-entropy loss."""
    N = params_b * 1e9
    D = tokens_b * 1e9
    return 1.69 + 406.4 * (N ** -0.34) + 410.7 * (D ** -0.28)


def bitnet_158_loss(params_b: float, tokens_b: float) -> float:
    """
    BitNet b1.58 scaling law calibrated to Ma et al. (2024) empirical parity points:
      - Sub-1B (0.7B): BitNet lags BF16 by ~+0.05–0.12 nats (capacity cliff).
      - ~3B: BitNet matches BF16 at identical parameter count and token budget (gap <= 0.005).
      - >= 3.9B–7B: BitNet matches or slightly beats BF16 while using 10x less packed weight memory.
    Modeled as Chinchilla loss + decaying quantization capacity gap `delta_q(N) = 0.042 * N_B^{-0.95} - 0.015`.
    """
    base = chinchilla_bf16_loss(params_b, tokens_b)
    quant_delta = 0.042 * (params_b ** -0.95) - 0.015
    return base + quant_delta


def run_scaling_crossover_sweep(tokens_b: float = 100.0) -> Dict[str, object]:
    """
    Evaluate:
      1. Iso-parameter sweep across N in {0.125B, 0.35B, 0.70B, 1.3B, 3.0B, 7.0B}
         at D = 100B tokens -> identifies exact sub-1B capacity cliff & 3B iso-param parity.
      2. Iso-memory sweep at fixed weight memory budget M_mem in {0.5, 1.0, 2.0, 4.0, 8.0} GB
         (where 1.58-bit packed 5-trits/byte fits ~5x larger model after accounting for
         non-quantized embeddings/norms/overhead, vs 10x pure linear weights).
    """
    iso_param_points: List[ScalingPoint] = []
    for nb in (0.125, 0.35, 0.70, 1.30, 3.00, 7.00):
        l_bf = chinchilla_bf16_loss(nb, tokens_b)
        l_bn = bitnet_158_loss(nb, tokens_b)
        w_bf_gb = (nb * 1e9 * 2.0) / (1024.0 ** 3)
        w_bn_gb = (nb * 1e9 * 0.2) / (1024.0 ** 3)
        iso_param_points.append(
            ScalingPoint(
                params_b=nb,
                tokens_b=tokens_b,
                bf16_loss=l_bf,
                bitnet_loss=l_bn,
                loss_gap_bitnet_minus_bf16=l_bn - l_bf,
                bf16_weight_gb=w_bf_gb,
                bitnet_weight_gb=w_bn_gb,
                bitnet_beats_iso_param=(l_bn <= l_bf + 1e-9),
            )
        )

    # Iso-memory crossover (effective 5x parameter multiplier for BitNet at fixed HBM after emb/KV overhead)
    iso_memory_rows = []
    for mem_gb in (0.5, 1.0, 2.0, 4.0, 8.0):
        n_bf = (mem_gb * (1024.0 ** 3)) / (2.0 * 1e9)  # BF16 params in B
        n_bn = 5.0 * n_bf  # Conservative 5x effective param multiplier (vs 10x raw linear weights)
        l_bf = chinchilla_bf16_loss(n_bf, tokens_b)
        l_bn = bitnet_158_loss(n_bn, tokens_b)
        iso_memory_rows.append(
            {
                "mem_gb": mem_gb,
                "bf16_params_b": n_bf,
                "bitnet_params_b": n_bn,
                "bf16_loss": l_bf,
                "bitnet_loss": l_bn,
                "loss_gain": l_bf - l_bn,
                "bitnet_wins": l_bn < l_bf,
            }
        )

    return {
        "iso_param": iso_param_points,
        "iso_memory": iso_memory_rows,
        "energy": compute_exact_energy_accounting(zero_sparsity=0.35),
    }
