"""Analytical FLOP, HBM state-memory, and wall-clock roofline model for second-order optimizers.

Calibrated to NVIDIA H100 SXM5 (BF16 Tensor Core 989 TFLOPS, FP32 67 TFLOPS, 3.35 TB/s HBM3, 80 GiB HBM).
Covers:
1. Amortized per-step cost C_step(T) = C_fwd_bwd + C_inv / T.
2. Closed-form optimal amortization frequency T*_inv minimizing total wall-clock to target loss.
3. Kronecker preconditioner HBM memory & eigh FLOP scaling vs full Hessian and block-diagonal
   max_precond_dim=1024 splitting across layer widths d in [512, 16384].
"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class HardwareSpec:
    name: str = "H100-SXM5-80GB"
    bf16_tflops: float = 989.0
    fp32_tflops: float = 67.0
    hbm_bw_tb_s: float = 3.35
    hbm_cap_gb: float = 80.0
    # Practical sustained efficiency for dense matmul vs symmetric eigh
    gemm_eff: float = 0.55
    eigh_eff: float = 0.18


H100 = HardwareSpec()


def optimal_amortization_frequency(c_fwd_bwd: float, c_inv: float, staleness_gamma: float) -> float:
    """Closed-form T*_inv minimizing total wall-clock N_0 * (1 + gamma*(T-1)) * (C_0 + C_inv/T).

    Taking d/dT [ (1 + gamma*(T - 1)) * (C_0 + C_inv / T) ] = 0 yields:
        gamma * C_0 - (1 - gamma) * C_inv / T^2 = 0
        => T* = sqrt( C_inv * (1 - gamma) / (gamma * C_0) )
    """
    if staleness_gamma <= 0.0:
        return float("inf")
    if staleness_gamma >= 1.0:
        return 1.0
    t_star = math.sqrt((c_inv * (1.0 - staleness_gamma)) / (staleness_gamma * c_fwd_bwd))
    return max(1.0, t_star)


def amortized_step_cost(c_fwd_bwd: float, c_inv: float, t_inv: float) -> float:
    """Exact amortized per-step time C_step(T) = C_0 + C_inv / T."""
    return c_fwd_bwd + c_inv / max(1.0, t_inv)


def block_factor_stats(dim: int, max_precond_dim: int | None) -> tuple[int, int, float]:
    """Return (num_blocks, elements_per_factor, eigh_flops_per_factor) for a dim x dim Kronecker factor.

    Standard symmetric eigendecomposition (LAPACK syevd / tridiagonalization + divide-and-conquer)
    requires ~ (26/3) * n^3 FP32 FLOPs.
    """
    if max_precond_dim is None or dim <= max_precond_dim:
        return 1, dim * dim, (26.0 / 3.0) * (dim ** 3)
    # Split into ceil(dim / b) blocks
    full_blocks = dim // max_precond_dim
    rem = dim % max_precond_dim
    elems = full_blocks * (max_precond_dim ** 2) + (rem ** 2)
    flops = full_blocks * (26.0 / 3.0) * (max_precond_dim ** 3) + (26.0 / 3.0) * (rem ** 3)
    n_blocks = full_blocks + (1 if rem > 0 else 0)
    return n_blocks, elems, flops


def transformer_layer_memory_and_flops(
    d_model: int,
    n_layers: int = 32,
    ffn_mult: int = 4,
    max_precond_dim: int | None = None,
    hw: HardwareSpec = H100,
    tokens_per_step: int = 4096,
) -> dict[str, float]:
    """Compute per-layer and full-model Shampoo/SOAP state memory (GB) and eigh wall-clock (ms).

    Each Transformer layer has:
    - 4 attention matrices of shape (d, d)
    - 2 FFN matrices of shape (ffn_mult*d, d) and (d, ffn_mult*d)
    Total parameters per layer: (4 + 2*ffn_mult) * d^2 = 12 * d^2 (for ffn_mult=4).
    Each matrix stores L, R accumulators AND Q_L/L^(-1/4), Q_R/R^(-1/4) in FP32 (2x factor count).
    """
    d_ff = ffn_mult * d_model
    # Shapes of 2D weight matrices in one layer
    shapes = [(d_model, d_model)] * 4 + [(d_ff, d_model), (d_model, d_ff)]

    layer_params = sum(m * n for m, n in shapes)
    total_params = layer_params * n_layers

    # Full Hessian would be sum((m*n)^2) elements per layer
    full_hessian_elems_layer = sum((m * n) ** 2 for m, n in shapes)

    factor_elems_layer = 0
    eigh_flops_layer = 0.0
    max_single_factor_bytes = 0

    for m, n in shapes:
        _, em, fm = block_factor_stats(m, max_precond_dim)
        _, en, fn = block_factor_stats(n, max_precond_dim)
        # 2x because we store both accumulator (L, R) and inverse/eigenbasis (L^-1/4 or Q_L)
        factor_elems_layer += 2 * (em + en)
        eigh_flops_layer += fm + fn
        max_single_factor_bytes = max(max_single_factor_bytes, em * 4, en * 4)

    # AdamW state: m, v in FP32 (8 bytes/param)
    adamw_state_gb = (total_params * 8.0) / (1024.0 ** 3)
    # Shampoo/SOAP Kronecker state (FP32, 4 bytes/elem) + AdamW m, v
    kronecker_only_gb = (factor_elems_layer * n_layers * 4.0) / (1024.0 ** 3)
    total_soap_state_gb = adamw_state_gb + kronecker_only_gb

    # Forward + backward compute time per step (6 * P * tokens BF16 FLOPs)
    fwd_bwd_flops = 6.0 * total_params * tokens_per_step
    c_fwd_bwd_ms = (fwd_bwd_flops / (hw.bf16_tflops * 1e12 * hw.gemm_eff)) * 1e3

    # Full-model eigh refresh time (FP32)
    total_eigh_flops = eigh_flops_layer * n_layers
    c_inv_ms = (total_eigh_flops / (hw.fp32_tflops * 1e12 * hw.eigh_eff)) * 1e3

    return {
        "d_model": float(d_model),
        "d_ff": float(d_ff),
        "n_layers": float(n_layers),
        "max_precond_dim": float(max_precond_dim) if max_precond_dim is not None else float(d_ff),
        "total_params_b": total_params / 1e9,
        "full_hessian_tb_layer": (full_hessian_elems_layer * 4.0) / (1024.0 ** 4),
        "adamw_state_gb": adamw_state_gb,
        "kronecker_state_gb": kronecker_only_gb,
        "total_soap_state_gb": total_soap_state_gb,
        "max_single_factor_mb": max_single_factor_bytes / (1024.0 ** 2),
        "oom_80gb_single_gpu": float(total_soap_state_gb > hw.hbm_cap_gb),
        "c_fwd_bwd_ms": c_fwd_bwd_ms,
        "c_inv_ms": c_inv_ms,
        "t1_overhead_ratio": c_inv_ms / max(c_fwd_bwd_ms, 1e-9),
    }
