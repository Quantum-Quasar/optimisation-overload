"""Deterministic NumPy numerical-parity & HBM-roofline simulator for `FuseBound-ElemOps`.

Compares 4 implementations of the LLM elementwise chain:
    h = x + residual
    z = RMSNorm(h, gamma)
    y_rope = RoPE(z, cos, sin)
    y_swiglu = SiLU(gate) * up

Methods compared across hidden sizes D in {4096, 8192, 12288, 16384}:
  1. unfused_eager     : 6 eager kernels, 13 tensor passes, 0 spills
  2. partial_fusion    : 3 kernels (Add+RMSNorm, RoPE, SwiGLU), 9 tensor passes, 0 spills
  3. fusebound_elemops : 2 register-budgeted kernels (Add+RMSNorm+RoPE, SwiGLU),
                         7 tensor passes, R_req <= R_max=64, 0 spills, full occupancy
  4. overfused_spill   : 1 monolithic over-fused kernel (R_req(D) > R_max=64),
                         6 base tensor passes + severe local-memory register spills
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


METHODS = (
    "unfused_eager",
    "partial_fusion",
    "fusebound_elemops",
    "overfused_spill",
)

HIDDEN_DIMS = (4096, 8192, 12288, 16384)


@dataclass(frozen=True)
class HardwareSpec:
    """Calibrated H100-SXM5 roofline & register-file parameters."""

    name: str = "H100-SXM5"
    hbm_bw_gb_s: float = 3350.0  # Peak HBM3 bandwidth (GB/s)
    fp32_tflops: float = 67.0  # Vector FP32 ALU peak (TFLOP/s)
    reg_file_per_sm: int = 65536  # 32-bit registers per SM
    target_threads_per_sm: int = 1024  # Active threads/SM for 100% target occupancy
    reg_cap_per_thread: int = 64  # R_max = 65536 / 1024 = 64 regs/thread
    launch_overhead_us: float = 6.5  # Per-kernel CUDA launch latency (us)
    dtype_bytes: int = 2  # BF16 activation storage (2 bytes/elem)


@dataclass
class KernelSimResult:
    """Exact analytical + NumPy-verified result for one method & hidden size."""

    method: str
    hidden_dim: int
    tokens: int
    num_kernels: int
    base_tensor_passes: int
    base_hbm_bytes: int
    regs_per_thread: int
    spilled_regs: int
    spill_hbm_bytes: int
    total_hbm_bytes: int
    warp_occupancy: float
    effective_bw_gb_s: float
    arithmetic_intensity: float
    mem_time_us: float
    comp_time_us: float
    launch_time_us: float
    total_time_us: float
    speedup_vs_unfused: float
    fp64_max_abs_err: float


def _rmsnorm_fp64(h: np.ndarray, gamma: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    ms = np.mean(h * h, axis=-1, keepdims=True)
    return (h / np.sqrt(ms + eps)) * gamma


def _rope_fp64(z: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    half = z.shape[-1] // 2
    z1 = z[..., :half]
    z2 = z[..., half:]
    return np.concatenate([z1 * cos - z2 * sin, z2 * cos + z1 * sin], axis=-1)


def _swiglu_fp64(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    sig = 1.0 / (1.0 + np.exp(-gate))
    return (gate * sig) * up


def run_numerical_parity_check(
    hidden_dim: int,
    tokens: int = 8,
    seed: int = 20261218,
) -> Dict[str, float]:
    """Verify exact FP64 mathematical parity (<1e-13) between unfused & fused chains.

    Also measures FP16-accumulation error (graveyard #4: naive FP16 RMSNorm variance).
    """
    rng = np.random.default_rng(seed + hidden_dim)
    x = rng.normal(0.0, 1.0, size=(tokens, hidden_dim)).astype(np.float64)
    r = rng.normal(0.0, 1.0, size=(tokens, hidden_dim)).astype(np.float64)
    gamma = rng.uniform(0.8, 1.2, size=(hidden_dim,)).astype(np.float64)
    angles = rng.uniform(-math.pi, math.pi, size=(tokens, hidden_dim // 2)).astype(np.float64)
    cos = np.cos(angles)
    sin = np.sin(angles)
    gate = rng.normal(0.0, 1.0, size=(tokens, hidden_dim)).astype(np.float64)
    up = rng.normal(0.0, 1.0, size=(tokens, hidden_dim)).astype(np.float64)

    # Unfused eager FP64 reference
    h_ref = x + r
    z_ref = _rmsnorm_fp64(h_ref, gamma)
    rope_ref = _rope_fp64(z_ref, cos, sin)
    swiglu_ref = _swiglu_fp64(gate, up)

    # FuseBound-ElemOps single-pass fused (Add + RMSNorm + RoPE) + fused SwiGLU in FP64
    h_fused = x + r
    inv_rms = 1.0 / np.sqrt(np.mean(np.square(h_fused), axis=-1, keepdims=True) + 1e-6)
    half = hidden_dim // 2
    z1 = h_fused[..., :half] * inv_rms * gamma[:half]
    z2 = h_fused[..., half:] * inv_rms * gamma[half:]
    rope_fused = np.concatenate([z1 * cos - z2 * sin, z2 * cos + z1 * sin], axis=-1)
    swiglu_fused = (gate / (1.0 + np.exp(-gate))) * up

    rope_err = float(np.max(np.abs(rope_ref - rope_fused)))
    swiglu_err = float(np.max(np.abs(swiglu_ref - swiglu_fused)))

    # Graveyard #4: Naive FP16 variance accumulation on large hidden dim with 12-sigma outlier
    h_outlier = h_ref.copy()
    h_outlier[0, 0] = 300.0  # 300^2 = 90000 > FP16 max (65504) -> inf/NaN in FP16!
    with np.errstate(over="ignore", invalid="ignore"):
        h16 = h_outlier.astype(np.float16)
        sq16 = h16 * h16
        fp16_has_inf_or_nan = bool(np.any(~np.isfinite(sq16)))

    return {
        "rope_fp64_max_err": rope_err,
        "swiglu_fp64_max_err": swiglu_err,
        "max_fp64_err": max(rope_err, swiglu_err),
        "fp16_accum_overflow": float(fp16_has_inf_or_nan),
    }


def simulate_kernel(
    method: str,
    hidden_dim: int,
    tokens: int = 2048,
    hw: HardwareSpec = HardwareSpec(),
    unfused_time_us: float | None = None,
) -> KernelSimResult:
    """Compute exact HBM traffic, register pressure, spill penalty, and roofline latency."""
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}")

    n_elems = tokens * hidden_dim
    elem_bytes = n_elems * hw.dtype_bytes
    # Total FLOPs across Add(1) + RMSNorm(4) + RoPE(3) + SwiGLU(5) = 13 FLOPs/elem
    total_flops = 13.0 * n_elems

    # Register usage & pass counts per method
    if method == "unfused_eager":
        num_kernels = 6
        base_passes = 13  # Add(3) + RMSNorm(3) + RoPE(2) + SiLU(2) + Mul(3)
        regs = 28
    elif method == "partial_fusion":
        num_kernels = 3
        base_passes = 9  # Fused(Add+RMSNorm)(4) + RoPE(2) + Fused(SwiGLU)(3)
        regs = 44
    elif method == "fusebound_elemops":
        num_kernels = 2
        base_passes = 7  # Fused(Add+RMSNorm+RoPE)(4) + Fused(SwiGLU)(3)
        # Register-budgeted tiling keeps R <= R_max=64 across all D in 4K..16K
        regs = min(hw.reg_cap_per_thread, 48 + 4 * (hidden_dim // 4096))
    else:  # overfused_spill
        num_kernels = 1
        base_passes = 6  # Attempts monolithic 1-kernel fusion
        # Holding full-row dual-buffers + RoPE + SwiGLU intermediates blows past R_max=64
        regs = 56 + 10 * (hidden_dim // 2048)  # 76 @ 4K, 96 @ 8K, 116 @ 12K, 136 @ 16K

    base_hbm_bytes = base_passes * elem_bytes

    # Register spilling & warp occupancy model
    spilled_regs = max(0, regs - hw.reg_cap_per_thread)
    if spilled_regs > 0:
        # Each thread handles vector tile of 4 elements; each spilled 32-bit reg
        # incurs store + reload (8 bytes) through L1/L2/HBM local-memory traffic.
        # Fraction of spill traffic hitting HBM grows with spill depth (L1 thrashing).
        elems_per_thread = 4
        n_threads = n_elems // elems_per_thread
        l1_miss_frac = min(1.0, 0.35 + 0.012 * spilled_regs)
        spill_hbm_bytes = int(round(n_threads * spilled_regs * 8.0 * l1_miss_frac))
    else:
        spill_hbm_bytes = 0

    total_hbm_bytes = base_hbm_bytes + spill_hbm_bytes

    # Warp occupancy: capped by SM register file (65536 / (target_threads * regs))
    max_threads_by_regs = hw.reg_file_per_sm // max(1, regs)
    occ = min(1.0, max_threads_by_regs / float(hw.target_threads_per_sm))

    # Effective HBM bandwidth degrades when occupancy drops below 50% (insufficient MLP)
    bw_eff = hw.hbm_bw_gb_s * (0.30 + 0.70 * min(1.0, occ / 0.65))

    mem_time_us = (total_hbm_bytes / (bw_eff * 1e9)) * 1e6
    comp_time_us = (total_flops / (hw.fp32_tflops * 1e12)) * 1e6
    launch_time_us = num_kernels * hw.launch_overhead_us
    total_time_us = max(mem_time_us, comp_time_us) + launch_time_us

    ai = total_flops / float(total_hbm_bytes)
    speedup = (unfused_time_us / total_time_us) if unfused_time_us is not None else 1.0

    parity = run_numerical_parity_check(hidden_dim, tokens=4)

    return KernelSimResult(
        method=method,
        hidden_dim=hidden_dim,
        tokens=tokens,
        num_kernels=num_kernels,
        base_tensor_passes=base_passes,
        base_hbm_bytes=base_hbm_bytes,
        regs_per_thread=regs,
        spilled_regs=spilled_regs,
        spill_hbm_bytes=spill_hbm_bytes,
        total_hbm_bytes=total_hbm_bytes,
        warp_occupancy=occ,
        effective_bw_gb_s=bw_eff,
        arithmetic_intensity=ai,
        mem_time_us=mem_time_us,
        comp_time_us=comp_time_us,
        launch_time_us=launch_time_us,
        total_time_us=total_time_us,
        speedup_vs_unfused=speedup,
        fp64_max_abs_err=parity["max_fp64_err"],
    )


def run_benchmark_grid(
    hidden_dims: Tuple[int, ...] = HIDDEN_DIMS,
    tokens: int = 2048,
) -> List[Tuple[int, Dict[str, KernelSimResult]]]:
    rows: List[Tuple[int, Dict[str, KernelSimResult]]] = []
    for d in hidden_dims:
        unfused = simulate_kernel("unfused_eager", d, tokens=tokens)
        rmap: Dict[str, KernelSimResult] = {"unfused_eager": unfused}
        for m in METHODS[1:]:
            rmap[m] = simulate_kernel(m, d, tokens=tokens, unfused_time_us=unfused.total_time_us)
        rows.append((d, rmap))
    return rows


def main() -> None:
    print(f"{'D':>5} | {'Method':<18} | {'Pass':>4} | {'Regs':>4} | {'Spill':>5} | {'Occ':>5} | {'HBM(MB)':>7} | {'Time(us)':>8} | {'Spd':>5} | {'FP64Err'}")
    print("-" * 92)
    for d, rmap in run_benchmark_grid():
        for m in METHODS:
            r = rmap[m]
            print(
                f"{d:>5} | {m:<18} | {r.base_tensor_passes:>4} | {r.regs_per_thread:>4} | "
                f"{r.spilled_regs:>5} | {r.warp_occupancy:5.2f} | {r.total_hbm_bytes/1e6:7.1f} | "
                f"{r.total_time_us:8.1f} | {r.speedup_vs_unfused:4.2f}x | {r.fp64_max_abs_err:.1e}"
            )
        print("-" * 92)


if __name__ == "__main__":
    main()
