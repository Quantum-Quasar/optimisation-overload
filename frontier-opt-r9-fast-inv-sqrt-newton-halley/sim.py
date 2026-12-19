"""
IEEE-754 Bit-Level Seed (Quake/Lomont) + Newton-Raphson & Halley Cubic-Convergence
1/sqrt(x) for Transformer RMSNorm.

Deterministic NumPy implementation comparing:
  1. Hardware reference: 1.0 / np.sqrt(x) (uses slow SFU sqrt + div instructions)
  2. IEEE-754 bit-hack seeds: Quake III (0x5f3759df), Lomont FP32 (0x5f375a86),
     and FP64 (0x5fe6eb50c7b537a9)
  3. Division-free Newton-Raphson refinement (quadratic convergence, O(e^2))
  4. Division-free Halley / 2nd-order Householder refinement (cubic convergence, O(e^3))
  5. End-to-end Transformer RMSNorm (tokens=2048, hidden=4096) with zero sqrt/div instructions
"""

from __future__ import annotations

import time
from typing import Dict, Tuple

import numpy as np

# Magic IEEE-754 bit-hack constants
QUAKE_FP32_MAGIC = np.uint32(0x5F3759DF)
LOMONT_FP32_MAGIC = np.uint32(0x5F375A86)
# Optimal 0-step minimax constant (Minimizes raw seed error before any refinement)
LOMONT_FP32_0STEP = np.uint32(0x5F37642F)
LOMONT_FP64_MAGIC = np.uint64(0x5FE6EB50C7B537A9)


# =============================================================================
# 1. Vectorized IEEE-754 Bit-Hack Seeds & Division-Free Refinements
# =============================================================================

def seed_fp32(x: np.ndarray, magic: np.uint32 = LOMONT_FP32_MAGIC) -> np.ndarray:
    """IEEE-754 binary32 bit-reinterpretation seed: y0 = float(magic - (bits(x) >> 1))."""
    x32 = np.ascontiguousarray(x, dtype=np.float32)
    i = x32.view(np.uint32)
    y_bits = magic - (i >> np.uint32(1))
    return y_bits.view(np.float32)


def seed_fp64(x: np.ndarray, magic: np.uint64 = LOMONT_FP64_MAGIC) -> np.ndarray:
    """IEEE-754 binary64 bit-reinterpretation seed: y0 = double(magic - (bits(x) >> 1))."""
    x64 = np.ascontiguousarray(x, dtype=np.float64)
    i = x64.view(np.uint64)
    y_bits = magic - (i >> np.uint64(1))
    return y_bits.view(np.float64)


def newton_step(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Division-free Newton-Raphson step for f(y)=1/y^2 - x (quadratic convergence O(e^2))."""
    dt = y.dtype
    c15 = np.array(1.5, dtype=dt)
    c05 = np.array(0.5, dtype=dt)
    return y * (c15 - c05 * x * y * y)


def halley_step(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Division-free Halley / 2nd-order Householder step (cubic convergence O(e^3)):
      u = x * y^2
      y_new = y * (15/8 - 10/8 * u + 3/8 * u^2) = y * (1.875 + u * (-1.25 + 0.375 * u))
    Uses 0 divisions and 0 sqrts.
    """
    dt = y.dtype
    c1 = np.array(1.875, dtype=dt)
    c2 = np.array(-1.25, dtype=dt)
    c3 = np.array(0.375, dtype=dt)
    u = x * (y * y)
    return y * (c1 + u * (c2 + c3 * u))


def fast_inv_sqrt_fp32(
    x: np.ndarray,
    method: str = "halley1",
    magic: np.uint32 = LOMONT_FP32_MAGIC,
) -> np.ndarray:
    """
    Compute 1/sqrt(x) in FP32 with ZERO sqrt and ZERO div instructions.
    Methods: 'seed', 'newton1', 'newton2', 'halley1', 'halley2'.
    """
    x32 = np.ascontiguousarray(x, dtype=np.float32)
    y = seed_fp32(x32, magic=magic)
    if method == "seed":
        return y
    if method == "newton1":
        return newton_step(x32, y)
    if method == "newton2":
        return newton_step(x32, newton_step(x32, y))
    if method == "halley1":
        return halley_step(x32, y)
    if method == "halley2":
        return halley_step(x32, halley_step(x32, y))
    raise ValueError(f"Unknown method: {method}")


def fast_inv_sqrt_fp64(
    x: np.ndarray,
    method: str = "halley2",
    magic: np.uint64 = LOMONT_FP64_MAGIC,
) -> np.ndarray:
    """
    Compute 1/sqrt(x) in FP64 with ZERO sqrt and ZERO div instructions.
    Methods: 'seed', 'newton1', 'newton2', 'newton3', 'newton4', 'halley1', 'halley2', 'halley3'.
    """
    x64 = np.ascontiguousarray(x, dtype=np.float64)
    y = seed_fp64(x64, magic=magic)
    if method == "seed":
        return y
    if method.startswith("newton"):
        steps = int(method[6:])
        for _ in range(steps):
            y = newton_step(x64, y)
        return y
    if method.startswith("halley"):
        steps = int(method[6:])
        for _ in range(steps):
            y = halley_step(x64, y)
        return y
    raise ValueError(f"Unknown method: {method}")


# =============================================================================
# 2. ULP & Relative Error Metrics
# =============================================================================

def measure_error_fp32(x32: np.ndarray, y32: np.ndarray) -> Dict[str, float]:
    """Compare FP32 approximation against exact FP64 1/sqrt(x)."""
    ref64 = 1.0 / np.sqrt(x32.astype(np.float64))
    ref32 = ref64.astype(np.float32)
    rel_err = np.abs(y32.astype(np.float64) - ref64) / ref64
    # Exact IEEE-754 ULP distance for positive normals
    ulp = np.abs(y32.view(np.int32).astype(np.int64) - ref32.view(np.int32).astype(np.int64))
    return {
        "max_rel_err": float(np.max(rel_err)),
        "mean_rel_err": float(np.mean(rel_err)),
        "max_ulp": int(np.max(ulp)),
        "mean_ulp": float(np.mean(ulp)),
    }


def measure_error_fp64(x64: np.ndarray, y64: np.ndarray) -> Dict[str, float]:
    """Compare FP64 approximation against exact FP64 1/sqrt(x)."""
    ref64 = 1.0 / np.sqrt(x64)
    rel_err = np.abs(y64 - ref64) / ref64
    ulp = np.abs(y64.view(np.int64) - ref64.view(np.int64))
    return {
        "max_rel_err": float(np.max(rel_err)),
        "mean_rel_err": float(np.mean(rel_err)),
        "max_ulp": int(np.max(ulp)),
        "mean_ulp": float(np.mean(ulp)),
    }


# =============================================================================
# 3. Transformer RMSNorm (Reference sqrt+div vs Zero-Division Bit-Hack + Halley)
# =============================================================================

def rmsnorm_reference(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Standard RMSNorm using hardware sqrt + div: x * (1 / sqrt(mean(x^2) + eps)) * weight."""
    dt = x.dtype
    ms = np.mean(x * x, axis=-1, keepdims=True) + np.array(eps, dtype=dt)
    inv_rms = np.array(1.0, dtype=dt) / np.sqrt(ms)
    return (x * inv_rms) * weight


def rmsnorm_fast_inv_sqrt(
    x: np.ndarray,
    weight: np.ndarray,
    eps: float = 1e-6,
    method: str = "halley2",
) -> np.ndarray:
    """Zero-division, zero-sqrt Transformer RMSNorm via IEEE-754 bit-hack + Newton/Halley."""
    dt = x.dtype
    ms = np.mean(x * x, axis=-1, keepdims=True) + np.array(eps, dtype=dt)
    if dt == np.float32:
        inv_rms = fast_inv_sqrt_fp32(ms, method=method)
    else:
        inv_rms = fast_inv_sqrt_fp64(ms, method=method)
    return (x * inv_rms) * weight


# =============================================================================
# 4. Full Benchmark Suite
# =============================================================================

def run_benchmark(seed: int = 2026) -> Dict[str, object]:
    """Evaluate FP32/FP64 accuracy across decades, Lomont vs Quake, and RMSNorm (2048 x 4096)."""
    # 1. FP32 sweep across 60 decades [1e-30, 1e30] (200,000 log-spaced samples)
    x_fp32 = np.geomspace(1e-30, 1e30, 200_000, dtype=np.float64).astype(np.float32)

    fp32_methods = {}
    for name, magic in [
        ("quake_seed", QUAKE_FP32_MAGIC),
        ("lomont_seed", LOMONT_FP32_MAGIC),
        ("quake_newton1", QUAKE_FP32_MAGIC),
        ("lomont_newton1", LOMONT_FP32_MAGIC),
        ("lomont_newton2", LOMONT_FP32_MAGIC),
        ("lomont_halley1", LOMONT_FP32_MAGIC),
        ("lomont_halley2", LOMONT_FP32_MAGIC),
    ]:
        mode = name.split("_")[1]
        y = fast_inv_sqrt_fp32(x_fp32, method=mode, magic=magic)
        fp32_methods[name] = measure_error_fp32(x_fp32, y)

    # 2. FP64 sweep across 300 decades [1e-150, 1e150] (100,000 log-spaced samples)
    x_fp64 = np.geomspace(1e-150, 1e150, 100_000, dtype=np.float64)
    fp64_methods = {}
    for mode in ("seed", "newton1", "newton2", "newton3", "newton4", "halley1", "halley2", "halley3"):
        y = fast_inv_sqrt_fp64(x_fp64, method=mode)
        fp64_methods[mode] = measure_error_fp64(x_fp64, y)

    # 3. Transformer RMSNorm benchmark (tokens=2048, hidden=4096) in FP32 and FP64
    rng = np.random.default_rng(seed)
    tokens, hidden = 2048, 4096
    X32 = rng.standard_normal((tokens, hidden)).astype(np.float32) * 2.5
    W32 = (1.0 + 0.1 * rng.standard_normal(hidden)).astype(np.float32)

    t0 = time.perf_counter()
    out_ref32 = rmsnorm_reference(X32, W32)
    t_ref32_ms = (time.perf_counter() - t0) * 1e3

    out_nr1_32 = rmsnorm_fast_inv_sqrt(X32, W32, method="newton1")
    out_nr2_32 = rmsnorm_fast_inv_sqrt(X32, W32, method="newton2")
    out_h1_32 = rmsnorm_fast_inv_sqrt(X32, W32, method="halley1")

    t1 = time.perf_counter()
    out_h2_32 = rmsnorm_fast_inv_sqrt(X32, W32, method="halley2")
    t_h2_32_ms = (time.perf_counter() - t1) * 1e3

    ref32_norm = float(np.linalg.norm(out_ref32))

    # FP64 RMSNorm check (smaller batch 512x1024 to keep runtime crisp)
    X64 = rng.standard_normal((512, 1024)) * 2.5
    W64 = 1.0 + 0.1 * rng.standard_normal(1024)
    out_ref64 = rmsnorm_reference(X64, W64)
    out_h3_64 = rmsnorm_fast_inv_sqrt(X64, W64, method="halley3")

    rmsnorm = {
        "tokens": tokens,
        "hidden": hidden,
        "hw_sfu_ops_eliminated": 2 * tokens,  # tokens sqrt + tokens div
        "fp32_ref_ms": t_ref32_ms,
        "fp32_halley2_ms": t_h2_32_ms,
        "fp32_newton1_rel_l2": float(np.linalg.norm(out_nr1_32 - out_ref32) / ref32_norm),
        "fp32_halley1_rel_l2": float(np.linalg.norm(out_h1_32 - out_ref32) / ref32_norm),
        "fp32_newton2_rel_l2": float(np.linalg.norm(out_nr2_32 - out_ref32) / ref32_norm),
        "fp32_halley2_rel_l2": float(np.linalg.norm(out_h2_32 - out_ref32) / ref32_norm),
        "fp32_newton2_max_abs": float(np.max(np.abs(out_nr2_32 - out_ref32))),
        "fp32_halley2_max_abs": float(np.max(np.abs(out_h2_32 - out_ref32))),
        "fp64_halley3_rel_l2": float(np.linalg.norm(out_h3_64 - out_ref64) / np.linalg.norm(out_ref64)),
        "fp64_halley3_max_abs": float(np.max(np.abs(out_h3_64 - out_ref64))),
    }

    return {
        "fp32": fp32_methods,
        "fp64": fp64_methods,
        "rmsnorm": rmsnorm,
    }


def main() -> None:
    res = run_benchmark(seed=2026)

    print("=== 1. FP32 Accuracy Across 60 Decades [1e-30, 1e30] (200k points) ===")
    print(f"  {'Method':18s} | {'Max Rel Err':>12s} | {'Mean Rel Err':>12s} | {'Max ULP':>8s}")
    for name, d in res["fp32"].items():
        print(f"  {name:18s} | {d['max_rel_err']:12.3e} | {d['mean_rel_err']:12.3e} | {d['max_ulp']:8d}")

    h1_vs_n1 = res["fp32"]["lomont_newton1"]["max_rel_err"] / res["fp32"]["lomont_halley1"]["max_rel_err"]
    print(f"  -> 1-step Halley vs 1-step Newton accuracy ratio: {h1_vs_n1:.1f}x better")

    print("\n=== 2. FP64 Accuracy Across 300 Decades [1e-150, 1e150] (100k points) ===")
    print(f"  {'Method':18s} | {'Max Rel Err':>12s} | {'Mean Rel Err':>12s} | {'Max ULP':>16s}")
    for name, d in res["fp64"].items():
        print(f"  {name:18s} | {d['max_rel_err']:12.3e} | {d['mean_rel_err']:12.3e} | {d['max_ulp']:16d}")

    rn = res["rmsnorm"]
    print(f"\n=== 3. Transformer RMSNorm (tokens={rn['tokens']}, hidden={rn['hidden']}) ===")
    print(f"  Eliminated slow SFU ops : {rn['hw_sfu_ops_eliminated']} (2048 sqrt + 2048 div -> 0)")
    print(f"  FP32 Newton-1 Rel L2    : {rn['fp32_newton1_rel_l2']:.3e}")
    print(f"  FP32 Halley-1 Rel L2    : {rn['fp32_halley1_rel_l2']:.3e}")
    print(f"  FP32 Newton-2 Rel L2    : {rn['fp32_newton2_rel_l2']:.3e} (max_abs={rn['fp32_newton2_max_abs']:.3e})")
    print(f"  FP32 Halley-2 Rel L2    : {rn['fp32_halley2_rel_l2']:.3e} (max_abs={rn['fp32_halley2_max_abs']:.3e})")
    print(f"  FP64 Halley-3 Rel L2    : {rn['fp64_halley3_rel_l2']:.3e} (max_abs={rn['fp64_halley3_max_abs']:.3e})")


if __name__ == "__main__":
    main()
