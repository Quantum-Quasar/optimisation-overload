"""Summation and dot-product accumulation schemes across precisions.

Implements:
- Exact reference (`math.fsum` / FP64)
- Naive sequential accumulation in `FPFormat`
- Pairwise (balanced binary tree) summation in `FPFormat` (error depth ceil(log2(n)))
- Kahan compensated summation in `FPFormat` (error O(u + n * u^2))
"""

from __future__ import annotations

import math
import numpy as np

from ieee754_formats import FPFormat, BF16, FP32, round_to_format_rtne


def exact_dot(x: np.ndarray, y: np.ndarray) -> float:
    """Exact high-precision dot product via math.fsum on float64 products."""
    xf = np.asarray(x, dtype=np.float64).ravel()
    yf = np.asarray(y, dtype=np.float64).ravel()
    return math.fsum((float(a) * float(b) for a, b in zip(xf, yf)))


def sequential_sum(vals: np.ndarray, fmt: FPFormat) -> float:
    """Naive left-to-right sequential summation rounded at every step in `fmt`."""
    arr = round_to_format_rtne(np.asarray(vals, dtype=np.float64), fmt).ravel()
    acc = 0.0
    for v in arr:
        acc = float(round_to_format_rtne(acc + float(v), fmt))
    return acc


def pairwise_sum(vals: np.ndarray, fmt: FPFormat) -> float:
    """Balanced binary-tree pairwise summation rounded at every node in `fmt`.

    Vectorized per tree level for speed and exactness across large N (up to 4096+).
    """
    arr = round_to_format_rtne(np.asarray(vals, dtype=np.float64), fmt).ravel()
    if len(arr) == 0:
        return 0.0
    while len(arr) > 1:
        half = len(arr) // 2
        paired = round_to_format_rtne(arr[: 2 * half : 2] + arr[1 : 2 * half : 2], fmt)
        if len(arr) % 2 == 1:
            arr = np.concatenate([paired, arr[-1:]])
        else:
            arr = paired
    return float(arr[0])


def kahan_sum(vals: np.ndarray, fmt: FPFormat) -> float:
    """Kahan compensated summation with every arithmetic step rounded in `fmt`."""
    arr = round_to_format_rtne(np.asarray(vals, dtype=np.float64), fmt).ravel()
    s = 0.0
    c = 0.0
    for v in arr:
        y = float(round_to_format_rtne(float(v) - c, fmt))
        t = float(round_to_format_rtne(s + y, fmt))
        c = float(round_to_format_rtne(float(round_to_format_rtne(t - s, fmt)) - y, fmt))
        s = t
    return s


def dot_product(
    x: np.ndarray,
    y: np.ndarray,
    fmt: FPFormat,
    mode: str = "sequential",
    quantize_inputs: bool = True,
) -> float:
    """Compute dot product x . y with products rounded to `fmt` and chosen accumulator."""
    if quantize_inputs:
        xq = round_to_format_rtne(x, fmt)
        yq = round_to_format_rtne(y, fmt)
    else:
        xq = np.asarray(x, dtype=np.float64)
        yq = np.asarray(y, dtype=np.float64)
    prods = round_to_format_rtne(xq * yq, fmt)
    if mode == "sequential":
        return sequential_sum(prods, fmt)
    if mode == "pairwise":
        return pairwise_sum(prods, fmt)
    if mode == "kahan":
        return kahan_sum(prods, fmt)
    if mode == "fp32_acc":
        return float(np.sum(prods.astype(np.float32), dtype=np.float32))
    if mode == "fp64_acc":
        return exact_dot(prods, np.ones_like(prods))
    raise ValueError(f"Unknown accumulation mode: {mode}")


def dot_product_fp32_acc(x: np.ndarray, y: np.ndarray, input_fmt: FPFormat) -> float:
    """Quantize inputs to `input_fmt`, accumulate exact products in FP32."""
    xq = round_to_format_rtne(x, input_fmt)
    yq = round_to_format_rtne(y, input_fmt)
    prods = (xq * yq).astype(np.float32)
    return float(np.sum(prods, dtype=np.float32))


def pairwise_tree_depth(n: int) -> int:
    """Exact binary-tree depth ceil(log2(n)) for n >= 1."""
    if n <= 1:
        return 0
    return (n - 1).bit_length()
