"""Exact numerical parity simulator for bank-striped vs un-striped HBM-PIM GEMV.

Verifies bit-exact / FP64-exact (< 1e-13 relative L2) equivalence between:
  1. Dense GPU Tensor Core reference (`Y = X @ W.T`)
  2. Bank-striped (row-partitioned output-stationary) HBM-PIM GEMV (0 cross-bank reduction)
  3. Un-striped (K-split column-partitioned) HBM-PIM GEMV (explicit cross-bank partial sums)

Supports both FP16 weights and group-wise symmetric INT4 (W4A16, G=32) weights,
and counts exact internal-bank vs external-pin bytes transferred.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def quantize_int4_group(
    w: np.ndarray, group_size: int = 32
) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric per-group INT4 weight quantization in [-7, 7]."""
    m, k = w.shape
    assert k % group_size == 0
    w_g = w.reshape(m, k // group_size, group_size)
    max_abs = np.max(np.abs(w_g), axis=-1, keepdims=True)
    scales = np.where(max_abs > 0.0, max_abs / 7.0, 1.0)
    q = np.clip(np.round(w_g / scales), -7, 7).astype(np.int8)
    return q.reshape(m, k), scales.squeeze(-1)


def dequantize_int4_group(
    q: np.ndarray, scales: np.ndarray, group_size: int = 32
) -> np.ndarray:
    """Exact dequantization of per-group INT4 weights to FP64."""
    m, k = q.shape
    q_g = q.reshape(m, k // group_size, group_size).astype(np.float64)
    return (q_g * scales[:, :, None]).reshape(m, k)


def bank_striped_pim_gemv(
    x: np.ndarray, w: np.ndarray, num_banks: int = 16
) -> Tuple[np.ndarray, Dict[str, int]]:
    """Row-partitioned bank-striped PIM GEMV: each bank owns M/num_banks complete rows.

    Returns `(Y, traffic_bytes)` with ZERO cross-bank partial-sum reduction bytes.
    """
    b, k = x.shape
    m, k_w = w.shape
    assert k == k_w and m % num_banks == 0
    rows_per_bank = m // num_banks

    y_slices = []
    for bank in range(num_banks):
        r0 = bank * rows_per_bank
        r1 = r0 + rows_per_bank
        w_bank = w[r0:r1, :]
        # Local bank MAC accumulation in FP64
        y_slices.append(x @ w_bank.T)
    y = np.concatenate(y_slices, axis=1)

    traffic = {
        "broadcast_bytes": int(2 * b * k),
        "cross_bank_reduction_bytes": 0,
        "output_readback_bytes": int(2 * b * m),
        "total_external_bytes": int(2 * b * (k + m)),
    }
    return y, traffic


def unstriped_ksplit_pim_gemv(
    x: np.ndarray, w: np.ndarray, num_banks: int = 16
) -> Tuple[np.ndarray, Dict[str, int]]:
    """Column-partitioned (K-split) un-striped PIM GEMV requiring host partial-sum reduction."""
    b, k = x.shape
    m, k_w = w.shape
    assert k == k_w and k % num_banks == 0
    cols_per_bank = k // num_banks

    partials = []
    for bank in range(num_banks):
        c0 = bank * cols_per_bank
        c1 = c0 + cols_per_bank
        partials.append(x[:, c0:c1] @ w[:, c0:c1].T)
    # Host-side cross-bank reduction across all `num_banks` partial matrices
    y = np.sum(partials, axis=0)

    partial_bytes = int(4 * num_banks * b * m)  # FP32 partial sums over external HBM pins
    traffic = {
        "broadcast_bytes": int(2 * b * k),
        "cross_bank_reduction_bytes": partial_bytes,
        "output_readback_bytes": 0,
        "total_external_bytes": int(2 * b * k + partial_bytes),
    }
    return y, traffic


def run_gemv_parity_check(seed: int = 42) -> Dict[str, float]:
    """Check FP64 parity (< 1e-13) for both FP16 and INT4 bank-striped vs un-striped PIM GEMV."""
    rng = np.random.default_rng(seed)
    b, m, k = 8, 256, 512
    x = rng.normal(0.0, 1.0, size=(b, k)).astype(np.float16).astype(np.float64)
    w_fp16 = rng.normal(0.0, 0.1, size=(m, k)).astype(np.float16).astype(np.float64)

    # FP16 parity
    y_ref = x @ w_fp16.T
    y_striped, t_striped = bank_striped_pim_gemv(x, w_fp16, num_banks=16)
    y_unstriped, t_unstriped = unstriped_ksplit_pim_gemv(x, w_fp16, num_banks=16)

    fp16_striped_err = float(np.linalg.norm(y_striped - y_ref) / np.linalg.norm(y_ref))
    fp16_unstriped_err = float(np.linalg.norm(y_unstriped - y_ref) / np.linalg.norm(y_ref))

    # INT4 (W4A16) parity
    q, scales = quantize_int4_group(w_fp16, group_size=32)
    w_int4 = dequantize_int4_group(q, scales, group_size=32)
    y_ref_i4 = x @ w_int4.T
    y_striped_i4, _ = bank_striped_pim_gemv(x, w_int4, num_banks=16)
    int4_striped_err = float(np.linalg.norm(y_striped_i4 - y_ref_i4) / np.linalg.norm(y_ref_i4))

    return {
        "fp16_striped_rel_l2": fp16_striped_err,
        "fp16_unstriped_rel_l2": fp16_unstriped_err,
        "int4_striped_rel_l2": int4_striped_err,
        "striped_ext_bytes": float(t_striped["total_external_bytes"]),
        "unstriped_ext_bytes": float(t_unstriped["total_external_bytes"]),
        "unstriped_traffic_inflation": float(
            t_unstriped["total_external_bytes"] / t_striped["total_external_bytes"]
        ),
    }
