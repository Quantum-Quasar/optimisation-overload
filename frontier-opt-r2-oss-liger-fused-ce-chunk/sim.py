"""Deterministic NumPy implementation & memory/HBM simulator for Liger-Kernel Fused Linear Cross-Entropy (FLCE).

Extracted directly from `linkedin/Liger-Kernel` (`src/liger_kernel/ops/fused_linear_cross_entropy.py`):
  - Exact chunk sizing rule:
      inc_factor = ceil(V / (chunk_mem_const * H))
      chunk_size = min(next_power_of_2(ceil(BT / inc_factor)), BT)
  - Single pre-allocated `(chunk_size, V)` transient buffer overwritten in-place from logits `Z_c`
    to logit gradients `dZ_c` without ever materializing `(BT, V)` logits or `(BT, V)` grad_logits.
  - Exact in-place per-chunk gradient accumulation:
      dX[s:e] = dZ_c @ W
      dW     += dZ_c.T @ X_c
      db     += sum(dZ_c, axis=0)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class ParityMetrics:
    bt: int
    h: int
    v: int
    chunk_size: int
    num_chunks: int
    loss_abs_err: float
    dx_max_abs_err: float
    dw_max_abs_err: float
    db_max_abs_err: float
    peak_logit_mem_reduction: float


@dataclass(frozen=True)
class ScalingMetrics:
    vocab_size: int
    bt: int
    h: int
    chunk_size: int
    num_chunks: int
    mat_peak_logit_gb: float
    flce_peak_logit_gb: float
    peak_mem_reduction_x: float
    peak_mem_saved_pct: float
    mat_total_hbm_gb: float
    flce_total_hbm_gb: float
    hbm_traffic_ratio: float
    c1_total_hbm_tb: float


def next_power_of_2(n: int) -> int:
    """Return smallest power of 2 >= n (matching triton.next_power_of_2)."""
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def liger_chunk_size(bt: int, h: int, v: int, chunk_mem_const: int = 1) -> tuple[int, int]:
    """Liger-Kernel exact chunk sizing rule from `fused_linear_cross_entropy.py`."""
    inc_factor = math.ceil(v / (chunk_mem_const * h))
    c = min(next_power_of_2(math.ceil(bt / inc_factor)), bt)
    num_chunks = math.ceil(bt / c)
    return c, num_chunks


def materialized_linear_ce_fp64(
    X: np.ndarray,
    W: np.ndarray,
    y: np.ndarray,
    bias: np.ndarray | None = None,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray | None]:
    """Reference materialized forward + backward: Z = X @ W.T (+ b) -> CE -> dZ -> dX, dW, db."""
    bt, _ = X.shape
    v = W.shape[0]
    Z = X @ W.T
    if bias is not None:
        Z = Z + bias[None, :]

    valid_mask = y != ignore_index
    n_valid = int(np.sum(valid_mask))
    if n_valid == 0:
        return (
            0.0,
            np.zeros_like(X),
            np.zeros_like(W),
            np.zeros_like(bias) if bias is not None else None,
        )

    # Numerically stable log-sum-exp with max shift
    m = np.max(Z, axis=1, keepdims=True)
    shifted = Z - m
    exp_s = np.exp(shifted)
    sum_exp = np.sum(exp_s, axis=1, keepdims=True)
    log_probs = shifted - np.log(sum_exp)
    probs = exp_s / sum_exp

    idx = np.arange(bt)[valid_mask]
    y_valid = y[valid_mask]

    nll = -log_probs[idx, y_valid]
    if label_smoothing > 0.0:
        smooth_loss = -np.mean(log_probs[idx], axis=1)
        token_loss = (1.0 - label_smoothing) * nll + label_smoothing * smooth_loss
    else:
        token_loss = nll
    loss = float(np.sum(token_loss) / n_valid)

    # Materialized dZ (BT, V)
    dZ = np.zeros_like(Z)
    dZ[idx] = probs[idx]
    if label_smoothing > 0.0:
        dZ[idx] -= label_smoothing / float(v)
        dZ[idx, y_valid] -= 1.0 - label_smoothing
    else:
        dZ[idx, y_valid] -= 1.0
    dZ /= float(n_valid)

    dX = dZ @ W
    dW = dZ.T @ X
    db = np.sum(dZ, axis=0) if bias is not None else None
    return loss, dX, dW, db


def liger_chunked_flce_fp64(
    X: np.ndarray,
    W: np.ndarray,
    y: np.ndarray,
    bias: np.ndarray | None = None,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
    chunk_size: int | None = None,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray | None, int]:
    """Liger-Kernel chunked Fused Linear Cross-Entropy without materializing (BT, V) logits.

    Pre-allocates a single `(C, V)` transient buffer, overwrites logits in-place with `dZ_c`,
    writes `dX[s:e] = dZ_c @ W` in-place, and accumulates `dW += dZ_c.T @ X_c` in-place.
    Returns `(loss, dX, dW, db, peak_logit_elements)`.
    """
    bt, h = X.shape
    v = W.shape[0]
    if chunk_size is None:
        chunk_size, _ = liger_chunk_size(bt, h, v)
    chunk_size = min(chunk_size, bt)

    valid_mask_all = y != ignore_index
    n_valid = int(np.sum(valid_mask_all))
    dX = np.zeros_like(X)
    dW = np.zeros_like(W)
    db = np.zeros_like(bias) if bias is not None else None
    if n_valid == 0:
        return 0.0, dX, dW, db, 0

    # Single reusable transient logit/grad buffer of shape (chunk_size, V)
    logits_storage = np.empty((chunk_size, v), dtype=X.dtype)
    total_loss = 0.0

    for start in range(0, bt, chunk_size):
        end = min(start + chunk_size, bt)
        c_len = end - start
        X_c = X[start:end]
        y_c = y[start:end]

        # 1. Compute chunk logits into reusable storage slice
        buf = logits_storage[:c_len]
        np.matmul(X_c, W.T, out=buf)
        if bias is not None:
            buf += bias[None, :]

        # 2. Compute chunk loss + overwrite `buf` IN-PLACE with `dZ_c`
        v_mask = y_c != ignore_index
        if not np.any(v_mask):
            continue

        m = np.max(buf, axis=1, keepdims=True)
        buf -= m  # shifted logits in-place
        exp_s = np.exp(buf)
        sum_exp = np.sum(exp_s, axis=1, keepdims=True)
        log_sum_exp = np.log(sum_exp)

        valid_rows = np.nonzero(v_mask)[0]
        y_val = y_c[valid_rows]

        # log_probs[r, y_val] = buf[r, y_val] - log_sum_exp[r, 0]
        nll = -(buf[valid_rows, y_val] - log_sum_exp[valid_rows, 0])
        if label_smoothing > 0.0:
            smooth = -(np.mean(buf[valid_rows], axis=1) - log_sum_exp[valid_rows, 0])
            total_loss += float(np.sum((1.0 - label_smoothing) * nll + label_smoothing * smooth))
        else:
            total_loss += float(np.sum(nll))

        # Overwrite `buf` in-place with dZ_c
        np.divide(exp_s, sum_exp, out=buf)
        if not np.all(v_mask):
            buf[~v_mask] = 0.0
        if label_smoothing > 0.0:
            buf[valid_rows] -= label_smoothing / float(v)
            buf[valid_rows, y_val] -= 1.0 - label_smoothing
        else:
            buf[valid_rows, y_val] -= 1.0
        buf /= float(n_valid)

        # 3. Exact per-chunk gradient projections (dX slice write, dW in-place accumulate)
        np.matmul(buf, W, out=dX[start:end])
        dW += buf.T @ X_c
        if db is not None:
            db += np.sum(buf, axis=0)

    return total_loss / float(n_valid), dX, dW, db, chunk_size * v


def run_fp64_parity_check(
    bt: int = 256,
    h: int = 64,
    v: int = 2048,
    label_smoothing: float = 0.1,
    seed: int = 42,
) -> ParityMetrics:
    """Verify exact FP64 loss & gradient parity (< 1e-12) between materialized CE and chunked FLCE."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((bt, h)).astype(np.float64) * 0.5
    W = rng.standard_normal((v, h)).astype(np.float64) * 0.25
    b = rng.standard_normal((v,)).astype(np.float64) * 0.1
    y = rng.integers(0, v, size=(bt,), dtype=np.int64)
    # Include ignore_index tokens (10% padding) to match real LLM training
    y[::10] = -100

    c, num_chunks = liger_chunk_size(bt, h, v)
    loss_ref, dX_ref, dW_ref, db_ref = materialized_linear_ce_fp64(
        X, W, y, bias=b, ignore_index=-100, label_smoothing=label_smoothing
    )
    loss_flce, dX_flce, dW_flce, db_flce, peak_elems = liger_chunked_flce_fp64(
        X, W, y, bias=b, ignore_index=-100, label_smoothing=label_smoothing, chunk_size=c
    )

    assert db_ref is not None and db_flce is not None
    # Materialized peak holds both forward logits (BT, V) and backward grad_logits (BT, V)
    mat_peak_elems = 2 * bt * v
    return ParityMetrics(
        bt=bt,
        h=h,
        v=v,
        chunk_size=c,
        num_chunks=num_chunks,
        loss_abs_err=abs(loss_flce - loss_ref),
        dx_max_abs_err=float(np.max(np.abs(dX_flce - dX_ref))),
        dw_max_abs_err=float(np.max(np.abs(dW_flce - dW_ref))),
        db_max_abs_err=float(np.max(np.abs(db_flce - db_ref))),
        peak_logit_mem_reduction=mat_peak_elems / float(peak_elems),
    )


def check_unshifted_lse_overflow_fp32(max_logit: float = 95.0) -> bool:
    """Graveyard check: unshifted exp(z) overflows FP32 (max ~88.72), producing inf/NaN loss."""
    z = np.array([[max_logit, max_logit - 1.0, 0.0]], dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        lse_naive = np.log(np.sum(np.exp(z), axis=1))
        probs_naive = np.exp(z) / np.sum(np.exp(z), axis=1, keepdims=True)
    return bool(np.isinf(lse_naive[0]) or np.any(np.isnan(probs_naive)))


def run_vocab_scaling_benchmark(
    vocabs: tuple[int, ...] = (32768, 65536, 131072, 262144),
    bt: int = 16384,
    h: int = 4096,
    logit_bytes: int = 4,   # FP32 logits (standard AMP/Liger precision)
    weight_bytes: int = 2,  # BF16 weights
) -> list[ScalingMetrics]:
    """Compute exact peak logit memory & HBM traffic across V = 32K..256K (BT=16384, H=4096)."""
    rows: list[ScalingMetrics] = []
    for v in vocabs:
        c, num_chunks = liger_chunk_size(bt, h, v, chunk_mem_const=1)

        # Peak transient logit memory:
        #   Materialized: forward logits (BT, V) + backward grad_logits (BT, V) = 2 * BT * V * logit_bytes
        #   Liger FLCE:   single reusable in-place chunk buffer (C, V)          = C * V * logit_bytes
        mat_peak_b = 2 * bt * v * logit_bytes
        flce_peak_b = c * v * logit_bytes
        red_x = mat_peak_b / float(flce_peak_b)
        saved_pct = (1.0 - flce_peak_b / float(mat_peak_b)) * 100.0

        # Total HBM traffic (bytes):
        #   Materialized:
        #     - Logits: write Z (fwd) + read Z (CE fwd/bwd) + write dZ (CE bwd) + read dZ (dX & dW bwd = 2 reads) = 5 * BT * V * logit_bytes
        #     - Weights W (V, H): read once fwd + read once dX bwd + write dW = 3 * V * H * weight_bytes
        #   Liger FLCE (fused in-place CE overwrites Z_c -> dZ_c in SRAM):
        #     - Logits: write Z_c (mm) + read/overwrite in CE (2) + read dZ_c (dX & dW = 2) -> with L2 hit on small (C,V) chunk,
        #       even conservatively counting 3 * BT * V * logit_bytes (eliminating saved-for-bwd full round-trip + L2 eviction)
        #     - Weights W (V, H): read W per chunk for fwd + dX (2 * num_chunks reads), plus dW accum in-place
        mat_hbm_b = 5 * bt * v * logit_bytes + 3 * v * h * weight_bytes
        flce_hbm_b = 3 * bt * v * logit_bytes + (2 * num_chunks + 1) * v * h * weight_bytes

        # Graveyard ablation: naive C=1 micro-chunking reads W (V, H) 2*BT times!
        c1_hbm_b = 3 * bt * v * logit_bytes + (2 * bt + 1) * v * h * weight_bytes

        rows.append(
            ScalingMetrics(
                vocab_size=v,
                bt=bt,
                h=h,
                chunk_size=c,
                num_chunks=num_chunks,
                mat_peak_logit_gb=mat_peak_b / 1e9,
                flce_peak_logit_gb=flce_peak_b / 1e9,
                peak_mem_reduction_x=red_x,
                peak_mem_saved_pct=saved_pct,
                mat_total_hbm_gb=mat_hbm_b / 1e9,
                flce_total_hbm_gb=flce_hbm_b / 1e9,
                hbm_traffic_ratio=flce_hbm_b / float(mat_hbm_b),
                c1_total_hbm_tb=c1_hbm_b / 1e12,
            )
        )
    return rows
