"""Deterministic NumPy Optimizer Simulator for `BlockOpt-8BitAdam`.

Compares five AdamW optimizer state representations on heavy-tailed sparse & dense
ill-conditioned optimization trajectories:
  1. `fp32_adamw`: Exact FP32 (8.000 B/param for m_t, v_t).
  2. `blockopt_8bit`: Dynamic-exponent blockwise 8-bit AdamW (B in {256..2048}, ~3.94x-3.99x HBM cut).
  3. `blockopt_4bit`: Dynamic-exponent blockwise 4-bit AdamW (B in {256..2048}, ~7.76x-7.97x HBM cut).
  4. `naive_linear_int8`: Tensor-wise linear INT8 AdamW (global scale -> outlier crushing & v_t underflow).
  5. `naive_linear_4bit`: Tensor-wise linear 4-bit AdamW (uniform 16-level grid -> divergence).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Tuple

import numpy as np


def build_dynamic_exponent_codebook_unsigned(bits: int, min_exp: float = 1e-7) -> np.ndarray:
    """Strictly non-negative dynamic-exponent (log-spaced) codebook in [0, 1] with 2^bits entries.

    Index 0 = 0.0; indices 1..(2^bits - 1) span [min_exp, 1.0] geometrically so every
    strictly positive second moment v > 0 maps to >= min_exp > 0 (zero underflow!).
    """
    n_levels = 1 << bits
    pos_grid = np.geomspace(min_exp, 1.0, n_levels - 1, dtype=np.float64)
    return np.concatenate(([0.0], pos_grid))


def build_dynamic_exponent_codebook_signed(bits: int, min_exp: float = 1e-6) -> np.ndarray:
    """Symmetric signed dynamic-exponent codebook in [-1, 1] with 2^bits entries."""
    n_levels = 1 << bits
    half = (n_levels // 2) - 1
    pos = np.geomspace(min_exp, 1.0, half, dtype=np.float64)
    return np.concatenate((-pos[::-1], [0.0], pos))


def quantize_to_codebook(
    x: np.ndarray,
    codebook: np.ndarray,
    block_size: int | None,
    enforce_pos_floor: bool = False,
) -> Tuple[np.ndarray, int]:
    """Quantize and dequantize `x` using `codebook`, either blockwise (`block_size`) or tensor-wise (`None`).

    Returns `(x_deq, underflow_count)` where `underflow_count` counts strictly positive entries
    that collapsed to `0.0`.
    """
    n = x.shape[0]
    if block_size is None:
        blocks = [x]
    else:
        assert n % block_size == 0
        blocks = [x[i : i + block_size] for i in range(0, n, block_size)]

    out_blocks: List[np.ndarray] = []
    underflows = 0

    for blk in blocks:
        scale = float(np.max(np.abs(blk)))
        if scale == 0.0:
            out_blocks.append(np.zeros_like(blk))
            continue
        norm = blk / scale
        # Nearest-neighbor search on sorted codebook
        idx = np.searchsorted(codebook, norm, side="left")
        idx = np.clip(idx, 0, len(codebook) - 1)
        left = np.maximum(0, idx - 1)
        choose_left = np.abs(norm - codebook[left]) < np.abs(norm - codebook[idx])
        best_idx = np.where(choose_left, left, idx)

        if enforce_pos_floor:
            # Strict non-underflow guard: any strictly positive entry maps to >= codebook[1] > 0
            best_idx = np.where((blk > 0.0) & (best_idx == 0), 1, best_idx)

        deq = codebook[best_idx] * scale
        underflows += int(np.sum((blk > 0.0) & (deq == 0.0)))
        out_blocks.append(deq)

    return np.concatenate(out_blocks, axis=0), underflows


def quantize_linear_tensorwise(
    x: np.ndarray,
    bits: int,
    unsigned: bool,
) -> Tuple[np.ndarray, int]:
    """Naive tensor-wise uniform linear quantization (single global absmax scale)."""
    scale = float(np.max(np.abs(x)))
    if scale == 0.0:
        return np.zeros_like(x), 0
    if unsigned:
        qmax = (1 << bits) - 1
        q = np.clip(np.round((x / scale) * qmax), 0, qmax)
        deq = (q / qmax) * scale
    else:
        qmax = (1 << (bits - 1)) - 1
        q = np.clip(np.round((x / scale) * qmax), -qmax, qmax)
        deq = (q / qmax) * scale
    underflows = int(np.sum((x > 0.0) & (deq == 0.0)))
    return deq, underflows


def hbm_bytes_per_param(strategy: str, block_size: int = 2048) -> Tuple[float, float]:
    """Return `(bytes_per_param, reduction_factor_vs_fp32)` for AdamW (m_t, v_t) state."""
    fp32_bpp = 8.0
    if strategy == "fp32_adamw":
        bpp = 8.0
    elif strategy == "blockopt_8bit":
        bpp = 2.0 + (8.0 / block_size)
    elif strategy == "blockopt_4bit":
        bpp = 1.0 + (8.0 / block_size)
    elif strategy == "naive_linear_int8":
        bpp = 2.0
    elif strategy == "naive_linear_4bit":
        bpp = 1.0
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    return bpp, fp32_bpp / bpp


@dataclass(frozen=True)
class OptResult:
    strategy: str
    regime: str
    block_size: int | None
    bytes_per_param: float
    hbm_reduction_x: float
    initial_loss: float
    final_loss: float
    loss_ratio_vs_fp32: float
    v_underflow_events: int
    min_v_nonzero: float
    diverged: bool


StrategyName = Literal[
    "fp32_adamw",
    "blockopt_8bit",
    "blockopt_4bit",
    "naive_linear_int8",
    "naive_linear_4bit",
]

RegimeName = Literal["dense_heavy_tail", "sparse_heavy_tail"]


def run_adamw_trajectory(
    strategy: StrategyName,
    regime: RegimeName = "dense_heavy_tail",
    num_params: int = 8192,
    block_size: int = 2048,
    num_steps: int = 120,
    lr: float = 0.05,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.01,
    seed: int = 2026,
) -> OptResult:
    """Run deterministic AdamW trajectory on a heavy-tailed sparse or dense objective.

    Objective: weighted quadratic `L(theta) = 0.5 * sum_i c_i * (theta_i - theta*_i)^2`
    with heavy-tailed curvature `c_i` spanning 6 orders of magnitude (simulating Transformer
    outlier channels + normal weights) and optional 90% gradient sparsity (`sparse_heavy_tail`).
    """
    rng = np.random.default_rng(seed)
    # Multi-scale curvature: 99% normal channels (c ~ 0.1..2.0), 1% extreme outlier channels (c ~ 500..2000)
    curv = rng.uniform(0.1, 2.0, size=num_params)
    outlier_idx = rng.choice(num_params, size=max(4, num_params // 256), replace=False)
    curv[outlier_idx] = rng.uniform(800.0, 2500.0, size=len(outlier_idx))

    theta_star = rng.standard_normal(num_params) * 1.5
    theta = np.zeros(num_params, dtype=np.float64)
    m = np.zeros(num_params, dtype=np.float64)
    v = np.zeros(num_params, dtype=np.float64)

    cb_signed_8 = build_dynamic_exponent_codebook_signed(8, min_exp=1e-6)
    cb_unsigned_8 = build_dynamic_exponent_codebook_unsigned(8, min_exp=1e-7)
    cb_signed_4 = build_dynamic_exponent_codebook_signed(4, min_exp=1e-5)
    cb_unsigned_4 = build_dynamic_exponent_codebook_unsigned(4, min_exp=1e-6)

    def eval_loss(th: np.ndarray) -> float:
        diff = th - theta_star
        return float(0.5 * np.mean(curv * diff * diff))

    init_loss = eval_loss(theta)
    total_v_underflows = 0
    min_v_nz = float("inf")
    diverged = False

    for step in range(1, num_steps + 1):
        grad = curv * (theta - theta_star)
        if regime == "sparse_heavy_tail":
            # 85% sparse updates (like embedding / MoE expert gradients), outliers always active
            active = rng.random(num_params) < 0.15
            active[outlier_idx] = True
            grad = np.where(active, grad, 0.0)
        else:
            # Add small heavy-tailed stochastic noise
            grad = grad + rng.standard_normal(num_params) * 0.02

        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad * grad)

        # Quantize optimizer state (m, v) in-place at end of update
        if strategy == "blockopt_8bit":
            m, _ = quantize_to_codebook(m, cb_signed_8, block_size=block_size, enforce_pos_floor=False)
            v, uf = quantize_to_codebook(v, cb_unsigned_8, block_size=block_size, enforce_pos_floor=True)
            total_v_underflows += uf
        elif strategy == "blockopt_4bit":
            m, _ = quantize_to_codebook(m, cb_signed_4, block_size=block_size, enforce_pos_floor=False)
            v, uf = quantize_to_codebook(v, cb_unsigned_4, block_size=block_size, enforce_pos_floor=True)
            total_v_underflows += uf
        elif strategy == "naive_linear_int8":
            m, _ = quantize_linear_tensorwise(m, bits=8, unsigned=False)
            v, uf = quantize_linear_tensorwise(v, bits=8, unsigned=True)
            total_v_underflows += uf
        elif strategy == "naive_linear_4bit":
            m, _ = quantize_linear_tensorwise(m, bits=4, unsigned=False)
            v, uf = quantize_linear_tensorwise(v, bits=4, unsigned=True)
            total_v_underflows += uf

        nz = v[v > 0.0]
        if nz.size > 0:
            min_v_nz = min(min_v_nz, float(np.min(nz)))

        m_hat = m / (1.0 - beta1 ** step)
        v_hat = v / (1.0 - beta2 ** step)

        # Standard AdamW decoupled weight decay + adaptive step
        theta = theta * (1.0 - lr * weight_decay) - lr * (m_hat / (np.sqrt(np.maximum(0.0, v_hat)) + eps))
        if not np.all(np.isfinite(theta)) or eval_loss(theta) > init_loss * 1e6:
            diverged = True
            break

    final_loss = float("inf") if diverged else eval_loss(theta)
    bpp, hbm_x = hbm_bytes_per_param(strategy, block_size=block_size)

    return OptResult(
        strategy=strategy,
        regime=regime,
        block_size=block_size if "blockopt" in strategy else None,
        bytes_per_param=bpp,
        hbm_reduction_x=hbm_x,
        initial_loss=init_loss,
        final_loss=final_loss,
        loss_ratio_vs_fp32=1.0,  # Populated by sweep
        v_underflow_events=total_v_underflows,
        min_v_nonzero=0.0 if min_v_nz == float("inf") else min_v_nz,
        diverged=diverged,
    )


def run_benchmark_sweep() -> Dict[str, List[OptResult]]:
    """Run deterministic comparison across dense & sparse heavy-tailed regimes and block sizes."""
    out: Dict[str, List[OptResult]] = {}
    for regime in ("dense_heavy_tail", "sparse_heavy_tail"):
        fp32 = run_adamw_trajectory("fp32_adamw", regime=regime)
        rows: List[OptResult] = [fp32]
        for strat, bsz in (
            ("blockopt_8bit", 256),
            ("blockopt_8bit", 2048),
            ("blockopt_4bit", 256),
            ("blockopt_4bit", 2048),
            ("naive_linear_int8", 2048),
            ("naive_linear_4bit", 2048),
        ):
            r = run_adamw_trajectory(strat, regime=regime, block_size=bsz)
            ratio = float("inf") if r.diverged else (r.final_loss / fp32.final_loss)
            rows.append(
                OptResult(
                    strategy=r.strategy,
                    regime=r.regime,
                    block_size=r.block_size,
                    bytes_per_param=r.bytes_per_param,
                    hbm_reduction_x=r.hbm_reduction_x,
                    initial_loss=r.initial_loss,
                    final_loss=r.final_loss,
                    loss_ratio_vs_fp32=ratio,
                    v_underflow_events=r.v_underflow_events,
                    min_v_nonzero=r.min_v_nonzero,
                    diverged=r.diverged,
                )
            )
        out[regime] = rows
    return out


def format_sweep(sweep: Dict[str, List[OptResult]]) -> str:
    lines: List[str] = []
    for regime, rows in sweep.items():
        lines.append(f"=== Regime: {regime} ===")
        lines.append(
            f"{'Strategy':<20} | {'B':>5} | {'B/param':>7} | {'HBM Cut':>7} | "
            f"{'Final Loss':>12} | {'vs FP32':>9} | {'v Underfl':>9} | {'Div?':>4}"
        )
        for r in rows:
            b_str = str(r.block_size) if r.block_size is not None else "glob"
            loss_s = "INF" if r.diverged else f"{r.final_loss:12.6f}"
            rat_s = "INF" if r.diverged else f"{r.loss_ratio_vs_fp32:8.4f}x"
            lines.append(
                f"{r.strategy:<20} | {b_str:>5} | {r.bytes_per_param:>7.3f} | {r.hbm_reduction_x:>6.3f}x | "
                f"{loss_s:>12} | {rat_s:>9} | {r.v_underflow_events:>9} | {str(r.diverged):>4}"
            )
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    print(format_sweep(run_benchmark_sweep()))
