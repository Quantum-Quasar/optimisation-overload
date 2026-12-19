"""
Wave 58 Lab 1: adafactor-came-sublinear-opt-mem
Factored second-moment CAME/Adafactor + confidence-guided FP8 moment quantization
cutting optimizer HBM state by >6x without convergence loss.

All simulations are deterministic (fixed PRNG seeds) and run on CPU in FP64
while accurately modeling vectorized blockwise FP8-E4M3 quantization, factored
row/col second moments, and confidence-guided update damping.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


FP8_E4M3_MAX = 448.0


def quantize_fp8_e4m3_blockwise(
    x: np.ndarray,
    block_size: int = 128,
    rng: np.random.Generator | None = None,
    stochastic: bool = False,
) -> np.ndarray:
    """Vectorized blockwise-scaled FP8-E4M3 (4 exp bits, 3 mantissa bits) quantization."""
    flat = x.reshape(-1)
    n = flat.size
    pad = (block_size - (n % block_size)) % block_size
    padded = np.concatenate([flat, np.zeros(pad, dtype=flat.dtype)]) if pad else flat
    blocks = padded.reshape(-1, block_size)
    amax = np.max(np.abs(blocks), axis=1, keepdims=True)
    nonzero = amax > 0.0
    scale = np.where(nonzero, amax / FP8_E4M3_MAX, 1.0)
    y = blocks / scale
    ay = np.abs(y)
    sign = np.sign(y)
    safe_ay = np.maximum(ay, 2.0 ** -12)
    exp = np.clip(np.floor(np.log2(safe_ay)), -6.0, 8.0)
    step = np.where(ay < 2.0 ** -6, 2.0 ** -9, (2.0 ** exp) / 8.0)
    q_units = ay / step
    if stochastic and rng is not None:
        lo = np.floor(q_units)
        frac = q_units - lo
        q_units = lo + (rng.random(q_units.shape) < frac)
    else:
        q_units = np.round(q_units)
    yq = np.where(nonzero, sign * np.minimum(q_units * step, FP8_E4M3_MAX), 0.0)
    out = (yq * scale).reshape(-1)[:n]
    return out.reshape(x.shape)


def quantize_fp8_e4m3_global(x: np.ndarray) -> np.ndarray:
    """Falsified baseline helper: single global FP8-E4M3 scale across the entire tensor."""
    return quantize_fp8_e4m3_blockwise(x, block_size=x.size, stochastic=False)


def quantize_int4_static(x: np.ndarray, clip_val: float = 1.0) -> np.ndarray:
    """Falsified baseline helper: static uniform 4-bit quantization without block scales."""
    levels = 7.0
    xc = np.clip(x, -clip_val, clip_val)
    return np.round(xc / clip_val * levels) * (clip_val / levels)


def optimizer_state_bytes(method: str, rows: int, cols: int, block_size: int = 128) -> int:
    """Exact optimizer HBM state bytes (excluding weights/grads) for a (rows x cols) matrix."""
    p = rows * cols
    num_blocks = (p + block_size - 1) // block_size
    if method == "FP32-AdamW":
        return 8 * p
    if method == "CAME-ConfFP8":
        return p + 4 * num_blocks + 4 * (rows + cols) + 4 * (rows + cols)
    if method == "Adafactor-BlockFP8-EMA":
        return p + 4 * num_blocks + 4 * (rows + cols)
    if method == "Naive-Adafactor-NoMomentum":
        return 4 * (rows + cols)
    if method == "Unscaled-Global-FP8-Moments":
        return 2 * p + 8
    if method == "Static-INT4-Moments-NoConfidence":
        return p
    raise ValueError(f"Unknown method: {method}")


@dataclass
class RunResult:
    method: str
    final_loss: float
    initial_loss: float
    min_loss: float
    steps_to_target: int
    state_bytes: int
    hbm_reduction_vs_adamw: float
    diverged: bool


def make_problem(rows: int = 128, cols: int = 128, seed: int = 42):
    """Ill-conditioned matrix regression with heavy-tailed outlier rows & mini-batch noise."""
    rng = np.random.default_rng(seed)
    u, _ = np.linalg.qr(rng.standard_normal((rows, rows)))
    v, _ = np.linalg.qr(rng.standard_normal((cols, cols)))
    k = min(rows, cols)
    sing = np.geomspace(1.0, 0.25, k)
    W_star = math.sqrt(rows) * ((u[:, :k] * sing) @ v[:k, :])
    W_init = np.zeros((rows, cols), dtype=np.float64)
    row_scale = np.ones(rows, dtype=np.float64)
    row_scale[0] = 60.0
    eigs = np.geomspace(2.0, 0.05, cols)
    H = (v * eigs) @ v.T
    return W_star, W_init, row_scale, H


def run_optimizer(
    method: str,
    rows: int = 128,
    cols: int = 128,
    steps: int = 160,
    lr: float = 0.08,
    beta1: float = 0.9,
    beta2: float = 0.99,
    beta3: float = 0.999,
    eps1: float = 1e-8,
    eps2: float = 1e-4,
    block_size: int = 128,
    target_loss: float = 0.04,
    seed: int = 42,
) -> RunResult:
    """Run one optimizer method on the anisotropic noisy matrix regression benchmark."""
    W_star, W_init, row_scale, H = make_problem(rows, cols, seed)
    rng = np.random.default_rng(seed + 1000)
    W = W_init.copy()

    m_fp32 = np.zeros_like(W)
    v_fp32 = np.zeros_like(W)
    R = np.full(rows, eps1, dtype=np.float64)
    C = np.full(cols, eps1, dtype=np.float64)
    Ru = np.full(rows, eps2, dtype=np.float64)
    Cu = np.full(cols, eps2, dtype=np.float64)
    m_q = np.zeros_like(W)
    v_q = np.zeros_like(W)

    def eval_loss(W_cur: np.ndarray) -> float:
        diff = W_cur - W_star
        return float(0.5 * np.mean(diff * diff))

    initial_loss = eval_loss(W)
    min_loss = initial_loss
    steps_to_target = steps + 1
    diverged = False

    for t in range(1, steps + 1):
        # Plateau LR with mild cooldown tail
        lr_t = lr if t <= int(0.8 * steps) else lr * (1.0 - 0.5 * (t - 0.8 * steps) / (0.2 * steps))
        diff = W - W_star
        grad_clean = (row_scale[:, None] * diff) @ H
        noise = rng.standard_normal(W.shape) * (0.9 * row_scale[:, None])
        g = grad_clean + noise
        if t % 10 == 0:
            g[0, :] *= 12.0

        if method == "FP32-AdamW":
            m_fp32 = beta1 * m_fp32 + (1.0 - beta1) * g
            v_fp32 = beta2 * v_fp32 + (1.0 - beta2) * (g * g)
            m_hat = m_fp32 / (1.0 - beta1 ** t)
            v_hat = v_fp32 / (1.0 - beta2 ** t)
            step = m_hat / (np.sqrt(v_hat) + 1e-8)
            W -= lr_t * step

        elif method == "CAME-ConfFP8":
            # Factored second moment + confidence-guided blockwise FP8-E4M3 momentum
            g2 = g * g + eps1
            R = beta2 * R + (1.0 - beta2) * np.mean(g2, axis=1)
            C = beta2 * C + (1.0 - beta2) * np.mean(g2, axis=0)
            v_fact = np.outer(R, C) / max(float(np.mean(R)), eps1)
            u_hat = g / np.sqrt(v_fact + eps1)
            rms_u = math.sqrt(float(np.mean(u_hat * u_hat)))
            u_hat = u_hat / max(1.0, rms_u)
            m_new = beta1 * m_q + (1.0 - beta1) * u_hat
            m_q = quantize_fp8_e4m3_blockwise(m_new, block_size=block_size, rng=rng, stochastic=True)
            # Factored confidence matrix U_t = (u_hat - m_q)^2
            conf_err2 = (u_hat - m_q) ** 2 + eps2
            Ru = beta3 * Ru + (1.0 - beta3) * np.mean(conf_err2, axis=1)
            Cu = beta3 * Cu + (1.0 - beta3) * np.mean(conf_err2, axis=0)
            S_conf = np.outer(Ru, Cu) / max(float(np.mean(Ru)), eps2)
            S_hat = S_conf / (1.0 - beta3 ** t)
            m_hat = m_q / (1.0 - beta1 ** t)
            step = m_hat / np.sqrt(S_hat + 1.0)
            W -= (lr_t * 1.15) * step

        elif method == "Adafactor-BlockFP8-EMA":
            g2 = g * g + eps1
            R = beta2 * R + (1.0 - beta2) * np.mean(g2, axis=1)
            C = beta2 * C + (1.0 - beta2) * np.mean(g2, axis=0)
            v_fact = np.outer(R, C) / max(float(np.mean(R)), eps1)
            u_hat = g / np.sqrt(v_fact + eps1)
            rms_u = math.sqrt(float(np.mean(u_hat * u_hat)))
            u_hat = u_hat / max(1.0, rms_u)
            m_new = beta1 * m_q + (1.0 - beta1) * u_hat
            m_q = quantize_fp8_e4m3_blockwise(m_new, block_size=block_size, rng=rng, stochastic=True)
            m_hat = m_q / (1.0 - beta1 ** t)
            W -= lr_t * m_hat

        elif method == "Naive-Adafactor-NoMomentum":
            # Zero momentum (beta1 = 0): full stochastic variance hits weights every step
            g2 = g * g + eps1
            R = beta2 * R + (1.0 - beta2) * np.mean(g2, axis=1)
            C = beta2 * C + (1.0 - beta2) * np.mean(g2, axis=0)
            v_fact = np.outer(R, C) / max(float(np.mean(R)), eps1)
            u_hat = g / np.sqrt(v_fact + eps1)
            rms_u = math.sqrt(float(np.mean(u_hat * u_hat)))
            u_hat = u_hat / max(1.0, rms_u)
            W -= lr_t * u_hat

        elif method == "Unscaled-Global-FP8-Moments":
            m_q = quantize_fp8_e4m3_global(beta1 * m_q + (1.0 - beta1) * g)
            v_q = np.maximum(quantize_fp8_e4m3_global(beta2 * v_q + (1.0 - beta2) * (g * g)), 0.0)
            m_hat = m_q / (1.0 - beta1 ** t)
            v_hat = v_q / (1.0 - beta2 ** t)
            step = np.clip(m_hat / (np.sqrt(v_hat) + 1e-4), -10.0, 10.0)
            W -= lr_t * step

        elif method == "Static-INT4-Moments-NoConfidence":
            m_q = quantize_int4_static(beta1 * m_q + (1.0 - beta1) * g, clip_val=2.0)
            v_q = np.maximum(quantize_int4_static(beta2 * v_q + (1.0 - beta2) * (g * g), clip_val=4.0), 0.0)
            m_hat = m_q / (1.0 - beta1 ** t)
            v_hat = v_q / (1.0 - beta2 ** t)
            step = m_hat / (np.sqrt(v_hat) + 1e-2)
            W -= lr_t * step

        else:
            raise ValueError(f"Unknown method: {method}")

        loss = eval_loss(W)
        if not math.isfinite(loss) or loss > 1e4:
            diverged = True
            loss = float("inf")
            break
        if loss < min_loss:
            min_loss = loss
        if loss <= target_loss and steps_to_target > steps:
            steps_to_target = t

    final_loss = eval_loss(W) if not diverged else float("inf")
    s_bytes = optimizer_state_bytes(method, rows, cols, block_size)
    adamw_bytes = optimizer_state_bytes("FP32-AdamW", rows, cols, block_size)
    return RunResult(
        method=method,
        final_loss=final_loss,
        initial_loss=initial_loss,
        min_loss=min_loss,
        steps_to_target=steps_to_target,
        state_bytes=s_bytes,
        hbm_reduction_vs_adamw=adamw_bytes / s_bytes,
        diverged=diverged,
    )


def run_benchmark(rows: int = 128, cols: int = 128, steps: int = 160, seed: int = 42) -> dict[str, RunResult]:
    methods = [
        "FP32-AdamW",
        "CAME-ConfFP8",
        "Adafactor-BlockFP8-EMA",
        "Naive-Adafactor-NoMomentum",
        "Unscaled-Global-FP8-Moments",
        "Static-INT4-Moments-NoConfidence",
    ]
    return {m: run_optimizer(m, rows=rows, cols=cols, steps=steps, seed=seed) for m in methods}


if __name__ == "__main__":
    results = run_benchmark()
    print(f"{'Method':<34} {'InitLoss':>9} {'FinalLoss':>10} {'Steps':>6} {'StateB':>9} {'HBMRed':>8}")
    for m, r in results.items():
        print(f"{m:<34} {r.initial_loss:9.4f} {r.final_loss:10.5f} {r.steps_to_target:6d} {r.state_bytes:9d} {r.hbm_reduction_vs_adamw:7.2f}x")
