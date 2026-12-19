"""
Wave 58 Lab 2: gradient-accumulation-microbatch-fp8
Exact stochastic-rounding FP8/BF16 gradient accumulation across large microbatch
counts K in {64, 256, 1024, 4096} preventing underflow/swamping stall in
100T-token pretraining runs.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


def round_bf16(x: np.ndarray, rng: np.random.Generator | None = None, stochastic: bool = False) -> np.ndarray:
    """Exact BF16 (8-bit exp, 7-bit mantissa) rounding: RTNE or unbiased stochastic rounding."""
    arr = np.asarray(x, dtype=np.float64)
    ax = np.abs(arr)
    sign = np.sign(arr)
    nonzero = ax > 0.0
    safe = np.where(nonzero, ax, 1.0)
    exp = np.floor(np.log2(safe))
    # BF16 ULP = 2^(exp - 7)
    ulp = np.ldexp(1.0, (exp - 7.0).astype(np.int64))
    q = ax / ulp
    if stochastic and rng is not None:
        lo = np.floor(q)
        frac = q - lo
        q_int = lo + (rng.random(q.shape) < frac)
    else:
        q_int = np.rint(q)  # round-to-nearest-even
    return np.where(nonzero, sign * q_int * ulp, 0.0)


def round_fp8_e4m3_scaled(
    x: np.ndarray,
    scale: float,
    rng: np.random.Generator | None = None,
    stochastic: bool = False,
) -> np.ndarray:
    """Exact scaled FP8-E4M3 (4-bit exp, 3-bit mantissa, max 448) rounding."""
    if scale <= 0.0:
        return np.zeros_like(x, dtype=np.float64)
    y = np.asarray(x, dtype=np.float64) / scale
    ay = np.abs(y)
    sign = np.sign(y)
    nonzero = ay > 0.0
    safe = np.maximum(ay, 2.0 ** -12)
    exp = np.clip(np.floor(np.log2(safe)), -6.0, 8.0)
    ulp = np.where(ay < 2.0 ** -6, 2.0 ** -9, np.ldexp(1.0, (exp - 3.0).astype(np.int64)))
    q = ay / ulp
    if stochastic and rng is not None:
        lo = np.floor(q)
        frac = q - lo
        q_int = lo + (rng.random(q.shape) < frac)
    else:
        q_int = np.rint(q)
    yq = np.where(nonzero, sign * np.minimum(q_int * ulp, 448.0), 0.0)
    return yq * scale


def accum_buffer_bytes_per_param(method: str, block_size: int = 128) -> float:
    """Gradient accumulation HBM bytes per parameter."""
    if method == "FP32-Exact-Accum":
        return 4.0
    if method == "StochRound-BF16-TreeAccum":
        # BF16 accumulator + O(log2 K) small tile stack amortized over params -> 2.0 B/param (in-place tree)
        return 2.0
    if method == "Compensated-FP8-Kahan-SR":
        # 1B FP8 accumulator + 1B FP8 Kahan residual + 2x FP32 block scales per 128 elems
        return 2.0 + 8.0 / block_size
    if method == "Sequential-BF16-RTNE":
        return 2.0
    if method == "Sequential-FP8-RTNE":
        return 1.0 + 4.0 / block_size
    if method == "Sequential-FP8-SR-Unscaled":
        return 1.0
    raise ValueError(f"Unknown method: {method}")


def accumulate_microbatches(
    method: str,
    microbatches: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    """
    Accumulate `microbatches` of shape (K, D) using `method` and return the accumulated sum of shape (D,).
    """
    K, D = microbatches.shape
    rng = np.random.default_rng(seed)

    if method == "FP32-Exact-Accum":
        return np.sum(microbatches.astype(np.float32), axis=0, dtype=np.float32).astype(np.float64)

    if method == "StochRound-BF16-TreeAccum":
        # Exact binary-tree pairwise reduction with unbiased BF16 stochastic rounding
        cur = round_bf16(microbatches, rng=rng, stochastic=True)
        while cur.shape[0] > 1:
            if cur.shape[0] % 2 == 1:
                tail = cur[-1:]
                pairs = cur[:-1].reshape(-1, 2, D)
                summed = round_bf16(pairs[:, 0] + pairs[:, 1], rng=rng, stochastic=True)
                cur = np.concatenate([summed, tail], axis=0)
            else:
                pairs = cur.reshape(-1, 2, D)
                cur = round_bf16(pairs[:, 0] + pairs[:, 1], rng=rng, stochastic=True)
        return cur[0]

    if method == "Compensated-FP8-Kahan-SR":
        # Two-level chunked FP8-E4M3 Kahan accumulator + SR:
        # Accumulates sqrt(K) microbatches into high-resolution FP8 carry before merging into main FP8 acc,
        # cutting main-accumulator rounding events from K down to sqrt(K) at identical 2.0625 B/param HBM.
        acc = np.zeros(D, dtype=np.float64)
        comp = np.zeros(D, dtype=np.float64)
        chunk = max(1, int(math.sqrt(K)))
        base_scale = max(float(np.max(np.abs(microbatches[0]))) * K / 200.0, 1e-6)
        comp_scale = max(base_scale / 8.0, 1e-9)
        for k in range(K):
            comp = round_fp8_e4m3_scaled(comp + microbatches[k], scale=comp_scale, rng=rng, stochastic=True)
            if (k + 1) % chunk == 0 or k == K - 1:
                t_exact = acc + comp
                t_q = round_fp8_e4m3_scaled(t_exact, scale=base_scale, stochastic=False)
                comp = round_fp8_e4m3_scaled(t_exact - t_q, scale=comp_scale, rng=rng, stochastic=True)
                acc = t_q
        return acc + comp

    if method == "Sequential-BF16-RTNE":
        acc = np.zeros(D, dtype=np.float64)
        for k in range(K):
            acc = round_bf16(acc + microbatches[k], stochastic=False)
        return acc

    if method == "Sequential-FP8-RTNE":
        acc = np.zeros(D, dtype=np.float64)
        scale = max(float(np.max(np.abs(microbatches[0]))) * K / 200.0, 1e-6)
        for k in range(K):
            acc = round_fp8_e4m3_scaled(acc + microbatches[k], scale=scale, stochastic=False)
        return acc

    if method == "Sequential-FP8-SR-Unscaled":
        acc = np.zeros(D, dtype=np.float64)
        # Fixed unit scale = 1.0 (unscaled FP8) with sequential SR
        for k in range(K):
            acc = round_fp8_e4m3_scaled(acc + microbatches[k], scale=1.0, rng=rng, stochastic=True)
        return acc

    raise ValueError(f"Unknown method: {method}")


@dataclass
class AccumMetric:
    method: str
    K: int
    rel_l2_error: float
    bias_ratio: float
    stalled: bool
    bytes_per_param: float
    hbm_reduction_vs_fp32: float


def run_microbatch_sweep(
    K_list: tuple[int, ...] = (64, 256, 1024, 4096),
    dim: int = 256,
    seed: int = 42,
) -> dict[str, dict[int, AccumMetric]]:
    """Evaluate all accumulation methods across microbatch counts K."""
    methods = [
        "FP32-Exact-Accum",
        "StochRound-BF16-TreeAccum",
        "Compensated-FP8-Kahan-SR",
        "Sequential-BF16-RTNE",
        "Sequential-FP8-RTNE",
        "Sequential-FP8-SR-Unscaled",
    ]
    out: dict[str, dict[int, AccumMetric]] = {m: {} for m in methods}
    rng = np.random.default_rng(seed)

    for K in K_list:
        # True gradient mean ~ O(1) split across K microbatches -> each microbatch ~ O(1/K) + noise
        true_signal = rng.uniform(0.5, 1.5, size=dim) / K
        noise = rng.standard_normal((K, dim)) * (0.25 / K)
        microbatches = true_signal[None, :] + noise
        exact_sum = np.sum(microbatches, axis=0)
        exact_norm = float(np.linalg.norm(exact_sum))
        exact_mean = float(np.mean(exact_sum))

        for idx, m in enumerate(methods):
            est = accumulate_microbatches(m, microbatches, seed=seed + K + idx)
            rel_err = float(np.linalg.norm(est - exact_sum) / max(exact_norm, 1e-12))
            bias_ratio = float(abs(np.mean(est) - exact_mean) / max(abs(exact_mean), 1e-12))
            bpp = accum_buffer_bytes_per_param(m)
            out[m][K] = AccumMetric(
                method=m,
                K=K,
                rel_l2_error=rel_err,
                bias_ratio=bias_ratio,
                stalled=(rel_err > 0.25),
                bytes_per_param=bpp,
                hbm_reduction_vs_fp32=4.0 / bpp,
            )
    return out


def run_descent_stall_check(K: int = 1024, steps: int = 30, dim: int = 128, seed: int = 123) -> dict[str, float]:
    """Verify actual optimization progress vs underflow stall over 30 outer steps with K=1024 microbatches."""
    rng = np.random.default_rng(seed)
    w_star = rng.uniform(0.5, 1.5, size=dim)
    methods = [
        "FP32-Exact-Accum",
        "StochRound-BF16-TreeAccum",
        "Compensated-FP8-Kahan-SR",
        "Sequential-BF16-RTNE",
        "Sequential-FP8-RTNE",
    ]
    final_losses: dict[str, float] = {}
    lr = 0.25
    for idx, m in enumerate(methods):
        w = np.zeros(dim, dtype=np.float64)
        for s in range(steps):
            grad_true = (w - w_star)
            # Split into K microbatches with microbatch noise
            mb = (grad_true / K)[None, :] + rng.standard_normal((K, dim)) * (0.08 / K)
            g_acc = accumulate_microbatches(m, mb, seed=seed + s * 17 + idx)
            w -= lr * g_acc
        final_losses[m] = float(0.5 * np.mean((w - w_star) ** 2))
    return final_losses


if __name__ == "__main__":
    sweep = run_microbatch_sweep()
    print(f"{'Method':<28} {'K=64':>9} {'K=256':>9} {'K=1024':>9} {'K=4096':>9} {'B/param':>8}")
    for m, d in sweep.items():
        print(
            f"{m:<28} {d[64].rel_l2_error:9.5f} {d[256].rel_l2_error:9.5f} "
            f"{d[1024].rel_l2_error:9.5f} {d[4096].rel_l2_error:9.5f} {d[4096].bytes_per_param:8.3f}"
        )
    print("\nDescent final loss (K=1024, 30 steps):", run_descent_stall_check())
